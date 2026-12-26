//! **Pinot Sommelier** — Hierarchical-Memory Predictive Expert Paging Subsystem for Sparse MoE Models.
//!
//! Designed for running large Mixture-of-Experts transformers (e.g. Qwen3-30B-A3B on a 16 GB Mac,
//! OLMoE-1B-7B in Browser WebGPU + OPFS) without holding all experts in unified RAM / VRAM:
//!
//! - **`SOMM01\0\0` Indexed Expert Container**:
//!   Separates the always-resident skeleton (embeddings, LM head, attention layers, QK-norms,
//!   authoritative MoE routers) from 4 KiB page-aligned expert weight slabs (`[w_gate | w_up | w_down]`)
//!   addressed directly via `ExpertIndexEntry` (`file_offset`, `byte_len`, `cluster_id`, `sha256_prefix`).
//! - **Contiguous Co-Activation Disk Clustering**:
//!   Reorders experts within each layer using empirical co-activation traces so frequently
//!   co-activated experts live in physically adjacent blocks, allowing the async I/O scheduler
//!   to coalesce multi-expert prefetches into single sequential NVMe reads.
//! - **Bounded Slab Cache & 5 Pluggable Policies** (apples-to-apples over identical I/O & routing):
//!   1. `Lru` — demand-paged Least Recently Used baseline
//!   2. `Lfu` — demand-paged decayed Frequency-Weighted LFU
//!   3. `MarkovTransition` — empirical cross-layer transition lookahead prefetch (`P(e_{l+h} | active_l)`)
//!   4. `FirewaterPredictor` — lightweight resident neural predictor (hidden summary + router logits +
//!      recent activation history + target layer embedding -> predicted top-P experts `h` layers ahead)
//!   5. `Oracle` — Belady's MIN eviction + clairvoyant lookahead prefetch (empirical upper bound)
//! - **Authoritative Routing Invariant**:
//!   Predictors ONLY schedule background I/O prefetching. The model's own MoE router remains 100%
//!   authoritative; on any misprediction, the true expert is demand-loaded from SSD with verified
//!   numerical parity against fully resident inference.

use crate::cellar::{BottleInfo, TensorEntry, TensorStorageDtype};
use crate::tokenizer::PinotTokenizerData;
use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use solid_pinot_core::{
    dequantize_q4_0_to_f32, matvec_f32_cpu, matvec_pbp4_g64_cpu, matvec_q2_g64_cpu,
    matvec_q3_g64_cpu, matvec_q4_0_cpu, quantize_q4_0_to_pbp4_g64_weighted,
    quantize_q4_0_to_q2_g64_weighted, quantize_q4_0_to_q3_g64_weighted,
    PBP4_G64_BASE_Q2_BYTES, PBP4_G64_BLOCK_SIZE, PBP4_G64_DELTA_Q3_BYTES,
    PBP4_G64_DELTA_Q4_BYTES, Q2_G64_BLOCK_BYTES, Q2_G64_BLOCK_SIZE, Q3_G64_BLOCK_BYTES,
    Q3_G64_BLOCK_SIZE, Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE,
};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

#[cfg(unix)]
use std::os::unix::fs::FileExt;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;

/// 8-byte magic header for `.pinot` Sommelier indexed MoE bottles.
pub const SOMMELIER_MAGIC: &[u8; 8] = b"SOMM01\0\0";

/// 4 KiB page alignment for direct unbuffered NVMe / OPFS expert slab reads.
pub const SOMMELIER_PAGE_ALIGN: u64 = 4096;

/// 8-byte magic header for standalone Firewater-derived Sommelier predictor weights.
pub const SOMMELIER_PREDICTOR_MAGIC: &[u8; 8] = b"SMPRED01";

/// 8-byte magic header for standalone Sommelier-native locality-trained hierarchical router overlays.
pub const SOMMELIER_NATIVE_ROUTER_MAGIC: &[u8; 8] = b"SMNATV01";

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

/// Best-effort enable `F_NOCACHE` on macOS so cold-SSD benchmarks bypass the OS unified page cache
/// and measure real NVMe paging latency honestly.
pub fn set_file_nocache(file: &File, enabled: bool) -> bool {
    #[cfg(target_os = "macos")]
    {
        const F_NOCACHE: i32 = 48;
        let arg: i32 = if enabled { 1 } else { 0 };
        let rc = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, arg) };
        rc == 0
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (file, enabled);
        false
    }
}

/// Cross-platform positional read helper (`pread` on Unix — thread-safe without seeking!).
fn read_exact_at_file(file: &File, buf: &mut [u8], offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        file.read_exact_at(buf, offset)
            .with_context(|| format!("pread failed at offset {offset} ({} bytes)", buf.len()))
    }
    #[cfg(not(unix))]
    {
        let mut f = file.try_clone()?;
        f.seek(std::io::SeekFrom::Start(offset))?;
        f.read_exact(buf)?;
        Ok(())
    }
}

/// Cross-platform positional write helper (`pwrite` on Unix — thread-safe without seeking!).
fn write_exact_at_file(file: &File, buf: &[u8], offset: u64) -> Result<()> {
    #[cfg(unix)]
    {
        file.write_all_at(buf, offset)
            .with_context(|| format!("pwrite failed at offset {offset} ({} bytes)", buf.len()))
    }
    #[cfg(not(unix))]
    {
        let mut f = file.try_clone()?;
        f.seek(std::io::SeekFrom::Start(offset))?;
        f.write_all(buf)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Architecture & Indexed Binary Container Structures (`SOMM01`)
// ---------------------------------------------------------------------------

/// QK-norm convention for MoE transformer attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum QkNormMode {
    /// No QK normalization (e.g. Mixtral, DeepSeek-V2).
    #[default]
    None,
    /// Per-head RMSNorm with weight `[head_dim]` (Qwen3-30B-A3B).
    PerHead,
    /// Full-projection RMSNorm with weight `[q_dim]` / `[kv_dim]` (OLMoE-1B-7B).
    FullDim,
}

/// Storage quantization tier for tiered adaptive expert precision.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum ExpertQuantTier {
    F32,
    Q8_0,
    #[default]
    Q4_0,
    Q3_0,
    Q2_0,
    Q2_K,
    /// Sommelier v9 **Progressive Bit-Plane 4-bit (`PBP4_G64`)** additive representation:
    /// Base `P2` (`2.50 bpp`), Delta `P3` (`+1.00 bpp`), Delta `P4` (`+1.00 bpp`).
    Pbp4,
}

impl ExpertQuantTier {
    pub fn storage_dtype(self) -> TensorStorageDtype {
        match self {
            Self::F32 => TensorStorageDtype::F32,
            Self::Q8_0 | Self::Q4_0 | Self::Q3_0 | Self::Q2_0 | Self::Q2_K | Self::Pbp4 => {
                TensorStorageDtype::Q4_0
            }
        }
    }

    #[inline]
    pub fn is_q3(self) -> bool {
        matches!(self, Self::Q3_0)
    }

    #[inline]
    pub fn is_q2(self) -> bool {
        matches!(self, Self::Q2_0)
    }

    #[inline]
    pub fn is_pbp4(self) -> bool {
        matches!(self, Self::Pbp4)
    }

    /// Unified 3-tier slab pool weight in 0.1x-Q4 sub-units:
    /// - `Q4_0`: `10` units (`1.00x` Q4_0 = 40 B / 64 weights)
    /// - `Q3_0`: `7` units (`0.70x` Q4_0 = 28 B / 64 weights)
    /// - `Q2_0` / `Pbp4` base: `5` units (`0.50x` Q4_0 = 20 B / 64 weights)
    #[inline]
    pub fn slot_units(self) -> usize {
        match self {
            Self::Q2_0 | Self::Pbp4 => 5,
            Self::Q3_0 => 7,
            _ => 10,
        }
    }
}

/// Declarative `[sommelier]` memory/storage budget configuration (`solid.toml`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SommelierConfig {
    /// Fixed resident unified RAM / VRAM budget for active expert working set (e.g. `"8GiB"`).
    pub resident_budget: String,
    /// Hard memory bound for in-flight + completed background prefetches (e.g. `"1GiB"`).
    pub prefetch_budget: String,
    /// Backing SSD / NVMe storage budget for cold expert cellar (e.g. `"1TiB"`).
    pub storage_budget: String,
    /// Routing policy mode: `"adaptive"` (3-level Firewater+Sommelier), `"transparent"`, or `"native"`.
    pub routing: String,
    /// Must remain `true` in Transparent Sommelier so the original MoE router stays authoritative.
    pub preserve_model_semantics: bool,
}

impl Default for SommelierConfig {
    fn default() -> Self {
        Self {
            resident_budget: "8GiB".to_string(),
            prefetch_budget: "1GiB".to_string(),
            storage_budget: "1TiB".to_string(),
            routing: "adaptive".to_string(),
            preserve_model_semantics: true,
        }
    }
}

/// Parses human-readable binary/SI byte budgets (`"8GiB"`, `"512MiB"`, `"1TiB"`, `"2GB"`).
pub fn parse_byte_budget(spec: &str) -> Result<u64> {
    let s = spec.trim();
    if s.is_empty() {
        bail!("empty byte budget");
    }
    let split = s
        .find(|c: char| !c.is_ascii_digit() && c != '.')
        .unwrap_or(s.len());
    let num: f64 = s[..split]
        .trim()
        .parse()
        .with_context(|| format!("invalid byte budget number in '{spec}'"))?;
    let unit = s[split..].trim().to_ascii_lowercase();
    let mult: f64 = match unit.as_str() {
        "" | "b" => 1.0,
        "k" | "kb" => 1_000.0,
        "ki" | "kib" => 1024.0,
        "m" | "mb" => 1_000_000.0,
        "mi" | "mib" => 1024.0 * 1024.0,
        "g" | "gb" => 1_000_000_000.0,
        "gi" | "gib" => 1024.0 * 1024.0 * 1024.0,
        "t" | "tb" => 1_000_000_000_000.0,
        "ti" | "tib" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        other => bail!("unknown byte budget unit '{other}' in '{spec}'"),
    };
    Ok((num.max(0.0) * mult).round() as u64)
}

impl SommelierConfig {
    pub fn resident_bytes(&self) -> Result<u64> {
        parse_byte_budget(&self.resident_budget)
    }

    pub fn prefetch_bytes(&self) -> Result<u64> {
        parse_byte_budget(&self.prefetch_budget)
    }

    pub fn storage_bytes(&self) -> Result<u64> {
        parse_byte_budget(&self.storage_budget)
    }

    /// Computes how many expert slabs fit inside `resident_budget` after subtracting the always-resident skeleton.
    pub fn resident_slab_capacity(&self, skeleton_bytes: u64, expert_bytes: u64) -> Result<usize> {
        let budget = self.resident_bytes()?;
        let avail = budget.saturating_sub(skeleton_bytes);
        Ok((avail / expert_bytes.max(1)) as usize)
    }

    /// Computes hard slab cap for the background prefetch worker from `prefetch_budget`.
    pub fn max_prefetch_slabs(&self, expert_bytes: u64) -> Result<usize> {
        let budget = self.prefetch_bytes()?;
        Ok(((budget / expert_bytes.max(1)) as usize).clamp(8, 256))
    }
}

/// One checkpoint along the empirical Working-Set Saturation Curve.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingSetSaturationPoint {
    pub tokens_seen: usize,
    pub unique_experts: usize,
    pub unique_bytes: u64,
    pub unique_mb: f64,
    pub pct_of_model_experts: f64,
    /// Marginal new unique experts per token since the previous checkpoint (flattens -> 0 when saturated).
    pub marginal_new_experts_per_token: f64,
}

/// Complete working-set saturation & Zipf concentration analysis for a single task trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingSetSaturationReport {
    pub workload_name: String,
    pub total_tokens: usize,
    pub total_model_experts: usize,
    pub expert_bytes: u64,
    pub final_unique_experts: usize,
    pub final_unique_mb: f64,
    pub final_pct_of_model: f64,
    /// Fraction of all expert activations covered by the top 10% / 20% / 25% / 33% / 50% hottest experts.
    pub traffic_covered_by_top10_pct: f64,
    pub traffic_covered_by_top20_pct: f64,
    pub traffic_covered_by_top25_pct: f64,
    pub traffic_covered_by_top33_pct: f64,
    pub traffic_covered_by_top50_pct: f64,
    pub curve: Vec<WorkingSetSaturationPoint>,
}

/// Pairwise Jaccard overlap between tasks' top-25% and full active expert working sets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossTaskOverlapReport {
    pub workloads: Vec<String>,
    /// Jaccard similarity of the top-25% hottest experts per workload (measures task specialization!).
    pub top25_jaccard_matrix: Vec<Vec<f64>>,
    /// Jaccard similarity of all touched experts per workload.
    pub all_touched_jaccard_matrix: Vec<Vec<f64>>,
}

/// Computes pairwise cross-task working-set overlap across multiple workload traces.
pub fn compute_cross_task_overlap(traces: &[&WorkloadActivationTrace]) -> CrossTaskOverlapReport {
    let names: Vec<String> = traces.iter().map(|t| t.workload_name.clone()).collect();
    let mut top25_sets: Vec<HashSet<ExpertKey>> = Vec::with_capacity(traces.len());
    let mut all_sets: Vec<HashSet<ExpertKey>> = Vec::with_capacity(traces.len());

    for tr in traces {
        let mut counts: HashMap<ExpertKey, u64> = HashMap::new();
        for tok in &tr.tokens {
            for (l, exps) in tok.layer_experts.iter().enumerate() {
                for &e in exps {
                    *counts.entry(ExpertKey::new(l, e as usize)).or_insert(0) += 1;
                }
            }
        }
        let all: HashSet<ExpertKey> = counts.keys().copied().collect();
        let mut ranked: Vec<(ExpertKey, u64)> = counts.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));
        let k25 = ((tr.n_layers * tr.n_experts) as f64 * 0.25).ceil() as usize;
        let top25: HashSet<ExpertKey> = ranked.into_iter().take(k25).map(|(k, _)| k).collect();
        top25_sets.push(top25);
        all_sets.push(all);
    }

    let jaccard = |a: &HashSet<ExpertKey>, b: &HashSet<ExpertKey>| -> f64 {
        let u = a.union(b).count();
        if u == 0 {
            1.0
        } else {
            ((a.intersection(b).count() as f64 / u as f64) * 10000.0).round() / 10000.0
        }
    };

    let n = traces.len();
    let mut top25_mat = vec![vec![0.0; n]; n];
    let mut all_mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            top25_mat[i][j] = jaccard(&top25_sets[i], &top25_sets[j]);
            all_mat[i][j] = jaccard(&all_sets[i], &all_sets[j]);
        }
    }
    CrossTaskOverlapReport {
        workloads: names,
        top25_jaccard_matrix: top25_mat,
        all_touched_jaccard_matrix: all_mat,
    }
}

/// Complete sparse MoE transformer architecture configuration stored in `SOMM01` headers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SommelierArchConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub moe_intermediate_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub rope_half_split: bool,
    pub tied_lm_head: bool,
    /// Total experts per MoE layer (e.g. 128 for Qwen3-30B-A3B, 64 for OLMoE-1B-7B).
    pub n_experts: usize,
    /// Number of active experts routed per token per layer (e.g. 8).
    pub top_k: usize,
    /// Re-normalize top-K softmax router probabilities to sum to 1.0 (true for Qwen3, false for OLMoE).
    pub norm_topk_prob: bool,
    /// QK-norm convention (`PerHead` for Qwen3, `FullDim` for OLMoE, `None` otherwise).
    #[serde(default)]
    pub qk_norm_mode: QkNormMode,
    /// Optional dense FFN size for hybrid layers (0 = all layers MoE).
    #[serde(default)]
    pub dense_intermediate_size: usize,
    /// Optional shared always-active expert intermediate size (0 = none; 512 for Amarone Qwen3-Next).
    #[serde(default)]
    pub shared_expert_intermediate_size: usize,
    /// Full GQA attention cadence for hybrid linear+full attention models (0/1 = all full; 4 = Qwen3-Next).
    #[serde(default)]
    pub full_attention_interval: usize,
    /// Partial RoPE factor in `(0, 1]` (0.0 or 1.0 = full head_dim; 0.25 = Qwen3-Next).
    #[serde(default)]
    pub partial_rotary_factor: f32,
    /// Gated DeltaNet key head count (16 for Amarone 80B).
    #[serde(default)]
    pub linear_num_key_heads: usize,
    /// Gated DeltaNet value head count (32 for Amarone 80B).
    #[serde(default)]
    pub linear_num_value_heads: usize,
    /// Gated DeltaNet key head dim (128 for Amarone 80B).
    #[serde(default)]
    pub linear_key_head_dim: usize,
    /// Gated DeltaNet value head dim (128 for Amarone 80B).
    #[serde(default)]
    pub linear_value_head_dim: usize,
    /// Gated DeltaNet causal conv1d kernel size (4 for Amarone 80B).
    #[serde(default)]
    pub linear_conv_kernel_dim: usize,
}

impl SommelierArchConfig {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn total_experts(&self) -> usize {
        self.n_layers * self.n_experts
    }

    pub fn is_linear_attn_layer(&self, layer_idx: usize) -> bool {
        self.full_attention_interval > 1 && ((layer_idx + 1) % self.full_attention_interval != 0)
    }

    pub fn has_linear_attn(&self) -> bool {
        self.full_attention_interval > 1 && self.linear_num_value_heads > 0
    }

    pub fn rotary_dim(&self) -> usize {
        if self.partial_rotary_factor > 0.0 && self.partial_rotary_factor < 0.999 {
            (((self.head_dim as f32 * self.partial_rotary_factor).round() as usize) & !1)
                .clamp(2, self.head_dim)
        } else {
            self.head_dim
        }
    }

    pub fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    pub fn linear_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn linear_conv_dim(&self) -> usize {
        2 * self.linear_key_dim() + self.linear_val_dim()
    }

    /// Exact byte size of one `Q4_0` SwiGLU expert (`w_gate` + `w_up` + `w_down`).
    pub fn expert_q4_bytes(&self) -> u64 {
        let gate_elems = self.moe_intermediate_size * self.dim;
        let blocks = (gate_elems + Q4_0_BLOCK_SIZE - 1) / Q4_0_BLOCK_SIZE;
        let mat_bytes = (blocks * Q4_0_BLOCK_BYTES) as u64;
        mat_bytes * 3
    }

    /// Exact byte size of one MSE-optimal asymmetric `Q2_G64` SwiGLU expert
    /// (`w_gate` + `w_up` + `w_down` — exact **2.00x** smaller than `Q4_0` when divisible by 64).
    pub fn expert_q2_bytes(&self) -> u64 {
        let gate_elems = self.moe_intermediate_size * self.dim;
        let blocks = (gate_elems + Q2_G64_BLOCK_SIZE - 1) / Q2_G64_BLOCK_SIZE;
        let mat_bytes = (blocks * Q2_G64_BLOCK_BYTES) as u64;
        mat_bytes * 3
    }

    /// Exact byte size of one MSE-optimal asymmetric `Q3_G64` SwiGLU expert
    /// (`w_gate` + `w_up` + `w_down` — exact **0.70x** size of `Q4_0` when divisible by 64).
    pub fn expert_q3_bytes(&self) -> u64 {
        let gate_elems = self.moe_intermediate_size * self.dim;
        let blocks = (gate_elems + Q3_G64_BLOCK_SIZE - 1) / Q3_G64_BLOCK_SIZE;
        let mat_bytes = (blocks * Q3_G64_BLOCK_BYTES) as u64;
        mat_bytes * 3
    }

    /// Exact byte size of one `PBP4_G64` base `P2` SwiGLU expert plane
    /// (`20 B / 64 weights = 2.50 bpp = 0.50x` size of `Q4_0`).
    pub fn expert_pbp4_p2_bytes(&self) -> u64 {
        let gate_elems = self.moe_intermediate_size * self.dim;
        let blocks = gate_elems.div_ceil(PBP4_G64_BLOCK_SIZE);
        (blocks * PBP4_G64_BASE_Q2_BYTES) as u64 * 3
    }

    /// Exact byte size of one `PBP4_G64` delta (`P3` or `P4`) SwiGLU expert plane
    /// (`8 B / 64 weights = +1.00 bpp = 0.20x` size of `Q4_0`).
    pub fn expert_pbp4_delta_bytes(&self) -> u64 {
        let gate_elems = self.moe_intermediate_size * self.dim;
        let blocks = gate_elems.div_ceil(PBP4_G64_BLOCK_SIZE);
        (blocks * PBP4_G64_DELTA_Q3_BYTES) as u64 * 3
    }

    /// Returns whether layer `l` is an architectural boundary or full-attention anchor layer
    /// (sensitive to aggressive Q2 quantization).
    pub fn is_boundary_anchor_layer(&self, l: usize) -> bool {
        let first_guard = (self.n_layers / 8).clamp(1, 4);
        let last_guard_start = self.n_layers.saturating_sub(2);
        l < first_guard
            || l >= last_guard_start
            || (self.has_linear_attn() && !self.is_linear_attn_layer(l))
    }

    /// Compact synthetic MoE architecture for fast unit tests & parity checks.
    pub fn tiny_test_config(vocab_size: usize, n_layers: usize, n_experts: usize, top_k: usize) -> Self {
        Self {
            vocab_size,
            dim: 64,
            moe_intermediate_size: 64,
            n_layers,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            max_seq_len: 128,
            rope_theta: 10_000.0,
            rms_norm_eps: 1e-6,
            rope_half_split: true,
            tied_lm_head: false,
            n_experts,
            top_k,
            norm_topk_prob: true,
            qk_norm_mode: QkNormMode::PerHead,
            dense_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            full_attention_interval: 0,
            partial_rotary_factor: 1.0,
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_key_head_dim: 0,
            linear_value_head_dim: 0,
            linear_conv_kernel_dim: 0,
        }
    }

    /// Compact synthetic Amarone (`Qwen3-Next` hybrid Gated DeltaNet + Partial-RoPE Gated GQA +
    /// Always-Resident Shared Expert + Paged Sparse MoE) config for CPU vs Metal GPU parity tests.
    pub fn tiny_qwen3_next_test_config(
        vocab_size: usize,
        n_layers: usize,
        n_experts: usize,
        top_k: usize,
    ) -> Self {
        Self {
            vocab_size,
            dim: 64,
            moe_intermediate_size: 32,
            n_layers,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            max_seq_len: 128,
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            rope_half_split: true,
            tied_lm_head: false,
            n_experts,
            top_k,
            norm_topk_prob: true,
            qk_norm_mode: QkNormMode::PerHead,
            dense_intermediate_size: 0,
            shared_expert_intermediate_size: 32,
            full_attention_interval: 4,
            partial_rotary_factor: 0.25, // 8 rotary dims out of 32!
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
        }
    }
}

// ---------------------------------------------------------------------------
// Sommelier-Native Sparse, Hierarchical & Locality-Trained Routing
// ---------------------------------------------------------------------------

/// Runtime & trained routing configuration for **Sommelier-Native** MoE execution.
///
/// Works across ALL Pinot MoE models (OLMoE 7B, Shiraz 30B, Amarone 80B, Port 235B+):
/// - `Transparent`: 100% unmodified authoritative top-K router (exact baseline parity).
/// - `NativeSparse`: adaptive confidence-gated sparse-K (`min_k..=top_k`) pruning low-mass tail
///   experts once cumulative normalized probability reaches `mass_threshold`.
/// - `NativeHierarchical`: 2-level Coarse Shelf Gate (`n_groups` shelves, `active_groups` active
///   pinned shelves per task via sequence EMA) + optional soft cache-resident affinity bonus +
///   strict escape hatch `escape_margin` + optional sparse-K pruning.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SommelierRoutingConfig {
    /// Mode label: `"transparent"`, `"native-sparse"`, `"native-hierarchical"`, or `"native-trained"`.
    pub mode: String,
    /// Minimum experts activated per token per layer (`0` or `>= top_k` = fixed `top_k`).
    #[serde(default)]
    pub min_k: usize,
    /// Cumulative normalized top-K probability threshold for adaptive sparse-K (`1.0` = disabled).
    #[serde(default = "default_one_f32")]
    pub mass_threshold: f32,
    /// Number of contiguous hierarchical Cellar Shelves per layer (`0` or `1` = flat routing).
    #[serde(default)]
    pub n_groups: usize,
    /// Number of active Cellar Shelves pinned per task (`0` or `>= n_groups` = all shelves).
    #[serde(default)]
    pub active_groups: usize,
    /// Sequence/task-level shelf EMA smoothing (`0.0` = per-token, `0.85..0.95` = stable task working set).
    #[serde(default = "default_shelf_ema")]
    pub shelf_ema_decay: f32,
    /// Soft logit affinity bonus for already-resident cached experts (`0.0` = pure router).
    #[serde(default)]
    pub cache_affinity_bonus: f32,
    /// Logit escape margin allowing a cold out-of-shelf expert to break through (`0.0` = disabled).
    #[serde(default)]
    pub escape_margin: f32,
    /// Dynamic probability-mass quality escape threshold (`Adaptive` mode): when the unmodified
    /// top-K router places more than `escape_out_mass_threshold` (e.g. `0.35` = 35%) of its mass
    /// outside the resident active shelves on a token, temporarily admit cold experts on that token!
    /// Values `>= 1.0` disable mass-based escape (`Fast` mode).
    #[serde(default = "default_escape_mass_disabled")]
    pub escape_out_mass_threshold: f32,
    /// Optional closed-loop **Self-Adjusting Escape Controller** configuration. When present,
    /// Sommelier continuously adjusts `escape_out_mass_threshold` per token according to output
    /// certainty/entropy, per-layer out-of-shelf mass, and online repetition/degeneration detection!
    #[serde(default)]
    pub self_adjusting: Option<SelfAdjustingEscapeConfig>,
}

/// Configuration for Sommelier's closed-loop **Self-Adjusting Escape Threshold Controller**:
/// - Predictable syntax / boilerplate (high top-1 probability, low entropy) -> tighten restriction
/// - Uncertain token distribution (low top-1 probability / high entropy) -> relax permissively
/// - High probability mass outside shelves -> fetch cold experts on demand for that layer/token
/// - Repetition or degeneration detected -> temporarily restore full authoritative Transparent routing
/// - Stable generation resumes -> gradually tighten restriction back toward high throughput
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SelfAdjustingEscapeConfig {
    pub initial_threshold: f32,
    pub min_threshold: f32,
    pub max_threshold: f32,
    pub high_confidence_prob: f32,
    pub low_confidence_prob: f32,
    pub tighten_step: f32,
    pub relax_step: f32,
    pub recovery_tokens: usize,
    /// Minimum dwell tokens in the current adaptation regime before reversing direction
    /// (prevents rapid oscillation/chattering; repetition recovery overrides immediately).
    #[serde(default = "default_min_dwell")]
    pub min_dwell_tokens: usize,
    /// EMA smoothing factor for token top-1 probability & entropy hysteresis (`0.6..0.85`).
    #[serde(default = "default_hysteresis_ema")]
    pub hysteresis_ema: f32,
}

fn default_min_dwell() -> usize {
    3
}

fn default_hysteresis_ema() -> f32 {
    0.70
}

impl Default for SelfAdjustingEscapeConfig {
    fn default() -> Self {
        Self {
            initial_threshold: 0.35,
            min_threshold: 0.10,
            max_threshold: 0.65,
            high_confidence_prob: 0.82,
            low_confidence_prob: 0.45,
            tighten_step: 0.04,
            relax_step: 0.10,
            recovery_tokens: 10,
            min_dwell_tokens: 3,
            hysteresis_ema: 0.70,
        }
    }
}

/// Telemetry emitted by `SommelierQualityController` across a generation run.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SommelierQualityControllerTelemetry {
    pub steps_observed: u64,
    pub final_threshold: f32,
    pub mean_threshold: f32,
    pub min_threshold_observed: f32,
    pub max_threshold_observed: f32,
    pub predictable_tightens: u64,
    pub uncertain_relaxes: u64,
    pub hysteresis_holds: u64,
    pub syntax_repeats_ignored: u64,
    pub repetition_detections: u64,
    pub transparent_recovery_steps: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AdaptationRegime {
    Neutral,
    Restrictive,
    Permissive,
}

/// Closed-loop runtime controller providing continuous intelligence-versus-performance adaptation
/// with EMA hysteresis, minimum dwell period, and syntax-aware repetition detection.
#[derive(Debug, Clone)]
pub struct SommelierQualityController {
    cfg: SelfAdjustingEscapeConfig,
    current_threshold: f32,
    transparent_recovery_remaining: usize,
    recent_tokens: VecDeque<(u32, bool)>, // (token_id, is_lexical_content)
    regime: AdaptationRegime,
    dwell_count: usize,
    ema_top1_prob: f32,
    ema_entropy: f32,
    ema_initialized: bool,
    stable_streak: usize,
    steps_observed: u64,
    threshold_sum: f64,
    min_observed: f32,
    max_observed: f32,
    predictable_tightens: u64,
    uncertain_relaxes: u64,
    hysteresis_holds: u64,
    syntax_repeats_ignored: u64,
    repetition_detections: u64,
    transparent_recovery_steps: u64,
}

impl SommelierQualityController {
    pub fn new(cfg: SelfAdjustingEscapeConfig) -> Self {
        let init = cfg
            .initial_threshold
            .clamp(cfg.min_threshold, cfg.max_threshold);
        Self {
            cfg,
            current_threshold: init,
            transparent_recovery_remaining: 0,
            recent_tokens: VecDeque::with_capacity(48),
            regime: AdaptationRegime::Neutral,
            dwell_count: 0,
            ema_top1_prob: 0.65,
            ema_entropy: 0.25,
            ema_initialized: false,
            stable_streak: 0,
            steps_observed: 0,
            threshold_sum: 0.0,
            min_observed: init,
            max_observed: init,
            predictable_tightens: 0,
            uncertain_relaxes: 0,
            hysteresis_holds: 0,
            syntax_repeats_ignored: 0,
            repetition_detections: 0,
            transparent_recovery_steps: 0,
        }
    }

    pub fn current_threshold(&self) -> f32 {
        if self.transparent_recovery_remaining > 0 {
            0.0
        } else {
            self.current_threshold
        }
    }

    pub fn in_transparent_recovery(&self) -> bool {
        self.transparent_recovery_remaining > 0
    }

    /// Computes the live per-token `SommelierRoutingConfig`:
    /// - During repetition/degeneration recovery -> full authoritative `Transparent` routing!
    /// - Otherwise -> active shelves with dynamic `escape_out_mass_threshold = current_threshold`,
    ///   plus smooth sparse-K relaxation when uncertain.
    pub fn effective_routing_cfg(&self, base: &SommelierRoutingConfig) -> SommelierRoutingConfig {
        if self.transparent_recovery_remaining > 0 {
            return SommelierRoutingConfig::transparent();
        }
        let mut eff = base.clone();
        eff.escape_out_mass_threshold = self.current_threshold;
        if self.current_threshold <= self.cfg.min_threshold + 0.08 && eff.mass_threshold < 0.95 {
            eff.mass_threshold = 0.95;
        }
        eff
    }

    /// Distinguishes lexical content tokens from pure code/JSON structural syntax (indentation
    /// whitespace, closing braces `}`, brackets `]`, commas, quotes, semicolons, colons).
    pub fn is_lexical_token(piece: &str) -> bool {
        piece.chars().any(|c| c.is_alphanumeric())
    }

    /// Syntax-aware online repetition detector: ignores legitimate code/JSON indentation & closing
    /// braces while catching degenerate lexical loops (`"amongst amongst..."`, `"I is a function..."`).
    /// Returns `(is_degeneration, ignored_syntax_repeat)`.
    fn detect_repetition(&self, next_tok: u32, is_lexical: bool) -> (bool, bool) {
        let n = self.recent_tokens.len();
        // 1. Immediate 1-gram repetition run >= 3 tokens (`x, x, x`)
        if n >= 2
            && self.recent_tokens[n - 1].0 == next_tok
            && self.recent_tokens[n - 2].0 == next_tok
        {
            if is_lexical {
                return (true, false);
            }
            // Pure syntax/whitespace repetition only triggers if extreme (>= 8 identical tokens)
            let run_len = self
                .recent_tokens
                .iter()
                .rev()
                .take_while(|&&(t, _)| t == next_tok)
                .count()
                + 1;
            return if run_len >= 8 { (true, false) } else { (false, true) };
        }
        let mut buf: Vec<(u32, bool)> = self.recent_tokens.iter().copied().collect();
        buf.push((next_tok, is_lexical));
        let len = buf.len();
        // 2. Immediate 2-gram cycle repeated 3x (`a, b, a, b, a, b`) with lexical content
        if len >= 6 {
            let a = buf[len - 2].0;
            let b = buf[len - 1].0;
            if buf[len - 4].0 == a
                && buf[len - 3].0 == b
                && buf[len - 6].0 == a
                && buf[len - 5].0 == b
            {
                let has_lex = buf[len - 2].1 || buf[len - 1].1;
                return if has_lex { (true, false) } else { (false, true) };
            }
        }
        // 3. 3-gram or 4-gram lexical suffix repeating inside recent 40-token window
        for ng in [3usize, 4usize] {
            if len >= ng * 2 {
                let pat = &buf[len - ng..];
                let lex_count = pat.iter().filter(|&&(_, lx)| lx).count();
                let mut hits = 0usize;
                for i in 0..=(len - ng) {
                    if (0..ng).all(|k| buf[i + k].0 == pat[k].0) {
                        hits += 1;
                    }
                }
                if hits >= 3 || (ng == 4 && hits >= 2 && lex_count >= 2) {
                    if lex_count >= 2 {
                        return (true, false);
                    }
                    return (false, true);
                }
            }
        }
        (false, false)
    }

    /// Computes exact `(top1_prob, norm_entropy)` from raw next-token logits and updates the
    /// closed-loop escape threshold & syntax-aware repetition recovery state.
    pub fn observe_logits_and_token(&mut self, token_id: u32, logits: &[f32]) {
        self.observe_logits_and_token_text(token_id, "x", logits);
    }

    /// Syntax-aware logits observer using the decoded token string so code/JSON indentation and
    /// closing delimiters do not cause false-positive repetition triggers.
    pub fn observe_logits_and_token_text(&mut self, token_id: u32, piece: &str, logits: &[f32]) {
        let is_lex = Self::is_lexical_token(piece);
        if logits.is_empty() {
            self.observe_token_stats_lexical(token_id, is_lex, 0.65, 0.25);
            return;
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0f64;
        let mut sum_e_log = 0.0f64;
        for &v in logits {
            let d = (v - max_l) as f64;
            if d > -30.0 {
                let e = d.exp();
                sum_e += e;
                sum_e_log += e * d;
            }
        }
        let sum_e = sum_e.max(1e-30);
        let top1_prob = (1.0 / sum_e).clamp(0.0, 1.0) as f32;
        let h = (sum_e.ln() - (sum_e_log / sum_e)).max(0.0);
        let norm_h = (h / (logits.len().min(1024) as f64).ln().max(1.0)).clamp(0.0, 1.0) as f32;
        self.observe_token_stats_lexical(token_id, is_lex, top1_prob, norm_h);
    }

    pub fn observe_token_stats(&mut self, token_id: u32, top1_prob: f32, norm_entropy: f32) {
        self.observe_token_stats_lexical(token_id, true, top1_prob, norm_entropy);
    }

    pub fn observe_token_stats_lexical(
        &mut self,
        token_id: u32,
        is_lexical: bool,
        top1_prob: f32,
        norm_entropy: f32,
    ) {
        let (rep, ignored_syn) = self.detect_repetition(token_id, is_lexical);
        if ignored_syn {
            self.syntax_repeats_ignored += 1;
        }
        if self.recent_tokens.len() >= 48 {
            self.recent_tokens.pop_front();
        }
        self.recent_tokens.push_back((token_id, is_lexical));

        // Update EMA-smoothed confidence & entropy for hysteresis stability
        if !self.ema_initialized {
            self.ema_top1_prob = top1_prob;
            self.ema_entropy = norm_entropy;
            self.ema_initialized = true;
        } else {
            let a = self.cfg.hysteresis_ema.clamp(0.0, 0.95);
            self.ema_top1_prob = a * self.ema_top1_prob + (1.0 - a) * top1_prob;
            self.ema_entropy = a * self.ema_entropy + (1.0 - a) * norm_entropy;
        }

        if rep {
            // Immediate override: restore full authoritative Transparent routing on degeneration!
            self.repetition_detections += 1;
            self.transparent_recovery_remaining = self.cfg.recovery_tokens.max(1);
            self.current_threshold = self.cfg.min_threshold;
            self.regime = AdaptationRegime::Permissive;
            self.dwell_count = 0;
            self.stable_streak = 0;
        } else if self.transparent_recovery_remaining > 0 {
            self.transparent_recovery_remaining -= 1;
            self.transparent_recovery_steps += 1;
            self.current_threshold = self.cfg.min_threshold;
            self.dwell_count += 1;
        } else {
            // Hysteresis bands + minimum dwell period before reversing direction
            let want_restrictive =
                self.ema_top1_prob >= self.cfg.high_confidence_prob && self.ema_entropy <= 0.22;
            let want_permissive =
                self.ema_top1_prob <= self.cfg.low_confidence_prob || self.ema_entropy >= 0.42;
            let dwell_ok = self.dwell_count >= self.cfg.min_dwell_tokens;

            if want_restrictive {
                if self.regime == AdaptationRegime::Permissive && !dwell_ok {
                    self.dwell_count += 1;
                    self.hysteresis_holds += 1;
                } else {
                    if self.regime != AdaptationRegime::Restrictive {
                        self.regime = AdaptationRegime::Restrictive;
                        self.dwell_count = 1;
                    } else {
                        self.dwell_count += 1;
                    }
                    self.stable_streak += 1;
                    let boost = if self.stable_streak >= 4 { 1.25 } else { 1.0 };
                    self.current_threshold = (self.current_threshold
                        + self.cfg.tighten_step * boost)
                        .clamp(self.cfg.min_threshold, self.cfg.max_threshold);
                    self.predictable_tightens += 1;
                }
            } else if want_permissive {
                if self.regime == AdaptationRegime::Restrictive && !dwell_ok {
                    self.dwell_count += 1;
                    self.hysteresis_holds += 1;
                } else {
                    if self.regime != AdaptationRegime::Permissive {
                        self.regime = AdaptationRegime::Permissive;
                        self.dwell_count = 1;
                    } else {
                        self.dwell_count += 1;
                    }
                    self.stable_streak = 0;
                    self.current_threshold = (self.current_threshold - self.cfg.relax_step)
                        .clamp(self.cfg.min_threshold, self.cfg.max_threshold);
                    self.uncertain_relaxes += 1;
                }
            } else {
                // Deadband (hysteresis neutral zone): hold dwell & gently drift toward baseline
                self.dwell_count += 1;
                self.stable_streak += 1;
                let delta = (self.cfg.initial_threshold - self.current_threshold).clamp(
                    -self.cfg.tighten_step * 0.4,
                    self.cfg.tighten_step * 0.4,
                );
                self.current_threshold = (self.current_threshold + delta)
                    .clamp(self.cfg.min_threshold, self.cfg.max_threshold);
            }
        }

        let eff_thr = self.current_threshold();
        self.steps_observed += 1;
        self.threshold_sum += eff_thr as f64;
        if eff_thr < self.min_observed {
            self.min_observed = eff_thr;
        }
        if eff_thr > self.max_observed {
            self.max_observed = eff_thr;
        }
    }

    pub fn telemetry(&self) -> SommelierQualityControllerTelemetry {
        SommelierQualityControllerTelemetry {
            steps_observed: self.steps_observed,
            final_threshold: self.current_threshold(),
            mean_threshold: if self.steps_observed > 0 {
                (self.threshold_sum / self.steps_observed as f64) as f32
            } else {
                self.current_threshold()
            },
            min_threshold_observed: self.min_observed,
            max_threshold_observed: self.max_observed,
            predictable_tightens: self.predictable_tightens,
            uncertain_relaxes: self.uncertain_relaxes,
            hysteresis_holds: self.hysteresis_holds,
            syntax_repeats_ignored: self.syntax_repeats_ignored,
            repetition_detections: self.repetition_detections,
            transparent_recovery_steps: self.transparent_recovery_steps,
        }
    }
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_escape_mass_disabled() -> f32 {
    1.01
}

fn default_shelf_ema() -> f32 {
    0.90
}

impl Default for SommelierRoutingConfig {
    fn default() -> Self {
        Self::transparent()
    }
}

impl SommelierRoutingConfig {
    pub fn transparent() -> Self {
        Self {
            mode: "transparent".into(),
            min_k: 0,
            mass_threshold: 1.0,
            n_groups: 0,
            active_groups: 0,
            shelf_ema_decay: 0.0,
            cache_affinity_bonus: 0.0,
            escape_margin: 0.0,
            escape_out_mass_threshold: 1.01,
            self_adjusting: None,
        }
    }

    pub fn native_sparse(min_k: usize, mass_threshold: f32) -> Self {
        Self {
            mode: format!("native-sparse(k>={min_k},p={mass_threshold:.2})"),
            min_k,
            mass_threshold: mass_threshold.clamp(0.5, 1.0),
            n_groups: 0,
            active_groups: 0,
            shelf_ema_decay: 0.0,
            cache_affinity_bonus: 0.0,
            escape_margin: 0.0,
            escape_out_mass_threshold: 1.01,
            self_adjusting: None,
        }
    }

    /// **Fast Mode**: Strict restricted shelves for maximum throughput (no dynamic cold escape).
    pub fn fast(
        n_groups: usize,
        active_groups: usize,
        shelf_ema_decay: f32,
        min_k: usize,
        mass_threshold: f32,
    ) -> Self {
        Self {
            mode: format!(
                "fast(g={active_groups}/{n_groups},ema={shelf_ema_decay:.2},k>={min_k},p={mass_threshold:.2})"
            ),
            min_k,
            mass_threshold: mass_threshold.clamp(0.5, 1.0),
            n_groups,
            active_groups,
            shelf_ema_decay: shelf_ema_decay.clamp(0.0, 0.995),
            cache_affinity_bonus: 0.0,
            escape_margin: 0.0,
            escape_out_mass_threshold: 1.01,
            self_adjusting: None,
        }
    }

    /// **Adaptive Mode**: Restricted resident shelves + dynamic quality escape whenever the router
    /// assigns substantial probability mass (`> escape_out_mass_threshold`) to experts outside the
    /// active shelves — balancing throughput and teacher intelligence!
    pub fn adaptive(
        n_groups: usize,
        active_groups: usize,
        shelf_ema_decay: f32,
        escape_out_mass_threshold: f32,
        min_k: usize,
        mass_threshold: f32,
    ) -> Self {
        Self {
            mode: format!(
                "adaptive(g={active_groups}/{n_groups},esc_mass={escape_out_mass_threshold:.2},k>={min_k},p={mass_threshold:.2})"
            ),
            min_k,
            mass_threshold: mass_threshold.clamp(0.5, 1.0),
            n_groups,
            active_groups,
            shelf_ema_decay: shelf_ema_decay.clamp(0.0, 0.995),
            cache_affinity_bonus: 0.15,
            escape_margin: 1.5,
            escape_out_mass_threshold: escape_out_mass_threshold.clamp(0.05, 1.01),
            self_adjusting: None,
        }
    }

    /// **Self-Adjusting Continuous Adaptive Mode**: Continuously adapts `escape_out_mass_threshold`
    /// based on token distribution certainty/entropy, per-layer out-of-shelf mass, and automatic
    /// transparent routing restoration on repetition/degeneration!
    pub fn self_adjusting_adaptive(
        n_groups: usize,
        active_groups: usize,
        shelf_ema_decay: f32,
        min_k: usize,
        mass_threshold: f32,
        sa_cfg: SelfAdjustingEscapeConfig,
    ) -> Self {
        let init = sa_cfg
            .initial_threshold
            .clamp(sa_cfg.min_threshold, sa_cfg.max_threshold);
        Self {
            mode: format!(
                "self-adjusting(g={active_groups}/{n_groups},thr={:.2}..{:.2},k>={min_k},p={mass_threshold:.2})",
                sa_cfg.min_threshold, sa_cfg.max_threshold
            ),
            min_k,
            mass_threshold: mass_threshold.clamp(0.5, 1.0),
            n_groups,
            active_groups,
            shelf_ema_decay: shelf_ema_decay.clamp(0.0, 0.995),
            cache_affinity_bonus: 0.15,
            escape_margin: 1.5,
            escape_out_mass_threshold: init,
            self_adjusting: Some(sa_cfg),
        }
    }

    pub fn native_hierarchical(
        n_groups: usize,
        active_groups: usize,
        shelf_ema_decay: f32,
        cache_affinity_bonus: f32,
        escape_margin: f32,
        min_k: usize,
        mass_threshold: f32,
    ) -> Self {
        Self {
            mode: format!(
                "native-hier(g={active_groups}/{n_groups},ema={shelf_ema_decay:.2},cb={cache_affinity_bonus:.2},k>={min_k},p={mass_threshold:.2})"
            ),
            min_k,
            mass_threshold: mass_threshold.clamp(0.5, 1.0),
            n_groups,
            active_groups,
            shelf_ema_decay: shelf_ema_decay.clamp(0.0, 0.995),
            cache_affinity_bonus: cache_affinity_bonus.max(0.0),
            escape_margin: escape_margin.max(0.0),
            escape_out_mass_threshold: 1.01,
            self_adjusting: None,
        }
    }

    pub fn is_transparent(&self) -> bool {
        self.n_groups <= 1
            && self.cache_affinity_bonus <= 0.0
            && (self.min_k == 0 || self.mass_threshold >= 0.9999)
    }
}

/// Compact `SMNATV01` overlay file storing **Sommelier-Native Locality-Trained Hierarchical Router**
/// weights that attach directly onto any existing `SOMM01` `.pinot` bottle (zero multi-GB re-download!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SommelierNativeRouterOverlay {
    pub model_id: String,
    pub version: String,
    pub n_layers: usize,
    pub n_experts: usize,
    pub dim: usize,
    pub n_groups: usize,
    pub default_active_groups: usize,
    pub default_min_k: usize,
    pub default_mass_threshold: f32,
    /// Per-layer expert -> shelf assignment (`[n_layers][n_experts]`, values in `0..n_groups`).
    pub expert_groups: Vec<Vec<u16>>,
    /// Per-layer learned shelf EMA smoothing factors (`[n_layers]`).
    pub layer_ema_decay: Vec<f32>,
    /// Per-layer trained locality-aware fine token routers (`[n_layers][n_experts * dim]`, optional).
    pub fine_routers_f32: Vec<Vec<f32>>,
    /// Per-layer trained hierarchical coarse shelf routers (`[n_layers][n_groups * dim]`, optional).
    pub group_routers_f32: Vec<Vec<f32>>,
}

impl SommelierNativeRouterOverlay {
    pub fn save_binary(&self, path: impl AsRef<Path>) -> Result<()> {
        let meta = serde_json::json!({
            "model_id": self.model_id,
            "version": self.version,
            "n_layers": self.n_layers,
            "n_experts": self.n_experts,
            "dim": self.dim,
            "n_groups": self.n_groups,
            "default_active_groups": self.default_active_groups,
            "default_min_k": self.default_min_k,
            "default_mass_threshold": self.default_mass_threshold,
            "expert_groups": self.expert_groups,
            "layer_ema_decay": self.layer_ema_decay,
            "has_fine_routers": !self.fine_routers_f32.is_empty(),
            "has_group_routers": !self.group_routers_f32.is_empty(),
        });
        let meta_bytes = serde_json::to_vec(&meta)?;
        let mut f = File::create(path.as_ref())?;
        f.write_all(SOMMELIER_NATIVE_ROUTER_MAGIC)?;
        f.write_all(&(meta_bytes.len() as u32).to_le_bytes())?;
        f.write_all(&meta_bytes)?;
        for r in &self.fine_routers_f32 {
            for &v in r {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        for g in &self.group_routers_f32 {
            for &v in g {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        f.flush()?;
        Ok(())
    }

    pub fn load_binary(path: impl AsRef<Path>) -> Result<Self> {
        let mut f = File::open(path.as_ref())?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != SOMMELIER_NATIVE_ROUTER_MAGIC {
            bail!("invalid SMNATV01 native router magic in {}", path.as_ref().display());
        }
        let mut len_b = [0u8; 4];
        f.read_exact(&mut len_b)?;
        let meta_len = u32::from_le_bytes(len_b) as usize;
        let mut meta_buf = vec![0u8; meta_len];
        f.read_exact(&mut meta_buf)?;
        let meta: serde_json::Value = serde_json::from_slice(&meta_buf)?;
        let n_layers = meta["n_layers"].as_u64().unwrap_or(0) as usize;
        let n_experts = meta["n_experts"].as_u64().unwrap_or(0) as usize;
        let dim = meta["dim"].as_u64().unwrap_or(0) as usize;
        let n_groups = meta["n_groups"].as_u64().unwrap_or(0) as usize;
        let has_fine = meta["has_fine_routers"].as_bool().unwrap_or(false);
        let has_group = meta["has_group_routers"].as_bool().unwrap_or(false);

        let mut read_f32_vec = |count: usize| -> Result<Vec<f32>> {
            let mut raw = vec![0u8; count * 4];
            f.read_exact(&mut raw)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        let mut fine_routers_f32 = Vec::new();
        if has_fine {
            for _ in 0..n_layers {
                fine_routers_f32.push(read_f32_vec(n_experts * dim)?);
            }
        }
        let mut group_routers_f32 = Vec::new();
        if has_group {
            for _ in 0..n_layers {
                group_routers_f32.push(read_f32_vec(n_groups * dim)?);
            }
        }

        let expert_groups: Vec<Vec<u16>> = serde_json::from_value(meta["expert_groups"].clone())?;
        let layer_ema_decay: Vec<f32> = serde_json::from_value(meta["layer_ema_decay"].clone())?;

        Ok(Self {
            model_id: meta["model_id"].as_str().unwrap_or("").into(),
            version: meta["version"].as_str().unwrap_or("0.1.0").into(),
            n_layers,
            n_experts,
            dim,
            n_groups,
            default_active_groups: meta["default_active_groups"].as_u64().unwrap_or(2) as usize,
            default_min_k: meta["default_min_k"].as_u64().unwrap_or(0) as usize,
            default_mass_threshold: meta["default_mass_threshold"].as_f64().unwrap_or(1.0) as f32,
            expert_groups,
            layer_ema_decay,
            fine_routers_f32,
            group_routers_f32,
        })
    }
}

/// Per-token Sommelier-Native routing decision + fidelity telemetry.
#[derive(Debug, Clone)]
pub struct RoutedExpertSelection {
    pub ids: Vec<u16>,
    pub weights: Vec<f32>,
    /// Fraction of the unmodified top-K probability mass retained by this selection (`1.0` = exact).
    pub mass_retained: f32,
    /// Number of cold out-of-shelf experts admitted via `escape_margin`.
    pub escape_triggers: u32,
}

/// Unified authoritative + Sommelier-Native sparse & hierarchical router selection.
///
/// Used identically on CPU (`SommelierEngine`) and Apple Metal (`SommelierBatchSession`) so
/// routing behavior is 100% bit-identical across backends.
#[allow(clippy::too_many_arguments)]
pub fn select_routed_experts(
    layer_idx: usize,
    router_logits: &[f32],
    top_k: usize,
    norm_topk_prob: bool,
    cfg: &SommelierRoutingConfig,
    expert_to_group: Option<&[u16]>,
    coarse_group_logits: Option<&[f32]>,
    shelf_ema: Option<&mut [f32]>,
    is_cached_fn: &dyn Fn(u16) -> bool,
) -> RoutedExpertSelection {
    let n_experts = router_logits.len();
    let max_r = router_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probs = vec![0.0f32; n_experts];
    let mut sum_r = 0.0f32;
    for e in 0..n_experts {
        let v = (router_logits[e] - max_r).exp();
        probs[e] = v;
        sum_r += v;
    }
    let inv_r = 1.0 / sum_r.max(1e-12);
    for p in &mut probs {
        *p *= inv_r;
    }

    // Reference original top-K mass (for exact fidelity tracking)
    let mut ref_probs = probs.clone();
    ref_probs.sort_by(|a, b| b.total_cmp(a));
    let ref_topk_mass: f32 = ref_probs.iter().take(top_k).sum::<f32>().max(1e-12);

    // Stage 1: Optional Hierarchical Coarse Shelf Selection
    let use_hier = cfg.n_groups > 1 && cfg.active_groups > 0 && cfg.active_groups < cfg.n_groups;
    let mut active_shelf_mask = vec![true; cfg.n_groups.max(1)];
    if use_hier {
        let g_cnt = cfg.n_groups;
        let mut g_scores = vec![0.0f32; g_cnt];
        if let Some(gl) = coarse_group_logits {
            // Trained coarse shelf router!
            let gm = gl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut gs = 0.0f32;
            for g in 0..g_cnt.min(gl.len()) {
                let v = (gl[g] - gm).exp();
                g_scores[g] = v;
                gs += v;
            }
            for v in &mut g_scores {
                *v /= gs.max(1e-12);
            }
        } else {
            // Aggregate probability mass per contiguous shelf (respecting physical cluster order!)
            let g_size = (n_experts + g_cnt - 1) / g_cnt;
            for (e, &p) in probs.iter().enumerate() {
                let g = expert_to_group
                    .and_then(|m| m.get(e).copied())
                    .map(|v| (v as usize).min(g_cnt - 1))
                    .unwrap_or((e / g_size.max(1)).min(g_cnt - 1));
                g_scores[g] += p;
            }
        }
        let mut effective_g = g_scores.clone();
        if let Some(ema) = shelf_ema {
            let decay = cfg.shelf_ema_decay;
            let initialized = ema.iter().any(|&v| v > 0.0);
            for g in 0..g_cnt.min(ema.len()) {
                ema[g] = if initialized {
                    decay * ema[g] + (1.0 - decay) * g_scores[g]
                } else {
                    g_scores[g]
                };
                effective_g[g] = ema[g];
            }
        }
        let mut g_rank: Vec<(usize, f32)> = effective_g.iter().copied().enumerate().collect();
        g_rank.sort_by(|a, b| b.1.total_cmp(&a.1));
        active_shelf_mask.fill(false);
        for &(g, _) in g_rank.iter().take(cfg.active_groups) {
            active_shelf_mask[g] = true;
        }
    }

    // Stage 2: Fine Expert Selection (within active shelves + optional cache bonus + escape hatch)
    let g_cnt = cfg.n_groups.max(1);
    let g_size = (n_experts + g_cnt - 1) / g_cnt;
    let group_of = |e: usize| -> usize {
        expert_to_group
            .and_then(|m| m.get(e).copied())
            .map(|v| (v as usize).min(g_cnt - 1))
            .unwrap_or((e / g_size.max(1)).min(g_cnt - 1))
    };

    // Determine best in-shelf raw logit AND unmodified top-K out-of-shelf probability mass fraction
    // for Dynamic Quality Escape (`Adaptive` mode)!
    let mut best_in_shelf_logit = f32::NEG_INFINITY;
    let mut mass_escape_triggered = false;
    if use_hier {
        for e in 0..n_experts {
            if active_shelf_mask[group_of(e)] && router_logits[e] > best_in_shelf_logit {
                best_in_shelf_logit = router_logits[e];
            }
        }
        if cfg.escape_out_mass_threshold < 1.0 {
            let mut orig_rank: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
            orig_rank.sort_by(|a, b| b.1.total_cmp(&a.1));
            let in_shelf_topk_mass: f32 = orig_rank
                .iter()
                .take(top_k)
                .filter(|&&(e, _)| active_shelf_mask[group_of(e)])
                .map(|&(_, p)| p)
                .sum();
            let out_topk_frac = 1.0 - (in_shelf_topk_mass / ref_topk_mass);
            if out_topk_frac > cfg.escape_out_mass_threshold {
                mass_escape_triggered = true;
            }
        }
    }

    let mut ranked: Vec<(u16, f32, f32, bool)> = Vec::with_capacity(n_experts);
    for e in 0..n_experts {
        let in_shelf = !use_hier || active_shelf_mask[group_of(e)];
        let escaped = !in_shelf
            && (mass_escape_triggered
                || (cfg.escape_margin > 0.0
                    && router_logits[e] > best_in_shelf_logit + cfg.escape_margin));
        if !in_shelf && !escaped {
            continue;
        }
        let mut score = router_logits[e];
        if cfg.cache_affinity_bonus > 0.0 && is_cached_fn(e as u16) {
            score += cfg.cache_affinity_bonus;
        }
        ranked.push((e as u16, score, probs[e], escaped));
    }
    if ranked.len() < top_k {
        // Safety fallback if shelf size < top_k
        ranked.clear();
        for e in 0..n_experts {
            let mut score = router_logits[e];
            if cfg.cache_affinity_bonus > 0.0 && is_cached_fn(e as u16) {
                score += cfg.cache_affinity_bonus;
            }
            ranked.push((e as u16, score, probs[e], false));
        }
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(top_k);

    // Stage 3: Adaptive Sparse-K Mass Pruning (drop tiny low-weight tail experts!)
    let effective_min_k = if cfg.min_k > 0 {
        cfg.min_k.min(top_k)
    } else {
        top_k
    };
    let mut keep_n = ranked.len();
    if effective_min_k < ranked.len() && cfg.mass_threshold < 0.9999 {
        let sel_mass: f32 = ranked.iter().map(|r| r.2).sum::<f32>().max(1e-12);
        let mut cum = 0.0f32;
        for (idx, r) in ranked.iter().enumerate() {
            cum += r.2 / sel_mass;
            if idx + 1 >= effective_min_k && cum >= cfg.mass_threshold {
                keep_n = idx + 1;
                break;
            }
        }
    }
    ranked.truncate(keep_n);

    let retained_mass: f32 = ranked.iter().map(|r| r.2).sum::<f32>() / ref_topk_mass;
    let escape_triggers = ranked.iter().filter(|r| r.3).count() as u32;
    let mut ids: Vec<u16> = ranked.iter().map(|r| r.0).collect();
    let mut weights: Vec<f32> = ranked.iter().map(|r| r.2).collect();
    let wsum: f32 = weights.iter().sum();
    if wsum > 0.0 {
        if norm_topk_prob {
            for w in &mut weights {
                *w /= wsum;
            }
        } else if !cfg.is_transparent() {
            // Preserve the unmodified model's exact MoE residual scale (`ref_topk_mass`, e.g. ~0.25 on OLMoE!)
            let scale = (ref_topk_mass / wsum).min(3.0);
            for w in &mut weights {
                *w *= scale;
            }
        }
    }
    let _ = layer_idx;
    if ids.is_empty() {
        ids.push(0);
        weights.push(1.0);
    }
    RoutedExpertSelection {
        ids,
        weights,
        mass_retained: retained_mass.min(1.0),
        escape_triggers,
    }
}

/// Unique expert coordinate `(layer_id, expert_id)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExpertKey {
    pub layer_id: u16,
    pub expert_id: u16,
}

impl ExpertKey {
    #[inline]
    pub fn new(layer_id: usize, expert_id: usize) -> Self {
        Self {
            layer_id: layer_id as u16,
            expert_id: expert_id as u16,
        }
    }
}

fn default_expert_quant_tier() -> ExpertQuantTier {
    ExpertQuantTier::Q4_0
}

fn default_pbp4_gamma_q2() -> f32 {
    0.90
}

fn default_pbp4_gamma_q3() -> f32 {
    0.99
}

/// Identifies one of the three strictly additive `PBP4_G64` bit-planes on disk and in GPU RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pbp4Plane {
    /// Base 2-bit MSB plane (`2.50 bpp = 0.50x Q4_0`).
    P2,
    /// `+1 bit` refinement plane (`+1.00 bpp = 0.20x Q4_0`, upgrades `L2 -> L3`).
    P3,
    /// `+1 bit` refinement plane (`+1.00 bpp = 0.20x Q4_0`, upgrades `L3 -> L4`).
    P4,
}

/// Embedded per-expert directory entry enabling direct `O(1)` NVMe / OPFS offset reads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertIndexEntry {
    #[serde(alias = "layer")]
    pub layer_id: u16,
    #[serde(alias = "expert")]
    pub expert_id: u16,
    /// Absolute byte offset in the `.pinot` Sommelier file (4 KiB page aligned).
    /// For `Pbp4` bottles, this points to the `P2` base plane `[gate | up | down]`.
    pub file_offset: u64,
    /// Total contiguous byte length of `[w_gate | w_up | w_down]` (or `P2` base plane for `Pbp4`).
    pub byte_len: u64,
    pub gate_len: u32,
    pub up_len: u32,
    pub down_len: u32,
    #[serde(default = "default_expert_quant_tier")]
    pub quant_tier: ExpertQuantTier,
    /// Empirical activation frequency in `[0, 1]` from telemetry traces.
    #[serde(default)]
    pub activation_freq: f32,
    /// Co-activation cluster identifier (experts in the same cluster sit contiguously on disk).
    #[serde(default)]
    pub cluster_id: u16,
    /// Physical sequential slot index on disk (`0..n_experts` within its layer).
    #[serde(default)]
    pub disk_order: u32,
    /// First 8 bytes of SHA-256 of the raw expert slab payload (hex) for integrity checks.
    #[serde(default)]
    pub sha256_prefix: String,
    /// Sommelier v9 `PBP4` Delta Plane `P3` (`+1.00 bpp`) absolute file offset (4 KiB aligned).
    #[serde(default)]
    pub p3_file_offset: u64,
    /// Sommelier v9 `PBP4` Delta Plane `P3` total byte length (`[gate_p3 | up_p3 | down_p3]`).
    #[serde(default)]
    pub p3_byte_len: u64,
    /// Sommelier v9 `PBP4` Delta Plane `P4` (`+1.00 bpp`) absolute file offset (4 KiB aligned).
    #[serde(default)]
    pub p4_file_offset: u64,
    /// Sommelier v9 `PBP4` Delta Plane `P4` total byte length (`[gate_p4 | up_p4 | down_p4]`).
    #[serde(default)]
    pub p4_byte_len: u64,
}

impl ExpertIndexEntry {
    pub fn key(&self) -> ExpertKey {
        ExpertKey {
            layer_id: self.layer_id,
            expert_id: self.expert_id,
        }
    }

    #[inline]
    pub fn plane_span(&self, plane: Pbp4Plane) -> (u64, u64) {
        match plane {
            Pbp4Plane::P2 => (self.file_offset, self.byte_len),
            Pbp4Plane::P3 => (self.p3_file_offset, self.p3_byte_len),
            Pbp4Plane::P4 => (self.p4_file_offset, self.p4_byte_len),
        }
    }
}

/// Compact empirical co-activation and cross-layer transition probabilities stored in `SOMM01`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExpertAffinityTable {
    /// For each `(layer, expert)` index `l * E + e`, top co-activated experts in the SAME layer: `(other_e, prob)`.
    #[serde(default)]
    pub same_layer_coact: Vec<Vec<(u16, f32)>>,
    /// For each lookahead `h` (`1..=max_lookahead`), flat table indexed by `l * E + e` of `(next_expert_at_l_plus_h, prob)`.
    #[serde(default)]
    pub cross_layer_transitions: Vec<Vec<Vec<(u16, f32)>>>,
    /// Number of trace tokens used to estimate these tables.
    #[serde(default)]
    pub trace_tokens_observed: u64,
}

/// Header JSON embedded at the start of every `SOMM01` `.pinot` Sommelier bottle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SommelierHeader {
    pub info: BottleInfo,
    pub arch: SommelierArchConfig,
    pub tokenizer: PinotTokenizerData,
    /// Absolute byte offset where the always-resident skeleton tensor blob begins.
    pub resident_base_offset: u64,
    pub resident_byte_len: u64,
    /// Offsets inside `resident_tensors` are relative to `resident_base_offset`.
    pub resident_tensors: Vec<TensorEntry>,
    /// Flat directory of all `n_layers * n_experts` indexed expert slabs.
    pub expert_index: Vec<ExpertIndexEntry>,
    /// Empirical co-activation & cross-layer transition metadata.
    #[serde(default)]
    pub affinity: ExpertAffinityTable,
    /// Whether expert slabs on disk have been physically re-packed by co-activation clusters.
    #[serde(default)]
    pub clustered_layout: bool,
    /// Optional embedded Grexie Ed25519 signature covering this Cellar bottle.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grexie_signature: Option<solid_pinot_core::GrexieBottleSignature>,
    /// Sommelier v9 `PBP4_G64` optimal Level-2 affine shrinkage factor (`default = 0.90`).
    #[serde(default = "default_pbp4_gamma_q2")]
    pub pbp4_gamma_q2: f32,
    /// Sommelier v9 `PBP4_G64` optimal Level-3 affine shrinkage factor (`default = 0.96`).
    #[serde(default = "default_pbp4_gamma_q3")]
    pub pbp4_gamma_q3: f32,
    /// Contiguous section byte offset where ALL `P2` base planes start (for progressive streaming).
    #[serde(default)]
    pub pbp4_p2_section_offset: u64,
    /// Contiguous section byte offset where ALL `P3` delta planes start (for progressive streaming).
    #[serde(default)]
    pub pbp4_p3_section_offset: u64,
    /// Contiguous section byte offset where ALL `P4` delta planes start (for progressive streaming).
    #[serde(default)]
    pub pbp4_p4_section_offset: u64,
}

impl SommelierHeader {
    #[inline]
    pub fn is_pbp4(&self) -> bool {
        self.expert_index
            .first()
            .map(|e| e.quant_tier == ExpertQuantTier::Pbp4)
            .unwrap_or(false)
    }
}

// ---------------------------------------------------------------------------
// Recording & Replaying Real Expert Activation Traces
// ---------------------------------------------------------------------------

/// Single token's authoritative MoE routing decisions across all layers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenRoutingRecord {
    pub token_pos: u32,
    pub token_id: u32,
    /// Selected top-K expert IDs per layer: `[n_layers][top_k]`.
    pub layer_experts: Vec<Vec<u16>>,
    /// Authoritative normalized routing weights per layer: `[n_layers][top_k]`.
    pub layer_weights: Vec<Vec<f32>>,
    /// Optional compact 64-d hidden summary or top-M router logits for neural predictor training.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layer_hidden_proj: Vec<Vec<f32>>,
}

/// Complete trace of a prompt/generation workload (coding, conversation, reasoning, long-context).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadActivationTrace {
    pub workload_name: String,
    pub model_id: String,
    pub n_layers: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub tokens: Vec<TokenRoutingRecord>,
}

/// Empirical locality statistics measured directly from a real activation trace.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceLocalityStats {
    pub workload_name: String,
    pub n_tokens: usize,
    pub total_activations: usize,
    /// Fraction of all activations covered by the hottest 10%, 25%, and 50% of experts per layer.
    pub top10_pct_coverage: f64,
    pub top25_pct_coverage: f64,
    pub top50_pct_coverage: f64,
    /// Mean fraction of a token's top-K experts at layer `l` that were ALSO active on token `t-1` (temporal reuse).
    pub token_to_token_overlap: f64,
    /// Mean fraction of a token's top-K experts seen within the last 8 tokens.
    pub window8_reuse_rate: f64,
    /// Mean unique experts activated per layer across the entire workload.
    pub mean_unique_experts_per_layer: f64,
    /// Mean normalized Shannon entropy of expert selection distribution (`1.0` = uniform, lower = more skewed/cacheable).
    pub mean_routing_entropy_norm: f64,
}

impl WorkloadActivationTrace {
    pub fn compute_locality_stats(&self) -> TraceLocalityStats {
        let l_cnt = self.n_layers.max(1);
        let e_cnt = self.n_experts.max(1);
        let mut counts = vec![vec![0u64; e_cnt]; l_cnt];
        let mut total_acts = 0usize;
        let mut overlap_sum = 0.0f64;
        let mut overlap_den = 0usize;
        let mut win8_hits = 0usize;
        let mut win8_total = 0usize;

        let mut recent_sets: Vec<VecDeque<Vec<u16>>> =
            (0..l_cnt).map(|_| VecDeque::with_capacity(9)).collect();

        for (ti, tok) in self.tokens.iter().enumerate() {
            for (l, exps) in tok.layer_experts.iter().enumerate().take(l_cnt) {
                for &e in exps {
                    if (e as usize) < e_cnt {
                        counts[l][e as usize] += 1;
                    }
                }
                total_acts += exps.len();
                if ti > 0 {
                    if let Some(prev) = recent_sets[l].back() {
                        let shared = exps.iter().filter(|e| prev.contains(e)).count();
                        overlap_sum += shared as f64 / exps.len().max(1) as f64;
                        overlap_den += 1;
                    }
                    let mut in_win = HashSet::new();
                    for past in &recent_sets[l] {
                        for &e in past {
                            in_win.insert(e);
                        }
                    }
                    for &e in exps {
                        if in_win.contains(&e) {
                            win8_hits += 1;
                        }
                        win8_total += 1;
                    }
                }
                recent_sets[l].push_back(exps.clone());
                if recent_sets[l].len() > 8 {
                    recent_sets[l].pop_front();
                }
            }
        }

        let mut top10_sum = 0.0f64;
        let mut top25_sum = 0.0f64;
        let mut top50_sum = 0.0f64;
        let mut uniq_sum = 0.0f64;
        let mut ent_sum = 0.0f64;
        let max_ent = (e_cnt as f64).ln().max(1e-9);
        let k10 = ((e_cnt as f64 * 0.10).ceil() as usize).max(1).min(e_cnt);
        let k25 = ((e_cnt as f64 * 0.25).ceil() as usize).max(1).min(e_cnt);
        let k50 = ((e_cnt as f64 * 0.50).ceil() as usize).max(1).min(e_cnt);

        for l in 0..l_cnt {
            let mut c = counts[l].clone();
            let tot: u64 = c.iter().sum();
            uniq_sum += c.iter().filter(|&&v| v > 0).count() as f64;
            if tot == 0 {
                continue;
            }
            let mut h = 0.0f64;
            for &v in &c {
                if v > 0 {
                    let p = v as f64 / tot as f64;
                    h -= p * p.ln();
                }
            }
            ent_sum += h / max_ent;
            c.sort_unstable_by(|a, b| b.cmp(a));
            top10_sum += c[..k10].iter().sum::<u64>() as f64 / tot as f64;
            top25_sum += c[..k25].iter().sum::<u64>() as f64 / tot as f64;
            top50_sum += c[..k50].iter().sum::<u64>() as f64 / tot as f64;
        }

        TraceLocalityStats {
            workload_name: self.workload_name.clone(),
            n_tokens: self.tokens.len(),
            total_activations: total_acts,
            top10_pct_coverage: top10_sum / l_cnt as f64,
            top25_pct_coverage: top25_sum / l_cnt as f64,
            top50_pct_coverage: top50_sum / l_cnt as f64,
            token_to_token_overlap: if overlap_den > 0 {
                overlap_sum / overlap_den as f64
            } else {
                0.0
            },
            window8_reuse_rate: if win8_total > 0 {
                win8_hits as f64 / win8_total as f64
            } else {
                0.0
            },
            mean_unique_experts_per_layer: uniq_sum / l_cnt as f64,
            mean_routing_entropy_norm: ent_sum / l_cnt as f64,
        }
    }

    /// Computes the empirical **Working-Set Saturation Curve**: unique experts & bytes touched
    /// after `1, 5, 10, 25, 50, 100, 150, 200, 250, 300, 500, 1000, ...` tokens within one task,
    /// plus global Zipf traffic coverage across top 10% / 20% / 25% / 33% / 50% of all model experts.
    pub fn compute_working_set_saturation(&self, expert_bytes: u64) -> WorkingSetSaturationReport {
        let total_model = (self.n_layers * self.n_experts).max(1);
        let checkpoints: &[usize] = &[
            1, 5, 10, 25, 50, 100, 150, 200, 250, 300, 500, 1000, 2500, 5000, 10000,
        ];
        let mut seen: HashSet<ExpertKey> = HashSet::with_capacity(total_model);
        let mut counts: HashMap<ExpertKey, u64> = HashMap::with_capacity(total_model);
        let mut curve = Vec::new();
        let mut prev_t = 0usize;
        let mut prev_uniq = 0usize;

        for (idx, tok) in self.tokens.iter().enumerate() {
            let t = idx + 1;
            for (l, exps) in tok.layer_experts.iter().enumerate().take(self.n_layers) {
                for &e in exps {
                    let k = ExpertKey::new(l, e as usize);
                    seen.insert(k);
                    *counts.entry(k).or_insert(0) += 1;
                }
            }
            if checkpoints.contains(&t) || t == self.tokens.len() {
                let u = seen.len();
                let bytes = u as u64 * expert_bytes;
                let dt = (t - prev_t).max(1) as f64;
                let marg = (u.saturating_sub(prev_uniq)) as f64 / dt;
                curve.push(WorkingSetSaturationPoint {
                    tokens_seen: t,
                    unique_experts: u,
                    unique_bytes: bytes,
                    unique_mb: ((bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
                    pct_of_model_experts: ((u as f64 / total_model as f64) * 10000.0).round() / 100.0,
                    marginal_new_experts_per_token: (marg * 1000.0).round() / 1000.0,
                });
                prev_t = t;
                prev_uniq = u;
            }
        }

        let mut ranked: Vec<u64> = counts.values().copied().collect();
        ranked.sort_unstable_by(|a, b| b.cmp(a));
        let total_acts: u64 = ranked.iter().sum::<u64>().max(1);
        let cov = |frac: f64| -> f64 {
            let k = ((total_model as f64 * frac).ceil() as usize).clamp(1, ranked.len());
            let s: u64 = ranked.iter().take(k).sum();
            ((s as f64 / total_acts as f64) * 10000.0).round() / 10000.0
        };

        let final_u = seen.len();
        let final_mb = (((final_u as u64 * expert_bytes) as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
        WorkingSetSaturationReport {
            workload_name: self.workload_name.clone(),
            total_tokens: self.tokens.len(),
            total_model_experts: total_model,
            expert_bytes,
            final_unique_experts: final_u,
            final_unique_mb: final_mb,
            final_pct_of_model: ((final_u as f64 / total_model as f64) * 10000.0).round() / 100.0,
            traffic_covered_by_top10_pct: cov(0.10),
            traffic_covered_by_top20_pct: cov(0.20),
            traffic_covered_by_top25_pct: cov(0.25),
            traffic_covered_by_top33_pct: cov(0.33),
            traffic_covered_by_top50_pct: cov(0.50),
            curve,
        }
    }

    /// Extracts the top `limit` hottest experts from this trace (used by Level-1 Firewater task
    /// semantic working-set warm-loading from disjoint training traces!).
    pub fn top_working_set(&self, limit: usize) -> Vec<ExpertKey> {
        let mut counts: HashMap<ExpertKey, u64> = HashMap::new();
        for tok in &self.tokens {
            for (l, exps) in tok.layer_experts.iter().enumerate().take(self.n_layers) {
                for &e in exps {
                    *counts.entry(ExpertKey::new(l, e as usize)).or_insert(0) += 1;
                }
            }
        }
        let mut ranked: Vec<(ExpertKey, u64)> = counts.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.into_iter().take(limit).map(|(k, _)| k).collect()
    }
}

// ---------------------------------------------------------------------------
// Co-Activation Clustering, Affinity Builder & Streaming Disk Repacker
// ---------------------------------------------------------------------------

/// Builds empirical activation frequencies, co-activation clusters (contiguous disk order per layer),
/// and cross-layer Markov transition tables (`lookahead = 1..=max_lookahead`) from real traces.
pub fn build_affinity_and_clusters(
    traces: &[&WorkloadActivationTrace],
    n_layers: usize,
    n_experts: usize,
    max_lookahead: usize,
    top_neighbors: usize,
) -> (Vec<f32>, Vec<Vec<u16>>, ExpertAffinityTable) {
    let total_e = n_layers * n_experts;
    let mut freq_counts = vec![0u64; total_e];
    let mut same_coact = vec![vec![0u32; n_experts]; total_e];
    let mut trans: Vec<Vec<Vec<u32>>> = (0..max_lookahead)
        .map(|_| vec![vec![0u32; n_experts]; total_e])
        .collect();
    let mut total_tokens = 0u64;

    for tr in traces {
        for tok in &tr.tokens {
            total_tokens += 1;
            for l in 0..n_layers.min(tok.layer_experts.len()) {
                let exps = &tok.layer_experts[l];
                for &ea in exps {
                    if (ea as usize) >= n_experts {
                        continue;
                    }
                    let idx_a = l * n_experts + ea as usize;
                    freq_counts[idx_a] += 1;
                    for &eb in exps {
                        if eb != ea && (eb as usize) < n_experts {
                            same_coact[idx_a][eb as usize] += 1;
                        }
                    }
                    for h in 1..=max_lookahead {
                        if l + h < n_layers && l + h < tok.layer_experts.len() {
                            for &en in &tok.layer_experts[l + h] {
                                if (en as usize) < n_experts {
                                    trans[h - 1][idx_a][en as usize] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let denom = total_tokens.max(1) as f32;
    let freqs: Vec<f32> = freq_counts.iter().map(|&c| c as f32 / denom).collect();

    // Build top-M same-layer co-activation & cross-layer transition tables
    let mut same_layer_coact = Vec::with_capacity(total_e);
    for idx in 0..total_e {
        let base = freq_counts[idx].max(1) as f32;
        let mut pairs: Vec<(u16, f32)> = same_coact[idx]
            .iter()
            .enumerate()
            .filter(|(_, &c)| c > 0)
            .map(|(e, &c)| (e as u16, (c as f32 / base).min(1.0)))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(top_neighbors);
        same_layer_coact.push(pairs);
    }

    let mut cross_layer_transitions = Vec::with_capacity(max_lookahead);
    for h in 0..max_lookahead {
        let mut h_tab = Vec::with_capacity(total_e);
        for idx in 0..total_e {
            let base = freq_counts[idx].max(1) as f32;
            let mut pairs: Vec<(u16, f32)> = trans[h][idx]
                .iter()
                .enumerate()
                .filter(|(_, &c)| c > 0)
                .map(|(e, &c)| (e as u16, (c as f32 / base).min(1.0)))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
            pairs.truncate(top_neighbors);
            h_tab.push(pairs);
        }
        cross_layer_transitions.push(h_tab);
    }

    // Greedy co-activation chaining per layer so frequently co-activated experts sit physically
    // adjacent on disk (minimizing NVMe seeks and enabling coalesced multi-expert reads!).
    let mut layer_disk_orders = Vec::with_capacity(n_layers);
    for l in 0..n_layers {
        let mut remaining: Vec<u16> = (0..n_experts as u16).collect();
        // Sort initial seeds by descending frequency
        remaining.sort_by(|&a, &b| {
            freq_counts[l * n_experts + b as usize].cmp(&freq_counts[l * n_experts + a as usize])
        });
        let mut ordered: Vec<u16> = Vec::with_capacity(n_experts);
        if let Some(first) = remaining.first().copied() {
            ordered.push(first);
            remaining.remove(0);
        }
        while !remaining.is_empty() {
            // Maximize co-activation affinity with the trailing window of 4 placed experts
            let win_start = ordered.len().saturating_sub(4);
            let window = &ordered[win_start..];
            let mut best_pos = 0usize;
            let mut best_score = -1.0f64;
            for (pos, &cand) in remaining.iter().enumerate() {
                let mut aff = 0.0f64;
                for (wi, &prev) in window.iter().enumerate() {
                    let recency_w = (wi + 1) as f64;
                    aff += recency_w * (same_coact[l * n_experts + prev as usize][cand as usize] as f64);
                }
                // Tie-break by activation frequency so hot experts cluster at the front of each layer
                let score = aff * 1000.0 + (freq_counts[l * n_experts + cand as usize] as f64);
                if score > best_score {
                    best_score = score;
                    best_pos = pos;
                }
            }
            let next_e = remaining.remove(best_pos);
            ordered.push(next_e);
        }
        layer_disk_orders.push(ordered);
    }

    let affinity = ExpertAffinityTable {
        same_layer_coact,
        cross_layer_transitions,
        trace_tokens_observed: total_tokens,
    };
    (freqs, layer_disk_orders, affinity)
}

/// Streams an existing `SOMM01` file into a physically re-clustered `SOMM01` file in O(1) RAM
/// (one expert slab buffer at a time) using empirical co-activation clusters and embeds the
/// updated `ExpertAffinityTable`.
pub fn repack_sommelier_clustered(
    src_path: &Path,
    dst_path: &Path,
    traces: &[&WorkloadActivationTrace],
    max_lookahead: usize,
) -> Result<SommelierHeader> {
    let src = SommelierFile::open(src_path, false)?;
    let arch = src.header.arch.clone();
    let (freqs, layer_orders, affinity) =
        build_affinity_and_clusters(traces, arch.n_layers, arch.n_experts, max_lookahead, 16);

    // Prepare updated header skeleton (we'll patch exact offsets once layout is fixed)
    let mut new_entries: Vec<ExpertIndexEntry> = Vec::with_capacity(src.header.expert_index.len());
    let cluster_size = arch.top_k.max(4);
    for l in 0..arch.n_layers {
        for (disk_slot, &eid) in layer_orders[l].iter().enumerate() {
            let old = src
                .expert_entry(ExpertKey::new(l, eid as usize))
                .ok_or_else(|| anyhow!("missing expert ({l}, {eid}) in source SOMM01"))?;
            let mut e = old.clone();
            e.activation_freq = freqs[l * arch.n_experts + eid as usize];
            e.disk_order = disk_slot as u32;
            e.cluster_id = (disk_slot / cluster_size) as u16;
            new_entries.push(e);
        }
    }

    // Read resident skeleton blob once
    let mut resident_blob = vec![0u8; src.header.resident_byte_len as usize];
    read_exact_at_file(&src.file, &mut resident_blob, src.header.resident_base_offset)?;

    let mut new_header = SommelierHeader {
        info: src.header.info.clone(),
        arch: src.header.arch.clone(),
        tokenizer: src.header.tokenizer.clone(),
        resident_base_offset: 0,
        resident_byte_len: resident_blob.len() as u64,
        resident_tensors: src.header.resident_tensors.clone(),
        expert_index: new_entries,
        affinity,
        clustered_layout: true,
        grexie_signature: None,
        pbp4_gamma_q2: default_pbp4_gamma_q2(),
        pbp4_gamma_q3: default_pbp4_gamma_q3(),
        pbp4_p2_section_offset: 0,
        pbp4_p3_section_offset: 0,
        pbp4_p4_section_offset: 0,
    };

    // Two-pass header size stabilization (since JSON offset digits may grow slightly)
    let mut header_bytes = Vec::new();
    for _ in 0..3 {
        let est_hdr_end = 12 + header_bytes.len().max(4096) as u64;
        let res_off = align_up(est_hdr_end, SOMMELIER_PAGE_ALIGN);
        new_header.resident_base_offset = res_off;
        let mut cursor = align_up(res_off + new_header.resident_byte_len, SOMMELIER_PAGE_ALIGN);
        for ent in &mut new_header.expert_index {
            ent.file_offset = cursor;
            cursor = align_up(cursor + ent.byte_len, SOMMELIER_PAGE_ALIGN);
        }
        header_bytes = serde_json::to_vec(&new_header)?;
        if 12 + (header_bytes.len() as u64) <= res_off {
            break;
        }
    }

    let tmp_path = dst_path.with_extension("pinot.repack_tmp");
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    set_file_nocache(&out, true);
    out.write_all(SOMMELIER_MAGIC)?;
    out.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
    out.write_all(&header_bytes)?;

    // Pad to resident_base_offset
    write_zero_pad(&mut out, new_header.resident_base_offset)?;
    out.write_all(&resident_blob)?;

    // Stream expert slabs in new clustered physical disk order
    let mut slab_buf = Vec::new();
    for ent in &new_header.expert_index {
        let old = src
            .expert_entry(ent.key())
            .ok_or_else(|| anyhow!("missing source expert {:?}", ent.key()))?;
        slab_buf.resize(old.byte_len as usize, 0);
        read_exact_at_file(&src.file, &mut slab_buf, old.file_offset)?;
        write_zero_pad(&mut out, ent.file_offset)?;
        out.write_all(&slab_buf)?;
    }
    out.flush()?;
    drop(out);
    std::fs::rename(&tmp_path, dst_path)?;
    Ok(new_header)
}

/// Summary report emitted by [`repack_sommelier_tiered_precision`] and [`repack_sommelier_3tier_precision`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TieredRepackReport {
    pub src_path: String,
    pub dst_path: String,
    pub hot_fraction: f64,
    #[serde(default)]
    pub warm_q3_fraction: f64,
    #[serde(default)]
    pub guard_boundary_layers: bool,
    #[serde(default)]
    pub hessian_weighted: bool,
    pub total_experts: usize,
    pub q4_hot_experts: usize,
    #[serde(default)]
    pub q3_warm_experts: usize,
    pub q2_cold_experts: usize,
    pub hot_mass_covered_on_train: f64,
    #[serde(default)]
    pub q4_or_q3_mass_covered_on_train: f64,
    pub src_expert_bytes: u64,
    pub dst_expert_bytes: u64,
    pub compression_ratio: f64,
    pub elapsed_secs: f64,
}

/// Backward-compatible 2-tier (`Q4_0` hot / `Q2_G64` cold) wrapper around [`repack_sommelier_3tier_precision`].
pub fn repack_sommelier_tiered_precision(
    src_path: &Path,
    dst_path: &Path,
    traces: &[&WorkloadActivationTrace],
    hot_fraction: f64,
    max_lookahead: usize,
) -> Result<(SommelierHeader, TieredRepackReport)> {
    repack_sommelier_3tier_precision(
        src_path,
        dst_path,
        traces,
        hot_fraction,
        0.0,
        false,
        None,
        max_lookahead,
    )
}

/// Streams an existing `SOMM01` bottle into a **Sommelier v8 3-Tier Quality-First** `SOMM01` bottle
/// (`Q4_0` Hot Core + `Q3_G64` Warm Mid + `Q2_G64` Cold Tail) in O(1) RAM:
/// - Ranks each layer's `E` experts strictly from disjoint `traces` (zero held-out leakage).
/// - Assigns top `hot_q4_fraction` to lossless `Q4_0` (`5.00 bpp`), next `warm_q3_fraction` to
///   2-iteration ALS `Q3_G64` (`3.50 bpp`, `3.8x` lower MSE than `Q2_G64`), and remaining tail to
///   2-iteration ALS `Q2_G64` (`2.50 bpp`).
/// - When `guard_boundary_layers == true`, promotes any `Q2_0` experts in sensitive architectural
///   anchor layers (first `min(4, n_layers/8)` layers, last `2` layers, and hybrid full-attention
///   layers) to `Q3_0` to eliminate early routing cascades!
/// - When `layer_in_rms2` (`[n_layers][dim]` per-layer `E[x_c^2]` diagonal Hessian) is provided,
///   quantizes `w_gate` and `w_up` with input-channel importance weighting at zero runtime overhead!
#[allow(clippy::too_many_arguments)]
pub fn repack_sommelier_3tier_precision(
    src_path: &Path,
    dst_path: &Path,
    traces: &[&WorkloadActivationTrace],
    hot_q4_fraction: f64,
    warm_q3_fraction: f64,
    guard_boundary_layers: bool,
    layer_in_rms2: Option<&[Vec<f32>]>,
    max_lookahead: usize,
) -> Result<(SommelierHeader, TieredRepackReport)> {
    let t0 = Instant::now();
    let src = SommelierFile::open(src_path, true)?;
    let arch = src.header.arch.clone();
    if arch.dim % Q2_G64_BLOCK_SIZE != 0 || arch.moe_intermediate_size % Q2_G64_BLOCK_SIZE != 0 {
        bail!(
            "Q2_G64/Q3_G64 tiered repack requires dim ({}) and moe_intermediate_size ({}) divisible by {}",
            arch.dim,
            arch.moe_intermediate_size,
            Q2_G64_BLOCK_SIZE
        );
    }

    let hot_frac = hot_q4_fraction.clamp(0.0, 1.0);
    let warm_frac = warm_q3_fraction.clamp(0.0, 1.0 - hot_frac);
    let (freqs, layer_orders, affinity) = if !traces.is_empty() {
        build_affinity_and_clusters(traces, arch.n_layers, arch.n_experts, max_lookahead, 16)
    } else {
        let mut f = vec![0.0f32; arch.n_layers * arch.n_experts];
        for ent in &src.header.expert_index {
            let idx = ent.layer_id as usize * arch.n_experts + ent.expert_id as usize;
            if idx < f.len() {
                f[idx] = ent.activation_freq;
            }
        }
        let orders: Vec<Vec<u16>> = (0..arch.n_layers)
            .map(|l| {
                let mut v: Vec<u16> = (0..arch.n_experts as u16).collect();
                v.sort_by(|&a, &b| {
                    f[l * arch.n_experts + b as usize]
                        .total_cmp(&f[l * arch.n_experts + a as usize])
                        .then_with(|| a.cmp(&b))
                });
                v
            })
            .collect();
        (f, orders, src.header.affinity.clone())
    };

    let n_hot_per_layer = ((arch.n_experts as f64) * hot_frac)
        .round()
        .clamp(0.0, arch.n_experts as f64) as usize;
    let n_warm_per_layer = ((arch.n_experts as f64) * warm_frac)
        .round()
        .clamp(0.0, (arch.n_experts - n_hot_per_layer) as f64) as usize;
    let mat_elems = arch.moe_intermediate_size * arch.dim;
    let q4_mat_bytes = ((mat_elems / Q4_0_BLOCK_SIZE) * Q4_0_BLOCK_BYTES) as u32;
    let q3_mat_bytes = ((mat_elems / Q3_G64_BLOCK_SIZE) * Q3_G64_BLOCK_BYTES) as u32;
    let q2_mat_bytes = ((mat_elems / Q2_G64_BLOCK_SIZE) * Q2_G64_BLOCK_BYTES) as u32;
    let cluster_size = arch.top_k.max(4);
    let first_guard = (arch.n_layers / 8).clamp(1, 4);
    let last_guard_start = arch.n_layers.saturating_sub(2);

    let mut new_entries: Vec<ExpertIndexEntry> = Vec::with_capacity(src.header.expert_index.len());
    let mut q4_hot_experts = 0usize;
    let mut q3_warm_experts = 0usize;
    let mut q2_cold_experts = 0usize;
    let mut hot_freq_sum = 0.0f64;
    let mut q4_or_q3_freq_sum = 0.0f64;
    let mut total_freq_sum = 0.0f64;
    let mut src_expert_bytes = 0u64;
    let mut dst_expert_bytes = 0u64;

    for l in 0..arch.n_layers {
        let is_guarded_layer = guard_boundary_layers
            && (l < first_guard
                || l >= last_guard_start
                || (arch.has_linear_attn() && !arch.is_linear_attn_layer(l)));

        let mut ranked: Vec<(u16, f32)> = (0..arch.n_experts as u16)
            .map(|e| (e, freqs[l * arch.n_experts + e as usize]))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut tier_map: HashMap<u16, ExpertQuantTier> = HashMap::with_capacity(arch.n_experts);
        for (rank_i, &(eid, _)) in ranked.iter().enumerate() {
            let tier = if rank_i < n_hot_per_layer {
                ExpertQuantTier::Q4_0
            } else if rank_i < n_hot_per_layer + n_warm_per_layer || is_guarded_layer {
                ExpertQuantTier::Q3_0
            } else {
                ExpertQuantTier::Q2_0
            };
            tier_map.insert(eid, tier);
        }

        // Physical layout: contiguous Q4_0 hot -> contiguous Q3_0 warm -> contiguous Q2_0 cold
        let mut ordered: Vec<u16> = Vec::with_capacity(arch.n_experts);
        for target_tier in [
            ExpertQuantTier::Q4_0,
            ExpertQuantTier::Q3_0,
            ExpertQuantTier::Q2_0,
        ] {
            for &eid in &layer_orders[l] {
                if tier_map[&eid] == target_tier {
                    ordered.push(eid);
                }
            }
        }

        for (disk_slot, &eid) in ordered.iter().enumerate() {
            let old = src
                .expert_entry(ExpertKey::new(l, eid as usize))
                .ok_or_else(|| anyhow!("missing expert ({l}, {eid}) in source SOMM01"))?;
            let f = freqs[l * arch.n_experts + eid as usize];
            total_freq_sum += f as f64;
            src_expert_bytes += old.byte_len;
            let mut e = old.clone();
            e.activation_freq = f;
            e.disk_order = disk_slot as u32;
            e.cluster_id = (disk_slot / cluster_size) as u16;
            match tier_map[&eid] {
                ExpertQuantTier::Q4_0 => {
                    hot_freq_sum += f as f64;
                    q4_or_q3_freq_sum += f as f64;
                    q4_hot_experts += 1;
                    e.quant_tier = ExpertQuantTier::Q4_0;
                    e.gate_len = q4_mat_bytes;
                    e.up_len = q4_mat_bytes;
                    e.down_len = q4_mat_bytes;
                    e.byte_len = (q4_mat_bytes as u64) * 3;
                }
                ExpertQuantTier::Q3_0 => {
                    q4_or_q3_freq_sum += f as f64;
                    q3_warm_experts += 1;
                    e.quant_tier = ExpertQuantTier::Q3_0;
                    e.gate_len = q3_mat_bytes;
                    e.up_len = q3_mat_bytes;
                    e.down_len = q3_mat_bytes;
                    e.byte_len = (q3_mat_bytes as u64) * 3;
                }
                _ => {
                    q2_cold_experts += 1;
                    e.quant_tier = ExpertQuantTier::Q2_0;
                    e.gate_len = q2_mat_bytes;
                    e.up_len = q2_mat_bytes;
                    e.down_len = q2_mat_bytes;
                    e.byte_len = (q2_mat_bytes as u64) * 3;
                }
            }
            e.sha256_prefix = "0000000000000000".to_string();
            dst_expert_bytes += e.byte_len;
            new_entries.push(e);
        }
    }

    let mut resident_blob = vec![0u8; src.header.resident_byte_len as usize];
    read_exact_at_file(&src.file, &mut resident_blob, src.header.resident_base_offset)?;

    let mut new_header = SommelierHeader {
        info: src.header.info.clone(),
        arch: src.header.arch.clone(),
        tokenizer: src.header.tokenizer.clone(),
        resident_base_offset: 0,
        resident_byte_len: resident_blob.len() as u64,
        resident_tensors: src.header.resident_tensors.clone(),
        expert_index: new_entries,
        affinity,
        clustered_layout: true,
        grexie_signature: None,
        pbp4_gamma_q2: default_pbp4_gamma_q2(),
        pbp4_gamma_q3: default_pbp4_gamma_q3(),
        pbp4_p2_section_offset: 0,
        pbp4_p3_section_offset: 0,
        pbp4_p4_section_offset: 0,
    };

    let mut header_bytes = Vec::new();
    for _ in 0..4 {
        let est_hdr_end = 12 + header_bytes.len().max(4096) as u64;
        let res_off = align_up(est_hdr_end, SOMMELIER_PAGE_ALIGN);
        new_header.resident_base_offset = res_off;
        let mut cursor = align_up(res_off + new_header.resident_byte_len, SOMMELIER_PAGE_ALIGN);
        for ent in &mut new_header.expert_index {
            ent.file_offset = cursor;
            cursor = align_up(cursor + ent.byte_len, SOMMELIER_PAGE_ALIGN);
        }
        header_bytes = serde_json::to_vec(&new_header)?;
        if 12 + (header_bytes.len() as u64) <= res_off {
            break;
        }
    }

    let tmp_path = dst_path.with_extension("pinot.tiered_tmp");
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    set_file_nocache(&out, true);
    out.write_all(SOMMELIER_MAGIC)?;
    out.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
    out.write_all(&header_bytes)?;
    write_zero_pad(&mut out, new_header.resident_base_offset)?;
    out.write_all(&resident_blob)?;

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8);
    let batch_size = (n_threads * 4).max(16);
    let src_file = &src.file;
    let src_ref = &src;
    let dim_in = arch.dim;

    let mut idx = 0usize;
    let total_entries = new_header.expert_index.len();
    while idx < total_entries {
        let end = (idx + batch_size).min(total_entries);
        let chunk_slice = &new_header.expert_index[idx..end];
        let mut results: Vec<Result<(Vec<u8>, String)>> =
            (0..chunk_slice.len()).map(|_| Ok((Vec::new(), String::new()))).collect();

        let next_i = AtomicUsize::new(0);
        let res_slots: Vec<Mutex<Option<Result<(Vec<u8>, String)>>>> =
            (0..chunk_slice.len()).map(|_| Mutex::new(None)).collect();

        thread::scope(|s| {
            let workers = n_threads.min(chunk_slice.len());
            for _ in 0..workers {
                let next_ref = &next_i;
                let res_ref = &res_slots;
                s.spawn(move || loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= chunk_slice.len() {
                        break;
                    }
                    let ent = &chunk_slice[ci];
                    let job = (|| -> Result<(Vec<u8>, String)> {
                        let old = src_ref
                            .expert_entry(ent.key())
                            .ok_or_else(|| anyhow!("missing source expert {:?}", ent.key()))?;
                        let mut raw_src = vec![0u8; old.byte_len as usize];
                        read_exact_at_file(src_file, &mut raw_src, old.file_offset)?;
                        let col_w: Option<&[f32]> = layer_in_rms2
                            .and_then(|v| v.get(ent.layer_id as usize))
                            .filter(|w| w.len() == dim_in)
                            .map(|w| w.as_slice());
                        let out_data = match ent.quant_tier {
                            ExpertQuantTier::Q3_0 => {
                                if old.quant_tier == ExpertQuantTier::Q3_0 {
                                    raw_src
                                } else {
                                    let g_end = old.gate_len as usize;
                                    let u_end = g_end + old.up_len as usize;
                                    let d_end = u_end + old.down_len as usize;
                                    let g3 = quantize_q4_0_to_q3_g64_weighted(
                                        &raw_src[..g_end],
                                        mat_elems,
                                        dim_in,
                                        col_w,
                                    )?;
                                    let u3 = quantize_q4_0_to_q3_g64_weighted(
                                        &raw_src[g_end..u_end],
                                        mat_elems,
                                        dim_in,
                                        col_w,
                                    )?;
                                    let d3 = quantize_q4_0_to_q3_g64_weighted(
                                        &raw_src[u_end..d_end],
                                        mat_elems,
                                        0,
                                        None,
                                    )?;
                                    let mut buf = Vec::with_capacity(g3.len() + u3.len() + d3.len());
                                    buf.extend_from_slice(&g3);
                                    buf.extend_from_slice(&u3);
                                    buf.extend_from_slice(&d3);
                                    buf
                                }
                            }
                            ExpertQuantTier::Q2_0 => {
                                if old.quant_tier == ExpertQuantTier::Q2_0 {
                                    raw_src
                                } else {
                                    let g_end = old.gate_len as usize;
                                    let u_end = g_end + old.up_len as usize;
                                    let d_end = u_end + old.down_len as usize;
                                    let g2 = quantize_q4_0_to_q2_g64_weighted(
                                        &raw_src[..g_end],
                                        mat_elems,
                                        dim_in,
                                        col_w,
                                    )?;
                                    let u2 = quantize_q4_0_to_q2_g64_weighted(
                                        &raw_src[g_end..u_end],
                                        mat_elems,
                                        dim_in,
                                        col_w,
                                    )?;
                                    let d2 = quantize_q4_0_to_q2_g64_weighted(
                                        &raw_src[u_end..d_end],
                                        mat_elems,
                                        0,
                                        None,
                                    )?;
                                    let mut buf = Vec::with_capacity(g2.len() + u2.len() + d2.len());
                                    buf.extend_from_slice(&g2);
                                    buf.extend_from_slice(&u2);
                                    buf.extend_from_slice(&d2);
                                    buf
                                }
                            }
                            _ => raw_src,
                        };
                        let mut h = Sha256::new();
                        h.update(&out_data);
                        let sha = hex::encode(&h.finalize()[..8]);
                        Ok((out_data, sha))
                    })();
                    *res_ref[ci].lock().unwrap() = Some(job);
                });
            }
        });

        for (ci, slot) in res_slots.into_iter().enumerate() {
            results[ci] = slot.into_inner().unwrap().unwrap();
        }
        for (ci, item) in results.into_iter().enumerate() {
            let (slab_data, sha) = item?;
            let ent = &mut new_header.expert_index[idx + ci];
            debug_assert_eq!(slab_data.len() as u64, ent.byte_len);
            ent.sha256_prefix = sha;
            write_zero_pad(&mut out, ent.file_offset)?;
            out.write_all(&slab_data)?;
        }
        idx = end;
    }

    // Rewrite finalized header with exact SHA-256 prefixes (guaranteed exact same byte length!)
    let final_header_bytes = serde_json::to_vec(&new_header)?;
    if 12 + (final_header_bytes.len() as u64) > new_header.resident_base_offset {
        bail!("finalized tiered header grew past resident_base_offset");
    }
    out.seek(std::io::SeekFrom::Start(0))?;
    out.write_all(SOMMELIER_MAGIC)?;
    out.write_all(&(final_header_bytes.len() as u32).to_le_bytes())?;
    out.write_all(&final_header_bytes)?;
    out.flush()?;
    drop(out);
    std::fs::rename(&tmp_path, dst_path)?;

    let report = TieredRepackReport {
        src_path: src_path.display().to_string(),
        dst_path: dst_path.display().to_string(),
        hot_fraction: hot_frac,
        warm_q3_fraction: warm_frac,
        guard_boundary_layers,
        hessian_weighted: layer_in_rms2.is_some(),
        total_experts: new_header.expert_index.len(),
        q4_hot_experts,
        q3_warm_experts,
        q2_cold_experts,
        hot_mass_covered_on_train: if total_freq_sum > 0.0 {
            hot_freq_sum / total_freq_sum
        } else {
            hot_frac
        },
        q4_or_q3_mass_covered_on_train: if total_freq_sum > 0.0 {
            q4_or_q3_freq_sum / total_freq_sum
        } else {
            hot_frac + warm_frac
        },
        src_expert_bytes,
        dst_expert_bytes,
        compression_ratio: src_expert_bytes as f64 / dst_expert_bytes.max(1) as f64,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    Ok((new_header, report))
}

/// Summary report emitted by [`repack_sommelier_pbp4`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pbp4RepackReport {
    pub src_path: String,
    pub dst_path: String,
    pub total_experts: usize,
    pub hessian_weighted: bool,
    pub level_weights: [f32; 3],
    pub gamma_q2: f32,
    pub gamma_q3: f32,
    pub p2_section_offset: u64,
    pub p3_section_offset: u64,
    pub p4_section_offset: u64,
    pub p2_total_bytes: u64,
    pub p3_total_bytes: u64,
    pub p4_total_bytes: u64,
    pub src_expert_bytes: u64,
    pub dst_expert_bytes: u64,
    pub compression_ratio: f64,
    pub elapsed_secs: f64,
}

/// Streams an existing `SOMM01` `Q4_0` bottle into a **Sommelier v9 Progressive Bit-Plane (`PBP4_G64`)**
/// bottle in O(1) RAM with **ZERO offline hot/cold trace required**!
///
/// Physical layout on disk (4 KiB page-aligned, ready for progressive BitTorrent v2 streaming):
/// `[SOMM01 Header | Resident Skeleton | ALL P2 Base Planes (2.50 bpp) | ALL P3 Delta Planes (+1.00 bpp) | ALL P4 Delta Planes (+1.00 bpp)]`
///
/// Total storage is `4.50 bpp` (`0.90x` of `Q4_0`), while any expert can execute at:
/// - **Level 2 (`P2` only, `2.50 bpp`)** immediately on cold load or at 50% download
/// - **Level 3 (`P2+P3`, `3.50 bpp`)** by reading ONLY `+1.00 bpp` (`P3`)
/// - **Level 4 (`P2+P3+P4`, `4.50 bpp`)** by reading ONLY `+1.00 bpp` (`P4`)
#[allow(clippy::too_many_arguments)]
pub fn repack_sommelier_pbp4(
    src_path: &Path,
    dst_path: &Path,
    layer_in_rms2: Option<&[Vec<f32>]>,
    level_weights: [f32; 3],
    gamma_q2: f32,
    gamma_q3: f32,
) -> Result<(SommelierHeader, Pbp4RepackReport)> {
    let t0 = Instant::now();
    let src = SommelierFile::open(src_path, true)?;
    let arch = src.header.arch.clone();
    if arch.dim % PBP4_G64_BLOCK_SIZE != 0
        || arch.moe_intermediate_size % PBP4_G64_BLOCK_SIZE != 0
    {
        bail!(
            "PBP4_G64 repack requires dim ({}) and moe_intermediate_size ({}) divisible by {}",
            arch.dim,
            arch.moe_intermediate_size,
            PBP4_G64_BLOCK_SIZE
        );
    }

    let mat_elems = arch.moe_intermediate_size * arch.dim;
    let p2_mat_bytes = ((mat_elems / PBP4_G64_BLOCK_SIZE) * PBP4_G64_BASE_Q2_BYTES) as u32;
    let p3_mat_bytes = ((mat_elems / PBP4_G64_BLOCK_SIZE) * PBP4_G64_DELTA_Q3_BYTES) as u32;
    let p4_mat_bytes = ((mat_elems / PBP4_G64_BLOCK_SIZE) * PBP4_G64_DELTA_Q4_BYTES) as u32;
    let p2_slab_bytes = (p2_mat_bytes as u64) * 3;
    let p3_slab_bytes = (p3_mat_bytes as u64) * 3;
    let p4_slab_bytes = (p4_mat_bytes as u64) * 3;

    let mut new_entries: Vec<ExpertIndexEntry> = Vec::with_capacity(src.header.expert_index.len());
    let mut src_expert_bytes = 0u64;
    let mut p2_total_bytes = 0u64;
    let mut p3_total_bytes = 0u64;
    let mut p4_total_bytes = 0u64;

    // Preserve source disk order within each layer so clustered bottles keep their disk locality!
    for l in 0..arch.n_layers {
        let mut layer_ents: Vec<&ExpertIndexEntry> = src
            .header
            .expert_index
            .iter()
            .filter(|e| e.layer_id as usize == l)
            .collect();
        layer_ents.sort_by_key(|e| (e.disk_order, e.expert_id));
        for (slot, old) in layer_ents.into_iter().enumerate() {
            src_expert_bytes += old.byte_len;
            let mut e = old.clone();
            e.quant_tier = ExpertQuantTier::Pbp4;
            e.disk_order = slot as u32;
            e.gate_len = p2_mat_bytes;
            e.up_len = p2_mat_bytes;
            e.down_len = p2_mat_bytes;
            e.byte_len = p2_slab_bytes;
            e.p3_byte_len = p3_slab_bytes;
            e.p4_byte_len = p4_slab_bytes;
            e.sha256_prefix = "0000000000000000".to_string();
            p2_total_bytes += p2_slab_bytes;
            p3_total_bytes += p3_slab_bytes;
            p4_total_bytes += p4_slab_bytes;
            new_entries.push(e);
        }
    }

    let mut resident_blob = vec![0u8; src.header.resident_byte_len as usize];
    read_exact_at_file(&src.file, &mut resident_blob, src.header.resident_base_offset)?;

    let mut new_header = SommelierHeader {
        info: src.header.info.clone(),
        arch: src.header.arch.clone(),
        tokenizer: src.header.tokenizer.clone(),
        resident_base_offset: 0,
        resident_byte_len: resident_blob.len() as u64,
        resident_tensors: src.header.resident_tensors.clone(),
        expert_index: new_entries,
        affinity: src.header.affinity.clone(),
        clustered_layout: src.header.clustered_layout,
        grexie_signature: None,
        pbp4_gamma_q2: gamma_q2,
        pbp4_gamma_q3: gamma_q3,
        pbp4_p2_section_offset: 0,
        pbp4_p3_section_offset: 0,
        pbp4_p4_section_offset: 0,
    };

    // Stabilize progressive section offsets: [Header | Skeleton | ALL P2 | ALL P3 | ALL P4]
    let mut header_bytes = Vec::new();
    let mut total_file_len = 0u64;
    for _ in 0..4 {
        let est_hdr_end = 12 + header_bytes.len().max(4096) as u64;
        let res_off = align_up(est_hdr_end, SOMMELIER_PAGE_ALIGN);
        new_header.resident_base_offset = res_off;

        let mut cursor = align_up(res_off + new_header.resident_byte_len, SOMMELIER_PAGE_ALIGN);
        new_header.pbp4_p2_section_offset = cursor;
        for ent in &mut new_header.expert_index {
            ent.file_offset = cursor;
            cursor = align_up(cursor + ent.byte_len, SOMMELIER_PAGE_ALIGN);
        }

        new_header.pbp4_p3_section_offset = cursor;
        for ent in &mut new_header.expert_index {
            ent.p3_file_offset = cursor;
            cursor = align_up(cursor + ent.p3_byte_len, SOMMELIER_PAGE_ALIGN);
        }

        new_header.pbp4_p4_section_offset = cursor;
        for ent in &mut new_header.expert_index {
            ent.p4_file_offset = cursor;
            cursor = align_up(cursor + ent.p4_byte_len, SOMMELIER_PAGE_ALIGN);
        }
        total_file_len = cursor;

        header_bytes = serde_json::to_vec(&new_header)?;
        if 12 + (header_bytes.len() as u64) <= res_off {
            break;
        }
    }

    let tmp_path = dst_path.with_extension("pinot.pbp4_tmp");
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    set_file_nocache(&out, true);
    out.set_len(total_file_len)?;
    write_exact_at_file(&out, SOMMELIER_MAGIC, 0)?;
    write_exact_at_file(&out, &(header_bytes.len() as u32).to_le_bytes(), 8)?;
    write_exact_at_file(&out, &header_bytes, 12)?;
    write_exact_at_file(&out, &resident_blob, new_header.resident_base_offset)?;

    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8);
    let batch_size = (n_threads * 4).max(16);
    let src_file = &src.file;
    let src_ref = &src;
    let out_ref = &out;
    let dim_in = arch.dim;
    let total_entries = new_header.expert_index.len();
    let mut idx = 0usize;
    let mut last_logged_pct = 0usize;

    while idx < total_entries {
        let end = (idx + batch_size).min(total_entries);
        let chunk_slice = &new_header.expert_index[idx..end];
        let next_i = AtomicUsize::new(0);
        let shas: Vec<Mutex<Option<Result<String>>>> =
            (0..chunk_slice.len()).map(|_| Mutex::new(None)).collect();

        thread::scope(|s| {
            let workers = n_threads.min(chunk_slice.len());
            for _ in 0..workers {
                let next_ref = &next_i;
                let shas_ref = &shas;
                s.spawn(move || loop {
                    let ci = next_ref.fetch_add(1, Ordering::Relaxed);
                    if ci >= chunk_slice.len() {
                        break;
                    }
                    let ent = &chunk_slice[ci];
                    let job = (|| -> Result<String> {
                        let old = src_ref
                            .expert_entry(ent.key())
                            .ok_or_else(|| anyhow!("missing source expert {:?}", ent.key()))?;
                        let mut raw_src = vec![0u8; old.byte_len as usize];
                        read_exact_at_file(src_file, &mut raw_src, old.file_offset)?;
                        let col_w: Option<&[f32]> = layer_in_rms2
                            .and_then(|v| v.get(ent.layer_id as usize))
                            .filter(|w| w.len() == dim_in)
                            .map(|w| w.as_slice());

                        let g_end = old.gate_len as usize;
                        let u_end = g_end + old.up_len as usize;
                        let d_end = u_end + old.down_len as usize;

                        let gp = quantize_q4_0_to_pbp4_g64_weighted(
                            &raw_src[..g_end],
                            mat_elems,
                            dim_in,
                            col_w,
                            level_weights,
                            gamma_q2,
                            gamma_q3,
                        )?;
                        let up = quantize_q4_0_to_pbp4_g64_weighted(
                            &raw_src[g_end..u_end],
                            mat_elems,
                            dim_in,
                            col_w,
                            level_weights,
                            gamma_q2,
                            gamma_q3,
                        )?;
                        let dp = quantize_q4_0_to_pbp4_g64_weighted(
                            &raw_src[u_end..d_end],
                            mat_elems,
                            0,
                            None,
                            level_weights,
                            gamma_q2,
                            gamma_q3,
                        )?;

                        let mut p2_buf = Vec::with_capacity(p2_slab_bytes as usize);
                        p2_buf.extend_from_slice(&gp.base_q2);
                        p2_buf.extend_from_slice(&up.base_q2);
                        p2_buf.extend_from_slice(&dp.base_q2);

                        let mut p3_buf = Vec::with_capacity(p3_slab_bytes as usize);
                        p3_buf.extend_from_slice(&gp.delta_q3);
                        p3_buf.extend_from_slice(&up.delta_q3);
                        p3_buf.extend_from_slice(&dp.delta_q3);

                        let mut p4_buf = Vec::with_capacity(p4_slab_bytes as usize);
                        p4_buf.extend_from_slice(&gp.delta_q4);
                        p4_buf.extend_from_slice(&up.delta_q4);
                        p4_buf.extend_from_slice(&dp.delta_q4);

                        debug_assert_eq!(p2_buf.len() as u64, ent.byte_len);
                        debug_assert_eq!(p3_buf.len() as u64, ent.p3_byte_len);
                        debug_assert_eq!(p4_buf.len() as u64, ent.p4_byte_len);

                        let mut h = Sha256::new();
                        h.update(&p2_buf);
                        let sha = hex::encode(&h.finalize()[..8]);

                        // Single-pass positional pwrite straight into progressive P2 / P3 / P4 sections!
                        write_exact_at_file(out_ref, &p2_buf, ent.file_offset)?;
                        write_exact_at_file(out_ref, &p3_buf, ent.p3_file_offset)?;
                        write_exact_at_file(out_ref, &p4_buf, ent.p4_file_offset)?;
                        Ok(sha)
                    })();
                    *shas_ref[ci].lock().unwrap() = Some(job);
                });
            }
        });

        for (ci, slot) in shas.into_iter().enumerate() {
            let sha = slot.into_inner().unwrap().unwrap()?;
            new_header.expert_index[idx + ci].sha256_prefix = sha;
        }
        idx = end;
        let pct = (idx * 100) / total_entries.max(1);
        if total_entries >= 512 && pct >= last_logged_pct + 10 {
            last_logged_pct = pct;
            eprintln!(
                "[repack-pbp4] {idx}/{total_entries} experts ({pct}%) elapsed={:.1}s",
                t0.elapsed().as_secs_f64()
            );
        }
    }

    let final_header_bytes = serde_json::to_vec(&new_header)?;
    if 12 + (final_header_bytes.len() as u64) > new_header.resident_base_offset {
        bail!("finalized PBP4 header grew past resident_base_offset");
    }
    write_exact_at_file(&out, SOMMELIER_MAGIC, 0)?;
    write_exact_at_file(&out, &(final_header_bytes.len() as u32).to_le_bytes(), 8)?;
    write_exact_at_file(&out, &final_header_bytes, 12)?;
    out.flush()?;
    drop(out);
    std::fs::rename(&tmp_path, dst_path)?;

    let dst_expert_bytes = p2_total_bytes + p3_total_bytes + p4_total_bytes;
    let report = Pbp4RepackReport {
        src_path: src_path.display().to_string(),
        dst_path: dst_path.display().to_string(),
        total_experts: new_header.expert_index.len(),
        hessian_weighted: layer_in_rms2.is_some(),
        level_weights,
        gamma_q2,
        gamma_q3,
        p2_section_offset: new_header.pbp4_p2_section_offset,
        p3_section_offset: new_header.pbp4_p3_section_offset,
        p4_section_offset: new_header.pbp4_p4_section_offset,
        p2_total_bytes,
        p3_total_bytes,
        p4_total_bytes,
        src_expert_bytes,
        dst_expert_bytes,
        compression_ratio: src_expert_bytes as f64 / dst_expert_bytes.max(1) as f64,
        elapsed_secs: t0.elapsed().as_secs_f64(),
    };
    Ok((new_header, report))
}

/// Physically re-packs any `SOMM01` `.pinot` bottle using a trained `SMNATV01`
/// **Sommelier-Native Locality-Trained Hierarchical Router Overlay**:
/// 1. Re-orders each layer's `E` experts contiguously on disk by trained Cellar Shelf
///    (`(expert_groups[l][e], expert_id)`) so loading a Shelf coalesces into ONE sequential NVMe read.
/// 2. Embeds the trained `layers.{l}.router` and `layers.{l}.native_group_router` directly into
///    the bottle's always-resident skeleton for zero-config Sommelier-Native execution!
pub fn repack_sommelier_by_shelves(
    src_path: &Path,
    dst_path: &Path,
    overlay: &SommelierNativeRouterOverlay,
) -> Result<SommelierHeader> {
    let src = SommelierFile::open(src_path, false)?;
    let arch = src.header.arch.clone();
    if overlay.n_layers != arch.n_layers || overlay.n_experts != arch.n_experts || overlay.dim != arch.dim {
        bail!(
            "SMNATV01 shape ({}x{}x{}) does not match bottle ({}x{}x{})",
            overlay.n_layers, overlay.n_experts, overlay.dim, arch.n_layers, arch.n_experts, arch.dim
        );
    }

    // 1. Rebuild resident skeleton blob replacing `layers.{l}.router` & adding `layers.{l}.native_group_router`
    let old_blob = src.load_resident_blob()?;
    let mut new_blob = Vec::with_capacity(old_blob.len() + overlay.n_layers * overlay.n_groups * arch.dim * 4 + 4096);
    let mut new_res_tensors = Vec::with_capacity(src.header.resident_tensors.len() + overlay.n_layers);

    let mut push_res = |name: String, shape: Vec<usize>, dtype: TensorStorageDtype, bytes: &[u8]| {
        while new_blob.len() % 16 != 0 {
            new_blob.push(0);
        }
        let off = new_blob.len();
        new_blob.extend_from_slice(bytes);
        new_res_tensors.push(TensorEntry {
            name,
            shape,
            dtype,
            offset: off,
            byte_len: bytes.len(),
        });
    };

    let f32_to_le = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };

    for ent in &src.header.resident_tensors {
        if ent.name.ends_with(".native_group_router") {
            continue;
        }
        // Check if this is `layers.{l}.router` and overlay has trained fine router
        let mut replaced = false;
        if let Some(rest) = ent.name.strip_prefix("layers.") {
            if let Some(l_str) = rest.strip_suffix(".router") {
                if let Ok(l) = l_str.parse::<usize>() {
                    if let Some(fine) = overlay.fine_routers_f32.get(l) {
                        let raw = f32_to_le(fine);
                        push_res(ent.name.clone(), vec![arch.n_experts, arch.dim], TensorStorageDtype::F32, &raw);
                        replaced = true;
                    }
                }
            }
        }
        if !replaced {
            let slice = &old_blob[ent.offset..ent.offset + ent.byte_len];
            push_res(ent.name.clone(), ent.shape.clone(), ent.dtype, slice);
        }
    }
    for (l, gr) in overlay.group_routers_f32.iter().enumerate() {
        let raw = f32_to_le(gr);
        push_res(
            format!("layers.{l}.native_group_router"),
            vec![overlay.n_groups, arch.dim],
            TensorStorageDtype::F32,
            &raw,
        );
    }

    // 2. Order experts physically on disk by Cellar Shelf `(group_id, expert_id)` per layer!
    let mut new_entries: Vec<ExpertIndexEntry> = Vec::with_capacity(src.header.expert_index.len());
    for l in 0..arch.n_layers {
        let mut order: Vec<(u16, u16)> = (0..arch.n_experts)
            .map(|e| (overlay.expert_groups[l][e], e as u16))
            .collect();
        order.sort_unstable();
        for (disk_slot, (shelf_id, eid)) in order.into_iter().enumerate() {
            let old = src
                .expert_entry(ExpertKey::new(l, eid as usize))
                .ok_or_else(|| anyhow!("missing expert ({l}, {eid})"))?;
            let mut e = old.clone();
            e.disk_order = disk_slot as u32;
            e.cluster_id = shelf_id;
            new_entries.push(e);
        }
    }

    let mut new_header = SommelierHeader {
        info: src.header.info.clone(),
        arch,
        tokenizer: src.header.tokenizer.clone(),
        resident_base_offset: 0,
        resident_byte_len: new_blob.len() as u64,
        resident_tensors: new_res_tensors,
        expert_index: new_entries,
        affinity: src.header.affinity.clone(),
        clustered_layout: true,
        grexie_signature: None,
        pbp4_gamma_q2: default_pbp4_gamma_q2(),
        pbp4_gamma_q3: default_pbp4_gamma_q3(),
        pbp4_p2_section_offset: 0,
        pbp4_p3_section_offset: 0,
        pbp4_p4_section_offset: 0,
    };

    let mut header_bytes = Vec::new();
    for _ in 0..3 {
        let est_hdr_end = 12 + header_bytes.len().max(4096) as u64;
        let res_off = align_up(est_hdr_end, SOMMELIER_PAGE_ALIGN);
        new_header.resident_base_offset = res_off;
        let mut cursor = align_up(res_off + new_header.resident_byte_len, SOMMELIER_PAGE_ALIGN);
        for ent in &mut new_header.expert_index {
            ent.file_offset = cursor;
            cursor = align_up(cursor + ent.byte_len, SOMMELIER_PAGE_ALIGN);
        }
        header_bytes = serde_json::to_vec(&new_header)?;
        if 12 + (header_bytes.len() as u64) <= res_off {
            break;
        }
    }

    let tmp_path = dst_path.with_extension("pinot.repack_native_tmp");
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&tmp_path)?;
    set_file_nocache(&out, true);
    out.write_all(SOMMELIER_MAGIC)?;
    out.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
    out.write_all(&header_bytes)?;
    write_zero_pad(&mut out, new_header.resident_base_offset)?;
    out.write_all(&new_blob)?;

    let mut slab_buf = Vec::new();
    for ent in &new_header.expert_index {
        let old = src
            .expert_entry(ent.key())
            .ok_or_else(|| anyhow!("missing source expert {:?}", ent.key()))?;
        slab_buf.resize(old.byte_len as usize, 0);
        read_exact_at_file(&src.file, &mut slab_buf, old.file_offset)?;
        write_zero_pad(&mut out, ent.file_offset)?;
        out.write_all(&slab_buf)?;
    }
    out.flush()?;
    drop(out);
    std::fs::rename(&tmp_path, dst_path)?;
    Ok(new_header)
}

#[inline]
fn align_up(val: u64, align: u64) -> u64 {
    if align == 0 {
        return val;
    }
    (val + align - 1) & !(align - 1)
}

fn write_zero_pad(f: &mut File, target_offset: u64) -> Result<()> {
    let cur = f.stream_position()?;
    if target_offset < cur {
        bail!("Sommelier layout overlap: target {target_offset} < current {cur}");
    }
    let mut rem = (target_offset - cur) as usize;
    let zeros = [0u8; 4096];
    while rem > 0 {
        let chunk = rem.min(zeros.len());
        f.write_all(&zeros[..chunk])?;
        rem -= chunk;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Indexed `SOMM01` File Handle (Zero-Full-RAM Load)
// ---------------------------------------------------------------------------

/// Blocking callback ensuring a byte range `[offset .. offset + len)` is cryptographically
/// verified on disk before progressive Sommelier execution reads it (never substitutes weights!).
pub type ProgressiveRangeGuard = Arc<dyn Fn(u64, u64) -> Result<()> + Send + Sync>;

/// Open handle to a `SOMM01` indexed MoE bottle on disk.
/// Never loads cold experts into RAM; only parses header + directory + resident skeleton on demand.
pub struct SommelierFile {
    pub path: PathBuf,
    pub header: SommelierHeader,
    pub file: Arc<File>,
    pub direct_io_active: bool,
    expert_map: HashMap<ExpertKey, usize>,
    resident_map: HashMap<String, usize>,
    /// Optional progressive availability guard (e.g. `solid-bt2` BEP 52 urgent piece fetch).
    progressive_guard: Option<ProgressiveRangeGuard>,
}

impl SommelierFile {
    /// Attaches a progressive availability guard (e.g. from `solid-bt2`) ensuring every skeleton
    /// and expert slab read blocks until its BEP 52 Merkle pieces are cryptographically verified.
    pub fn with_progressive_guard(mut self, guard: ProgressiveRangeGuard) -> Self {
        self.progressive_guard = Some(guard);
        self
    }

    pub fn open(path: impl AsRef<Path>, use_nocache: bool) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path)
            .with_context(|| format!("failed to open Sommelier bottle {}", path.display()))?;
        let mut prefix = [0u8; 12];
        f.read_exact(&mut prefix)?;
        if &prefix[..8] != SOMMELIER_MAGIC {
            bail!(
                "invalid Sommelier magic in {} (expected SOMM01)",
                path.display()
            );
        }
        let hdr_len = u32::from_le_bytes(prefix[8..12].try_into().unwrap()) as usize;
        if hdr_len == 0 || hdr_len > 256 * 1024 * 1024 {
            bail!("invalid Sommelier header length {hdr_len}");
        }
        let mut hdr_buf = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_buf)?;
        let header: SommelierHeader = serde_json::from_slice(&hdr_buf)
            .context("failed to parse SOMM01 JSON header")?;

        let direct_io_active = if use_nocache {
            set_file_nocache(&f, true)
        } else {
            false
        };

        let mut expert_map = HashMap::with_capacity(header.expert_index.len());
        for (i, e) in header.expert_index.iter().enumerate() {
            expert_map.insert(e.key(), i);
        }
        let mut resident_map = HashMap::with_capacity(header.resident_tensors.len());
        for (i, t) in header.resident_tensors.iter().enumerate() {
            resident_map.insert(t.name.clone(), i);
        }
        Ok(Self {
            path,
            header,
            file: Arc::new(f),
            direct_io_active,
            expert_map,
            resident_map,
            progressive_guard: None,
        })
    }

    pub fn expert_entry(&self, key: ExpertKey) -> Option<&ExpertIndexEntry> {
        self.expert_map
            .get(&key)
            .map(|&idx| &self.header.expert_index[idx])
    }

    #[inline]
    pub fn is_pbp4(&self) -> bool {
        self.header.is_pbp4()
    }

    /// Reads one additive `PBP4_G64` plane (`P2`, `P3`, or `P4`) for `key` directly via `pread`.
    pub fn read_pbp4_plane(&self, key: ExpertKey, plane: Pbp4Plane) -> Result<Vec<u8>> {
        let ent = self
            .expert_entry(key)
            .ok_or_else(|| anyhow!("unknown expert key {key:?}"))?;
        let (off, len) = ent.plane_span(plane);
        if len == 0 {
            bail!("expert {key:?} has no {plane:?} plane (quant_tier={:?})", ent.quant_tier);
        }
        if let Some(ref guard) = self.progressive_guard {
            guard(off, len)?;
        }
        let mut buf = vec![0u8; len as usize];
        read_exact_at_file(&self.file, &mut buf, off)?;
        Ok(buf)
    }

    /// Reads the entire always-resident skeleton payload into memory.
    pub fn load_resident_blob(&self) -> Result<Vec<u8>> {
        if let Some(ref guard) = self.progressive_guard {
            guard(self.header.resident_base_offset, self.header.resident_byte_len)?;
        }
        let mut buf = vec![0u8; self.header.resident_byte_len as usize];
        read_exact_at_file(&self.file, &mut buf, self.header.resident_base_offset)?;
        Ok(buf)
    }

    pub fn resident_tensor<'a>(&self, blob: &'a [u8], name: &str) -> Result<(&TensorEntry, &'a [u8])> {
        let idx = *self
            .resident_map
            .get(name)
            .ok_or_else(|| anyhow!("missing resident tensor '{name}' in SOMM01"))?;
        let ent = &self.header.resident_tensors[idx];
        let slice = blob
            .get(ent.offset..ent.offset + ent.byte_len)
            .ok_or_else(|| anyhow!("resident tensor '{name}' out of bounds"))?;
        Ok((ent, slice))
    }

    /// Streams a single resident tensor directly from disk via `pread` so GPU upload never holds
    /// a duplicate multi-GiB CPU resident blob in unified RAM alongside Metal buffers.
    pub fn read_resident_tensor(&self, name: &str) -> Result<(&TensorEntry, Vec<u8>)> {
        let idx = *self
            .resident_map
            .get(name)
            .ok_or_else(|| anyhow!("missing resident tensor '{name}' in SOMM01"))?;
        let ent = &self.header.resident_tensors[idx];
        let abs_off = self.header.resident_base_offset + ent.offset as u64;
        if let Some(ref guard) = self.progressive_guard {
            guard(abs_off, ent.byte_len as u64)?;
        }
        let mut buf = vec![0u8; ent.byte_len];
        read_exact_at_file(&self.file, &mut buf, abs_off)?;
        Ok((ent, buf))
    }

    /// Reads a single expert slab directly from disk via `pread` and optionally verifies its checksum.
    pub fn read_expert_slab(&self, key: ExpertKey, verify_checksum: bool) -> Result<ExpertSlab> {
        let ent = self
            .expert_entry(key)
            .ok_or_else(|| anyhow!("unknown expert key {key:?}"))?;
        if let Some(ref guard) = self.progressive_guard {
            guard(ent.file_offset, ent.byte_len)?;
        }
        let mut data = vec![0u8; ent.byte_len as usize];
        read_exact_at_file(&self.file, &mut data, ent.file_offset)?;
        if verify_checksum && !ent.sha256_prefix.is_empty() {
            let mut h = Sha256::new();
            h.update(&data);
            let got = hex::encode(&h.finalize()[..8]);
            if got != ent.sha256_prefix {
                bail!(
                    "Sommelier integrity mismatch for expert ({}, {}): expected {} got {}",
                    key.layer_id,
                    key.expert_id,
                    ent.sha256_prefix,
                    got
                );
            }
        }
        Ok(ExpertSlab {
            key,
            quant_tier: ent.quant_tier,
            gate_len: ent.gate_len as usize,
            up_len: ent.up_len as usize,
            down_len: ent.down_len as usize,
            data,
        })
    }
}

/// Loaded expert weight slab `[w_gate | w_up | w_down]` stored contiguously in RAM / GPU.
#[derive(Debug, Clone)]
pub struct ExpertSlab {
    pub key: ExpertKey,
    pub quant_tier: ExpertQuantTier,
    pub gate_len: usize,
    pub up_len: usize,
    pub down_len: usize,
    pub data: Vec<u8>,
}

impl ExpertSlab {
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    pub fn gate_bytes(&self) -> &[u8] {
        &self.data[..self.gate_len]
    }

    pub fn up_bytes(&self) -> &[u8] {
        &self.data[self.gate_len..self.gate_len + self.up_len]
    }

    pub fn down_bytes(&self) -> &[u8] {
        &self.data[self.gate_len + self.up_len..self.gate_len + self.up_len + self.down_len]
    }
}

// ---------------------------------------------------------------------------
// Lightweight Firewater-Derived Resident Expert Predictor (`SMPRED01`)
// ---------------------------------------------------------------------------

/// Compact resident neural predictor (1M–5M params, ~2–10 MB FP16/F32) that predicts
/// expert activations `lookahead` layers ahead using:
/// - Compact hidden-state projection `h_proj` (`hidden_proj_dim`, e.g. 64)
/// - Current layer's authoritative router probabilities / logits (`n_experts`)
/// - Exponentially decayed recent expert history at target layer `l + h` (`n_experts`)
/// - Learned target-layer embedding (`layer_emb_dim`, e.g. 32)
///
/// Architecture: 2-layer SiLU MLP (`in_dim -> mlp_hidden -> n_experts`), runs in `<0.1 ms` per layer.
/// **Strictly predictive only**: NEVER overrides the authoritative MoE router!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FirewaterExpertPredictor {
    pub version: String,
    pub n_layers: usize,
    pub n_experts: usize,
    pub lookahead: usize,
    pub hidden_proj_dim: usize,
    pub layer_emb_dim: usize,
    pub mlp_hidden: usize,
    /// Optional fixed/learned projection `[hidden_proj_dim, model_dim]` if hidden summary is computed online.
    #[serde(default)]
    pub h_proj_weight: Vec<f32>,
    /// Target layer embeddings `[n_layers, layer_emb_dim]`.
    pub layer_emb: Vec<f32>,
    /// First linear layer `[mlp_hidden, in_dim]`, where `in_dim = hidden_proj_dim + 2 * n_experts + layer_emb_dim`.
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// Output projection `[n_experts, mlp_hidden]`.
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl FirewaterExpertPredictor {
    pub fn in_dim(&self) -> usize {
        self.hidden_proj_dim + 2 * self.n_experts + self.layer_emb_dim
    }

    pub fn param_count(&self) -> usize {
        self.h_proj_weight.len()
            + self.layer_emb.len()
            + self.w1.len()
            + self.b1.len()
            + self.w2.len()
            + self.b2.len()
    }

    pub fn memory_bytes_f32(&self) -> usize {
        self.param_count() * 4
    }

    /// Loads predictor weights from a binary `SMPRED01` file (`magic[8] + hdr_len[4] + json_meta + f32_tensors`).
    pub fn load_binary(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read(path.as_ref())
            .with_context(|| format!("failed to read predictor {}", path.as_ref().display()))?;
        if raw.len() < 12 || &raw[..8] != SOMMELIER_PREDICTOR_MAGIC {
            // Fallback: allow JSON format for compact test predictors
            if let Ok(parsed) = serde_json::from_slice::<Self>(&raw) {
                return Ok(parsed);
            }
            bail!("invalid Sommelier predictor file (expected SMPRED01 magic)");
        }
        let meta_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
        #[derive(Deserialize)]
        struct PredMeta {
            version: String,
            n_layers: usize,
            n_experts: usize,
            lookahead: usize,
            hidden_proj_dim: usize,
            layer_emb_dim: usize,
            mlp_hidden: usize,
            h_proj_len: usize,
            layer_emb_len: usize,
            w1_len: usize,
            b1_len: usize,
            w2_len: usize,
            b2_len: usize,
        }
        let meta: PredMeta = serde_json::from_slice(&raw[12..12 + meta_len])?;
        let mut cursor = align_up((12 + meta_len) as u64, 16) as usize;
        let mut take_f32 = |n: usize| -> Result<Vec<f32>> {
            let end = cursor + n * 4;
            if end > raw.len() {
                bail!("truncated SMPRED01 weights (need {end}, have {})", raw.len());
            }
            let out: Vec<f32> = raw[cursor..end]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            cursor = end;
            Ok(out)
        };
        Ok(Self {
            version: meta.version,
            n_layers: meta.n_layers,
            n_experts: meta.n_experts,
            lookahead: meta.lookahead,
            hidden_proj_dim: meta.hidden_proj_dim,
            layer_emb_dim: meta.layer_emb_dim,
            mlp_hidden: meta.mlp_hidden,
            h_proj_weight: take_f32(meta.h_proj_len)?,
            layer_emb: take_f32(meta.layer_emb_len)?,
            w1: take_f32(meta.w1_len)?,
            b1: take_f32(meta.b1_len)?,
            w2: take_f32(meta.w2_len)?,
            b2: take_f32(meta.b2_len)?,
        })
    }

    /// Saves predictor weights in compact `SMPRED01` binary format.
    pub fn save_binary(&self, path: impl AsRef<Path>) -> Result<()> {
        let meta = serde_json::json!({
            "version": self.version,
            "n_layers": self.n_layers,
            "n_experts": self.n_experts,
            "lookahead": self.lookahead,
            "hidden_proj_dim": self.hidden_proj_dim,
            "layer_emb_dim": self.layer_emb_dim,
            "mlp_hidden": self.mlp_hidden,
            "h_proj_len": self.h_proj_weight.len(),
            "layer_emb_len": self.layer_emb.len(),
            "w1_len": self.w1.len(),
            "b1_len": self.b1.len(),
            "w2_len": self.w2.len(),
            "b2_len": self.b2.len(),
        });
        let meta_bytes = serde_json::to_vec(&meta)?;
        let mut out = Vec::new();
        out.extend_from_slice(SOMMELIER_PREDICTOR_MAGIC);
        out.extend_from_slice(&(meta_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&meta_bytes);
        while out.len() % 16 != 0 {
            out.push(0);
        }
        for slice in [
            &self.h_proj_weight,
            &self.layer_emb,
            &self.w1,
            &self.b1,
            &self.w2,
            &self.b2,
        ] {
            for &v in slice {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::write(path, out)?;
        Ok(())
    }

    /// Fast 4-row unrolled F32 matvec (LLVM auto-vectorizes to ARM64 NEON `fmla.4s` / AVX2 FMA)
    /// with zero heap allocations, cutting micro-predictor overhead from ~7.1 ms/tok to <0.4 ms/tok.
    #[inline]
    fn matvec_f32_simd(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        let mut r = 0usize;
        while r + 4 <= rows {
            let r0 = &w[r * cols..(r + 1) * cols];
            let r1 = &w[(r + 1) * cols..(r + 2) * cols];
            let r2 = &w[(r + 2) * cols..(r + 3) * cols];
            let r3 = &w[(r + 3) * cols..(r + 4) * cols];
            let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let mut c = 0usize;
            while c + 4 <= cols {
                let x0 = x[c];
                let x1 = x[c + 1];
                let x2 = x[c + 2];
                let x3 = x[c + 3];
                a0 += r0[c] * x0 + r0[c + 1] * x1 + r0[c + 2] * x2 + r0[c + 3] * x3;
                a1 += r1[c] * x0 + r1[c + 1] * x1 + r1[c + 2] * x2 + r1[c + 3] * x3;
                a2 += r2[c] * x0 + r2[c + 1] * x1 + r2[c + 2] * x2 + r2[c + 3] * x3;
                a3 += r3[c] * x0 + r3[c + 1] * x1 + r3[c + 2] * x2 + r3[c + 3] * x3;
                c += 4;
            }
            while c < cols {
                let xv = x[c];
                a0 += r0[c] * xv;
                a1 += r1[c] * xv;
                a2 += r2[c] * xv;
                a3 += r3[c] * xv;
                c += 1;
            }
            out[r] = a0;
            out[r + 1] = a1;
            out[r + 2] = a2;
            out[r + 3] = a3;
            r += 4;
        }
        while r < rows {
            let rr = &w[r * cols..(r + 1) * cols];
            let mut a = 0.0f32;
            for c in 0..cols {
                a += rr[c] * x[c];
            }
            out[r] = a;
            r += 1;
        }
    }

    /// Predicts top-`top_p` experts for `target_layer` given current hidden summary,
    /// current router distribution `router_probs`, and recent history at `target_layer`.
    /// Uses stack-allocated buffers + 4-row unrolled NEON SIMD matvec (<0.4 ms/tok across 48 layers!).
    /// Returns `(predicted_experts, elapsed_ns)` so overhead is accounted honestly!
    pub fn predict_top_experts(
        &self,
        target_layer: usize,
        hidden_summary: &[f32],
        router_probs: &[f32],
        target_recent_hist: &[f32],
        top_p: usize,
    ) -> (Vec<u16>, u64) {
        let t0 = Instant::now();
        let in_d = self.in_dim();
        let mut x_stack = [0.0_f32; 1280];
        let mut x_heap = Vec::new();
        let x: &mut [f32] = if in_d <= x_stack.len() {
            &mut x_stack[..in_d]
        } else {
            x_heap.resize(in_d, 0.0);
            &mut x_heap[..in_d]
        };

        let hp = self.hidden_proj_dim;
        for i in 0..hp.min(hidden_summary.len()) {
            x[i] = hidden_summary[i];
        }
        let off_r = hp;
        for i in 0..self.n_experts.min(router_probs.len()) {
            x[off_r + i] = router_probs[i];
        }
        let off_h = off_r + self.n_experts;
        for i in 0..self.n_experts.min(target_recent_hist.len()) {
            x[off_h + i] = target_recent_hist[i];
        }
        let off_l = off_h + self.n_experts;
        let l_idx = target_layer.min(self.n_layers.saturating_sub(1));
        let le_base = l_idx * self.layer_emb_dim;
        if le_base + self.layer_emb_dim <= self.layer_emb.len() {
            x[off_l..off_l + self.layer_emb_dim]
                .copy_from_slice(&self.layer_emb[le_base..le_base + self.layer_emb_dim]);
        }

        // Layer 1: h = SiLU(W1 @ x + b1)
        let mut h_stack = [0.0_f32; 512];
        let mut h_heap = Vec::new();
        let h: &mut [f32] = if self.mlp_hidden <= h_stack.len() {
            &mut h_stack[..self.mlp_hidden]
        } else {
            h_heap.resize(self.mlp_hidden, 0.0);
            &mut h_heap[..self.mlp_hidden]
        };
        Self::matvec_f32_simd(&self.w1, self.mlp_hidden, in_d, x, h);
        for i in 0..self.mlp_hidden {
            let v = h[i] + self.b1[i];
            h[i] = v / (1.0 + (-v).exp());
        }

        // Layer 2: logits = W2 @ h + b2
        let mut lg_stack = [0.0_f32; 1024];
        let mut lg_heap = Vec::new();
        let logits: &mut [f32] = if self.n_experts <= lg_stack.len() {
            &mut lg_stack[..self.n_experts]
        } else {
            lg_heap.resize(self.n_experts, 0.0);
            &mut lg_heap[..self.n_experts]
        };
        Self::matvec_f32_simd(&self.w2, self.n_experts, self.mlp_hidden, h, logits);
        for i in 0..self.n_experts {
            logits[i] += self.b2[i];
        }

        let k = top_p.min(self.n_experts);
        let mut chosen_pairs: Vec<(u16, f32)> = Vec::with_capacity(k);
        for (e, &v) in logits.iter().enumerate() {
            if chosen_pairs.len() < k {
                chosen_pairs.push((e as u16, v));
            } else if let Some((min_i, &(_, min_v))) = chosen_pairs
                .iter()
                .enumerate()
                .min_by(|a, b| a.1 .1.total_cmp(&b.1 .1))
            {
                if v > min_v {
                    chosen_pairs[min_i] = (e as u16, v);
                }
            }
        }
        chosen_pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let chosen: Vec<u16> = chosen_pairs.into_iter().map(|(e, _)| e).collect();
        (chosen, t0.elapsed().as_nanos() as u64)
    }

    /// Fits a fast online ridge-calibrated / mini-batch SGD Firewater-derived predictor directly in
    /// Rust when bootstrapping on synthetic/local traces (for large Qwen3/OLMoE traces, use
    /// `training/train_sommelier_predictor.py` on GPU/CPU and load via `load_binary`).
    pub fn train_from_traces(
        traces: &[&WorkloadActivationTrace],
        n_layers: usize,
        n_experts: usize,
        lookahead: usize,
        mlp_hidden: usize,
        epochs: usize,
    ) -> Self {
        let hidden_proj_dim = 16;
        let layer_emb_dim = 16;
        let in_dim = hidden_proj_dim + 2 * n_experts + layer_emb_dim;
        let mut rng = 0x504D_454C_1234_5678u64;
        let mut next_f32 = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };
        let s1 = (2.0 / (in_dim as f32)).sqrt() * 0.5;
        let s2 = (2.0 / (mlp_hidden as f32)).sqrt() * 0.5;
        let mut pred = Self {
            version: "0.1.0".to_string(),
            n_layers,
            n_experts,
            lookahead,
            hidden_proj_dim,
            layer_emb_dim,
            mlp_hidden,
            h_proj_weight: Vec::new(),
            layer_emb: (0..n_layers * layer_emb_dim).map(|_| next_f32(0.1)).collect(),
            w1: (0..mlp_hidden * in_dim).map(|_| next_f32(s1)).collect(),
            b1: vec![0.0; mlp_hidden],
            w2: (0..n_experts * mlp_hidden).map(|_| next_f32(s2)).collect(),
            b2: vec![-1.5; n_experts],
        };

        let lr = 0.04_f32;
        let decay = 0.75_f32;
        for _ep in 0..epochs {
            for tr in traces {
                let mut hist = vec![vec![0.0_f32; n_experts]; n_layers];
                for tok in &tr.tokens {
                    for l in 0..n_layers.saturating_sub(lookahead) {
                        if l + lookahead >= tok.layer_experts.len() {
                            break;
                        }
                        let target_l = l + lookahead;
                        let mut x = vec![0.0_f32; in_dim];
                        if l < tok.layer_hidden_proj.len() {
                            for (i, &v) in tok.layer_hidden_proj[l].iter().take(hidden_proj_dim).enumerate() {
                                x[i] = v;
                            }
                        }
                        for (idx_k, &e) in tok.layer_experts[l].iter().enumerate() {
                            if (e as usize) < n_experts {
                                let w = tok.layer_weights.get(l).and_then(|v| v.get(idx_k)).copied().unwrap_or(1.0);
                                x[hidden_proj_dim + e as usize] = w;
                            }
                        }
                        for e in 0..n_experts {
                            x[hidden_proj_dim + n_experts + e] = hist[target_l][e];
                        }
                        let lb = target_l * layer_emb_dim;
                        x[hidden_proj_dim + 2 * n_experts..in_dim]
                            .copy_from_slice(&pred.layer_emb[lb..lb + layer_emb_dim]);

                        // Forward
                        let mut pre_h = vec![0.0_f32; mlp_hidden];
                        let mut h = vec![0.0_f32; mlp_hidden];
                        matvec_f32_cpu(&pred.w1, mlp_hidden, in_dim, &x, &mut pre_h);
                        for i in 0..mlp_hidden {
                            let z = pre_h[i] + pred.b1[i];
                            pre_h[i] = z;
                            let sig = 1.0 / (1.0 + (-z).exp());
                            h[i] = z * sig;
                        }
                        let mut logits = vec![0.0_f32; n_experts];
                        matvec_f32_cpu(&pred.w2, n_experts, mlp_hidden, &h, &mut logits);
                        let mut target = vec![0.0_f32; n_experts];
                        for &te in &tok.layer_experts[target_l] {
                            if (te as usize) < n_experts {
                                target[te as usize] = 1.0;
                            }
                        }
                        let mut d_logits = vec![0.0_f32; n_experts];
                        for e in 0..n_experts {
                            let p = 1.0 / (1.0 + (-(logits[e] + pred.b2[e])).exp());
                            // Positive class up-weighted so sparse active experts receive crisp recall signal
                            let wt = if target[e] > 0.5 { 4.0 } else { 1.0 };
                            d_logits[e] = wt * (p - target[e]) / (n_experts as f32);
                        }

                        // Backprop W2, b2, h
                        let mut d_h = vec![0.0_f32; mlp_hidden];
                        for e in 0..n_experts {
                            let g = d_logits[e];
                            pred.b2[e] -= lr * g;
                            let row = e * mlp_hidden;
                            for j in 0..mlp_hidden {
                                d_h[j] += pred.w2[row + j] * g;
                                pred.w2[row + j] -= lr * g * h[j];
                            }
                        }
                        // Backprop W1, b1
                        for j in 0..mlp_hidden {
                            let z = pre_h[j];
                            let sig = 1.0 / (1.0 + (-z).exp());
                            let d_silu = sig * (1.0 + z * (1.0 - sig));
                            let g1 = d_h[j] * d_silu;
                            pred.b1[j] -= lr * g1;
                            let row = j * in_dim;
                            for k in 0..in_dim {
                                if x[k] != 0.0 {
                                    pred.w1[row + k] -= lr * g1 * x[k];
                                }
                            }
                        }
                    }
                    // Update exponential activation history
                    for l in 0..n_layers.min(tok.layer_experts.len()) {
                        for v in &mut hist[l] {
                            *v *= decay;
                        }
                        for &e in &tok.layer_experts[l] {
                            if (e as usize) < n_experts {
                                hist[l][e as usize] = (hist[l][e as usize] + 1.0).min(2.0);
                            }
                        }
                    }
                }
            }
        }
        pred
    }
}

// ---------------------------------------------------------------------------
// 5-Policy Bounded Slab Cache + Asynchronous Coalescing NVMe Prefetcher
// ---------------------------------------------------------------------------

/// The 5 cache replacement & predictive paging policies benchmarked head-to-head.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "policy", rename_all = "kebab-case")]
pub enum PagingPolicy {
    /// Demand-paged Least Recently Used baseline (no prefetching).
    Lru,
    /// Demand-paged decayed Frequency-Weighted LFU baseline (no prefetching).
    Lfu,
    /// LFU/LRU + asynchronous lookahead prefetch from empirical Markov transition probabilities.
    MarkovTransition {
        lookahead: usize,
        prefetch_k: usize,
    },
    /// LFU/LRU + asynchronous lookahead prefetch from lightweight Firewater-derived neural predictor.
    FirewaterPredictor {
        lookahead: usize,
        prefetch_k: usize,
    },
    /// Three-level Sommelier routing:
    /// 1. Firewater task-level semantic working-set preloader (warmed before token 0 from task prior)
    /// 2. Sommelier per-layer micro-predictor (asynchronous lookahead prefetch)
    /// 3. Original MoE router (100% authoritative — preserves model semantics identically)
    FirewaterThreeLevel {
        lookahead: usize,
        prefetch_k: usize,
    },
    /// Clairvoyant upper bound: Belady's MIN eviction + oracle lookahead prefetch.
    Oracle {
        lookahead: usize,
    },
}

impl PagingPolicy {
    pub fn label(&self) -> String {
        match self {
            Self::Lru => "lru".into(),
            Self::Lfu => "lfu".into(),
            Self::MarkovTransition { lookahead, prefetch_k } => {
                format!("markov(h={lookahead},p={prefetch_k})")
            }
            Self::FirewaterPredictor { lookahead, prefetch_k } => {
                format!("firewater-predictor(h={lookahead},p={prefetch_k})")
            }
            Self::FirewaterThreeLevel { lookahead, prefetch_k } => {
                format!("firewater-3level(h={lookahead},p={prefetch_k})")
            }
            Self::Oracle { lookahead } => format!("oracle(h={lookahead})"),
        }
    }
}

/// Complete empirical paging, I/O, prefetch, stall, overhead, and memory metrics.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SommelierTelemetry {
    pub policy: String,
    pub workload: String,
    pub clustered_disk_layout: bool,
    pub direct_io_nocache: bool,
    pub cache_capacity_experts: usize,
    pub cache_capacity_bytes: u64,
    pub total_model_experts: usize,
    pub tokens_processed: usize,

    // Hit / Miss Accounting (both expert count AND exact bytes)
    pub expert_hits: u64,
    pub expert_misses: u64,
    pub bytes_hit: u64,
    pub bytes_miss: u64,

    // Real SSD I/O Accounting
    pub ssd_reads_issued: u64,
    pub ssd_coalesced_batches: u64,
    pub ssd_experts_loaded: u64,
    pub ssd_bytes_read: u64,

    // Prefetch Accuracy & Wasted Bandwidth Accounting
    pub prefetch_issued: u64,
    pub prefetch_completed_in_time: u64,
    pub prefetch_used: u64,
    pub prefetch_wasted_reads: u64,
    pub prefetch_wasted_bytes: u64,

    // Latency & Overhead Accounting (nanoseconds -> ms/token)
    pub gpu_stall_ns: u64,
    pub predictor_overhead_ns: u64,
    pub total_compute_ns: u64,
    pub total_wall_ns: u64,

    // Memory Pressure Accounting
    pub resident_skeleton_bytes: u64,
    pub peak_slab_cache_bytes: u64,
    pub predictor_memory_bytes: u64,

    // Zero-Overflow Scratch-Stream Bypass Accounting (prevents cross-layer thrashing under k=8..16!)
    #[serde(default)]
    pub scratch_bypass_experts: u64,

    /// Sommelier v9 `PBP4_G64` progressive precision promotion/demotion & effective bpp telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pbp4: Option<Pbp4Telemetry>,

    /// Sommelier v9 P0.3 context-aware dynamic memory budgeting snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_budget: Option<ContextBudgetBreakdown>,
}

// ===========================================================================
// Sommelier v9 P0.2: Dynamic Precision Promotion & Demotion (`PBP4_G64`)
// Sommelier v9 P0.3: Context-Aware Dynamic Memory Budgeting
// ===========================================================================

/// Runtime precision policy for a Sommelier v9 `PBP4_G64` bottle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Pbp4DynamicPolicy {
    /// Initial precision level on cold non-boundary expert miss (`2`, `3`, or `4`). Default `2`.
    pub initial_level: u8,
    /// Initial precision level for sensitive boundary / full-attention anchor layers. Default `3`.
    pub boundary_initial_level: u8,
    /// Whether to protect early/late/full-attention layers from Q2 cold starts. Default `true`.
    pub guard_boundary_layers: bool,
    /// Promote `P2 -> P3` when expert hits reach this count (reads ONLY `+1.00 bpp` `P3`). Default `2`.
    pub promote_p3_hits: u32,
    /// Promote `P3 -> P4` when expert hits reach this count (reads ONLY `+1.00 bpp` `P4`). Default `4`.
    pub promote_p4_hits: u32,
    /// Experts whose batch routing weight `>= immediate_p3_weight` start/promote directly to Level 3.
    pub immediate_p3_weight: f32,
    /// Experts whose batch routing weight `>= immediate_p4_weight` and `hits >= 2` promote to Level 4.
    pub immediate_p4_weight: f32,
    /// Fraction of `P2` slot count budgeted for `P3` delta slots (`0.0..=1.0`). Default `0.75`.
    pub p3_pool_ratio: f32,
    /// Fraction of `P2` slot count budgeted for `P4` delta slots (`0.0..=1.0`). Default `0.30`.
    pub p4_pool_ratio: f32,
}

impl Default for Pbp4DynamicPolicy {
    fn default() -> Self {
        Self {
            initial_level: 2,
            boundary_initial_level: 3,
            guard_boundary_layers: true,
            promote_p3_hits: 2,
            promote_p4_hits: 3,
            immediate_p3_weight: 0.14,
            immediate_p4_weight: 0.24,
            p3_pool_ratio: 0.85,
            p4_pool_ratio: 0.55,
        }
    }
}

/// Selects fixed-level ablation (`2`/`3`/`4`) or adaptive runtime promotion/demotion (`Dynamic`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum Pbp4PrecisionMode {
    FixedLevel(u8),
    Dynamic(Pbp4DynamicPolicy),
}

impl Default for Pbp4PrecisionMode {
    fn default() -> Self {
        Self::Dynamic(Pbp4DynamicPolicy::default())
    }
}

impl Pbp4PrecisionMode {
    pub fn parse_cli(spec: &str) -> Result<Self> {
        let s = spec.trim().to_ascii_lowercase();
        match s.as_str() {
            "fixed2" | "p2" | "l2" | "2" => Ok(Self::FixedLevel(2)),
            "fixed3" | "p3" | "l3" | "3" => Ok(Self::FixedLevel(3)),
            "fixed4" | "p4" | "l4" | "4" => Ok(Self::FixedLevel(4)),
            "dynamic" | "auto" | "v9" => Ok(Self::Dynamic(Pbp4DynamicPolicy::default())),
            "dynamic-fast" | "fast" => Ok(Self::Dynamic(Pbp4DynamicPolicy {
                initial_level: 2,
                boundary_initial_level: 3,
                guard_boundary_layers: true,
                promote_p3_hits: 3,
                promote_p4_hits: 6,
                immediate_p3_weight: 0.22,
                immediate_p4_weight: 0.35,
                p3_pool_ratio: 0.65,
                p4_pool_ratio: 0.20,
            })),
            "dynamic-quality" | "quality" => Ok(Self::Dynamic(Pbp4DynamicPolicy {
                initial_level: 3,
                boundary_initial_level: 3,
                guard_boundary_layers: true,
                promote_p3_hits: 1,
                promote_p4_hits: 2,
                immediate_p3_weight: 0.0,
                immediate_p4_weight: 0.18,
                p3_pool_ratio: 0.95,
                p4_pool_ratio: 0.65,
            })),
            other => bail!(
                "unknown PBP4 mode '{other}' (expected fixed2|fixed3|fixed4|dynamic|dynamic-fast|dynamic-quality)"
            ),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::FixedLevel(lvl) => format!("pbp4-fixed-L{lvl}"),
            Self::Dynamic(_) => "pbp4-dynamic".to_string(),
        }
    }

    /// Computes `(p2_cap, p3_cap, p4_cap)` slot counts that fit cleanly inside `budget_bytes`.
    pub fn compute_plane_caps(&self, arch: &SommelierArchConfig, budget_bytes: u64) -> (usize, usize, usize) {
        let p2_b = arch.expert_pbp4_p2_bytes().max(1);
        let d_b = arch.expert_pbp4_delta_bytes().max(1);
        match self {
            Self::FixedLevel(2) => ((budget_bytes / p2_b) as usize, 0, 0),
            Self::FixedLevel(3) => {
                let cap = (budget_bytes / (p2_b + d_b)) as usize;
                (cap, cap, 0)
            }
            Self::FixedLevel(_) => {
                let cap = (budget_bytes / (p2_b + 2 * d_b)) as usize;
                (cap, cap, cap)
            }
            Self::Dynamic(pol) => {
                let r3 = pol.p3_pool_ratio.clamp(0.0, 1.0) as f64;
                let r4 = pol.p4_pool_ratio.clamp(0.0, r3 as f32) as f64;
                let eff_per_p2 = (p2_b as f64) + r3 * (d_b as f64) + r4 * (d_b as f64);
                let p2_cap = ((budget_bytes as f64) / eff_per_p2).floor() as usize;
                let p3_cap = ((p2_cap as f64) * r3).floor() as usize;
                let p4_cap = ((p2_cap as f64) * r4).floor() as usize;
                (p2_cap, p3_cap.min(p2_cap), p4_cap.min(p3_cap))
            }
        }
    }
}

/// Complete telemetry for Sommelier v9 `PBP4_G64` dynamic precision execution.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Pbp4Telemetry {
    pub mode: String,
    pub p2_capacity: usize,
    pub p3_capacity: usize,
    pub p4_capacity: usize,
    pub active_p2_capacity: usize,
    pub active_p3_capacity: usize,
    pub active_p4_capacity: usize,
    pub dispatches_l2: u64,
    pub dispatches_l3: u64,
    pub dispatches_l4: u64,
    pub promotions_l2_to_l3: u64,
    pub promotions_l3_to_l4: u64,
    pub demotions_l4_to_l3: u64,
    pub demotions_l3_to_l2: u64,
    pub context_demotions_l4_to_l3: u64,
    pub context_demotions_l3_to_l2: u64,
    pub p2_hits: u64,
    pub p2_misses: u64,
    pub p3_hits: u64,
    pub p3_misses: u64,
    pub p4_hits: u64,
    pub p4_misses: u64,
    pub bytes_read_p2: u64,
    pub bytes_read_p3: u64,
    pub bytes_read_p4: u64,
    pub effective_mean_bpp: f64,
}

impl Pbp4Telemetry {
    pub fn recompute_effective_bpp(&mut self) {
        let tot = self.dispatches_l2 + self.dispatches_l3 + self.dispatches_l4;
        if tot == 0 {
            self.effective_mean_bpp = 0.0;
        } else {
            self.effective_mean_bpp = (2.50 * self.dispatches_l2 as f64
                + 3.50 * self.dispatches_l3 as f64
                + 4.50 * self.dispatches_l4 as f64)
                / (tot as f64);
        }
    }
}

/// Slot residency location for one bit-plane (`P2`, `P3`, or `P4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pbp4SlotLoc {
    /// Persistent pool slot `0..phys_cap`.
    Pool(u32),
    /// Transient per-layer scratch slot `0..32` (never evicts persistent cache).
    Scratch(u32),
    /// Plane not active for this dispatch.
    None,
}

/// One plane load to be executed via zero-copy `pread` straight into unified `MTLBuffer` memory.
#[derive(Debug, Clone, Copy)]
pub struct Pbp4PlaneLoad {
    pub key: ExpertKey,
    pub plane: Pbp4Plane,
    pub loc: Pbp4SlotLoc,
}

/// Resolved execution descriptor for one unique expert in a layer.
#[derive(Debug, Clone, Copy)]
pub struct Pbp4ResolvedExpert {
    pub key: ExpertKey,
    /// Active precision level (`2`, `3`, or `4`) for this dispatch.
    pub level: u8,
    pub p2_loc: Pbp4SlotLoc,
    pub p3_loc: Pbp4SlotLoc,
    pub p4_loc: Pbp4SlotLoc,
}

/// Output of planning one MoE layer's dynamic promotion/demotion & plane loads.
#[derive(Debug, Clone)]
pub struct Pbp4LayerPlan {
    pub experts: Vec<Pbp4ResolvedExpert>,
    pub loads: Vec<Pbp4PlaneLoad>,
    pub bytes_hit: u64,
    pub bytes_miss: u64,
    pub expert_hits: u64,
    pub expert_misses: u64,
}

#[derive(Debug, Clone, Copy)]
struct Pbp4ResidentEntry {
    key: ExpertKey,
    p2_slot: u32,
    p3_slot: Option<u32>,
    p4_slot: Option<u32>,
    last_tick: u64,
    p3_tick: u64,
    p4_tick: u64,
    hits: u32,
}

/// O(1)/O(log N) **Sommelier v9 Dynamic Precision Plane Cache** managing three separate fixed-slot
/// pools (`P2`, `P3`, `P4`) with:
/// - **Zero-copy runtime promotion (`P2 → P3 → P4`)**: allocates only the delta slot and schedules
///   a `+1.00 bpp` plane `pread`, leaving `P2` (and `P3`) untouched in place.
/// - **Instant zero-I/O demotion (`P4 → P3 → P2`)**: frees delta slots under pool pressure or
///   context-growth budget shrinks with zero disk I/O and zero memory fragmentation.
/// - **Min-heap slot packing**: always allocates the lowest available slot index so `shrink_plane_slots`
///   can physically release tail `MTLBuffer` chunks cleanly.
pub struct Pbp4DynamicCache {
    pub mode: Pbp4PrecisionMode,
    arch: SommelierArchConfig,
    phys_cap_p2: usize,
    phys_cap_p3: usize,
    phys_cap_p4: usize,
    active_cap_p2: usize,
    active_cap_p3: usize,
    active_cap_p4: usize,
    p2_bytes: u64,
    delta_bytes: u64,
    tick: u64,
    entries: HashMap<ExpertKey, Pbp4ResidentEntry>,
    seen_hits: HashMap<ExpertKey, u32>,
    layer_p2_counts: Vec<usize>,
    layer_p3_counts: Vec<usize>,
    layer_p4_counts: Vec<usize>,
    free_p2: BinaryHeap<Reverse<u32>>,
    free_p3: BinaryHeap<Reverse<u32>>,
    free_p4: BinaryHeap<Reverse<u32>>,
    lru_p2: BTreeSet<(u64, ExpertKey)>,
    lru_p3: BTreeSet<(bool, u64, ExpertKey)>,
    lru_p4: BTreeSet<(u64, ExpertKey)>,
    pub telemetry: Pbp4Telemetry,
}

impl Pbp4DynamicCache {
    pub fn new(
        arch: SommelierArchConfig,
        mode: Pbp4PrecisionMode,
        p2_cap: usize,
        p3_cap: usize,
        p4_cap: usize,
    ) -> Self {
        let mut free_p2 = BinaryHeap::with_capacity(p2_cap);
        for s in 0..p2_cap as u32 {
            free_p2.push(Reverse(s));
        }
        let mut free_p3 = BinaryHeap::with_capacity(p3_cap);
        for s in 0..p3_cap as u32 {
            free_p3.push(Reverse(s));
        }
        let mut free_p4 = BinaryHeap::with_capacity(p4_cap);
        for s in 0..p4_cap as u32 {
            free_p4.push(Reverse(s));
        }
        let p2_bytes = arch.expert_pbp4_p2_bytes();
        let delta_bytes = arch.expert_pbp4_delta_bytes();
        let n_layers = arch.n_layers.max(1);
        let mut tel = Pbp4Telemetry::default();
        tel.mode = mode.label();
        tel.p2_capacity = p2_cap;
        tel.p3_capacity = p3_cap;
        tel.p4_capacity = p4_cap;
        tel.active_p2_capacity = p2_cap;
        tel.active_p3_capacity = p3_cap;
        tel.active_p4_capacity = p4_cap;
        Self {
            mode,
            arch,
            phys_cap_p2: p2_cap,
            phys_cap_p3: p3_cap,
            phys_cap_p4: p4_cap,
            active_cap_p2: p2_cap,
            active_cap_p3: p3_cap,
            active_cap_p4: p4_cap,
            p2_bytes,
            delta_bytes,
            tick: 0,
            entries: HashMap::with_capacity(p2_cap),
            seen_hits: HashMap::new(),
            layer_p2_counts: vec![0; n_layers],
            layer_p3_counts: vec![0; n_layers],
            layer_p4_counts: vec![0; n_layers],
            free_p2,
            free_p3,
            free_p4,
            lru_p2: BTreeSet::new(),
            lru_p3: BTreeSet::new(),
            lru_p4: BTreeSet::new(),
            telemetry: tel,
        }
    }

    pub fn active_caps(&self) -> (usize, usize, usize) {
        (self.active_cap_p2, self.active_cap_p3, self.active_cap_p4)
    }

    pub fn phys_caps(&self) -> (usize, usize, usize) {
        (self.phys_cap_p2, self.phys_cap_p3, self.phys_cap_p4)
    }

    pub fn resident_bytes_now(&self) -> u64 {
        let n2 = self.entries.len() as u64;
        let n3: u64 = self.layer_p3_counts.iter().sum::<usize>() as u64;
        let n4: u64 = self.layer_p4_counts.iter().sum::<usize>() as u64;
        n2 * self.p2_bytes + (n3 + n4) * self.delta_bytes
    }

    /// Resets per-turn counters while keeping the warm resident slot pools intact (for persistent serving!).
    pub fn reset_turn_telemetry(&mut self) {
        let mut tel = Pbp4Telemetry::default();
        tel.mode = self.mode.label();
        tel.p2_capacity = self.phys_cap_p2;
        tel.p3_capacity = self.phys_cap_p3;
        tel.p4_capacity = self.phys_cap_p4;
        tel.active_p2_capacity = self.active_cap_p2;
        tel.active_p3_capacity = self.active_cap_p3;
        tel.active_p4_capacity = self.active_cap_p4;
        self.telemetry = tel;
    }

    /// Shrinks or expands active slot caps `(new_p2, new_p3, new_p4)` to match physical `MTLBuffer`
    /// chunk shedding/expansion driven by [`ContextMemoryBudgeter`]!
    ///
    /// Guarantees ZERO resident entry references any slot `>= new_cap` after return, performing
    /// instant zero-I/O demotions (`P4 -> P3`, `P3 -> P2`) first before any `P2` evictions.
    pub fn set_active_caps(&mut self, new_p2: usize, new_p3: usize, new_p4: usize) {
        let np2 = new_p2.min(self.phys_cap_p2);
        let np3 = new_p3.min(self.phys_cap_p3).min(np2);
        let np4 = new_p4.min(self.phys_cap_p4).min(np3);

        // 1. Demote any P4 slots >= np4 (zero-I/O!)
        if np4 < self.active_cap_p4 {
            let mut to_demote: Vec<ExpertKey> = self
                .entries
                .values()
                .filter(|e| e.p4_slot.map(|s| s as usize >= np4).unwrap_or(false))
                .map(|e| e.key)
                .collect();
            for k in to_demote.drain(..) {
                self.demote_p4_of(k, true);
            }
            // If resident P4 count still exceeds np4, demote coldest P4 holders too.
            while self.resident_p4_count() > np4 {
                if let Some(vk) = self.pick_p4_victim(&HashSet::new()) {
                    self.demote_p4_of(vk, true);
                } else {
                    break;
                }
            }
        }

        // 2. Demote any P3 slots >= np3 (zero-I/O!; demotes attached P4 first if present)
        if np3 < self.active_cap_p3 {
            let mut to_demote: Vec<ExpertKey> = self
                .entries
                .values()
                .filter(|e| e.p3_slot.map(|s| s as usize >= np3).unwrap_or(false))
                .map(|e| e.key)
                .collect();
            for k in to_demote.drain(..) {
                self.demote_p3_of(k, true);
            }
            while self.resident_p3_count() > np3 {
                if let Some(vk) = self.pick_p3_victim(&HashSet::new()) {
                    self.demote_p3_of(vk, true);
                } else {
                    break;
                }
            }
        }

        // 3. Evict any P2 slots >= np2
        if np2 < self.active_cap_p2 {
            let mut to_evict: Vec<ExpertKey> = self
                .entries
                .values()
                .filter(|e| e.p2_slot as usize >= np2)
                .map(|e| e.key)
                .collect();
            for k in to_evict.drain(..) {
                self.evict_p2(k, true);
            }
            while self.entries.len() > np2 {
                if let Some(vk) = self.pick_p2_victim(&HashSet::new()) {
                    self.evict_p2(vk, true);
                } else {
                    break;
                }
            }
        }

        // Rebuild min-heaps cleanly for exact [0..np*] range minus occupied slots!
        self.active_cap_p2 = np2;
        self.active_cap_p3 = np3;
        self.active_cap_p4 = np4;
        self.rebuild_free_heaps();
        self.telemetry.active_p2_capacity = np2;
        self.telemetry.active_p3_capacity = np3;
        self.telemetry.active_p4_capacity = np4;
    }

    fn rebuild_free_heaps(&mut self) {
        let mut used2 = vec![false; self.active_cap_p2];
        let mut used3 = vec![false; self.active_cap_p3];
        let mut used4 = vec![false; self.active_cap_p4];
        for e in self.entries.values() {
            if (e.p2_slot as usize) < used2.len() {
                used2[e.p2_slot as usize] = true;
            }
            if let Some(s3) = e.p3_slot {
                if (s3 as usize) < used3.len() {
                    used3[s3 as usize] = true;
                }
            }
            if let Some(s4) = e.p4_slot {
                if (s4 as usize) < used4.len() {
                    used4[s4 as usize] = true;
                }
            }
        }
        self.free_p2.clear();
        for (i, &u) in used2.iter().enumerate() {
            if !u {
                self.free_p2.push(Reverse(i as u32));
            }
        }
        self.free_p3.clear();
        for (i, &u) in used3.iter().enumerate() {
            if !u {
                self.free_p3.push(Reverse(i as u32));
            }
        }
        self.free_p4.clear();
        for (i, &u) in used4.iter().enumerate() {
            if !u {
                self.free_p4.push(Reverse(i as u32));
            }
        }
    }

    fn resident_p3_count(&self) -> usize {
        self.layer_p3_counts.iter().sum()
    }

    fn resident_p4_count(&self) -> usize {
        self.layer_p4_counts.iter().sum()
    }

    fn pop_free_p2(&mut self) -> Option<u32> {
        while let Some(Reverse(s)) = self.free_p2.pop() {
            if (s as usize) < self.active_cap_p2 {
                return Some(s);
            }
        }
        None
    }

    fn pop_free_p3(&mut self) -> Option<u32> {
        while let Some(Reverse(s)) = self.free_p3.pop() {
            if (s as usize) < self.active_cap_p3 {
                return Some(s);
            }
        }
        None
    }

    fn pop_free_p4(&mut self) -> Option<u32> {
        while let Some(Reverse(s)) = self.free_p4.pop() {
            if (s as usize) < self.active_cap_p4 {
                return Some(s);
            }
        }
        None
    }

    fn demote_p4_of(&mut self, key: ExpertKey, is_context_shrink: bool) -> Option<u32> {
        if let Some(ent) = self.entries.get_mut(&key) {
            if let Some(s4) = ent.p4_slot.take() {
                self.lru_p4.remove(&(ent.p4_tick, key));
                // Update P3 priority from has_p4=true -> has_p4=false!
                if ent.p3_slot.is_some() {
                    self.lru_p3.remove(&(true, ent.p3_tick, key));
                    self.lru_p3.insert((false, ent.p3_tick, key));
                }
                let l = key.layer_id as usize;
                if l < self.layer_p4_counts.len() {
                    self.layer_p4_counts[l] = self.layer_p4_counts[l].saturating_sub(1);
                }
                if (s4 as usize) < self.active_cap_p4 {
                    self.free_p4.push(Reverse(s4));
                }
                self.telemetry.demotions_l4_to_l3 += 1;
                if is_context_shrink {
                    self.telemetry.context_demotions_l4_to_l3 += 1;
                }
                return Some(s4);
            }
        }
        None
    }

    fn demote_p3_of(&mut self, key: ExpertKey, is_context_shrink: bool) -> Option<u32> {
        // Must drop P4 first since Level 4 algebraically requires P3!
        self.demote_p4_of(key, is_context_shrink);
        if let Some(ent) = self.entries.get_mut(&key) {
            if let Some(s3) = ent.p3_slot.take() {
                self.lru_p3.remove(&(false, ent.p3_tick, key));
                let l = key.layer_id as usize;
                if l < self.layer_p3_counts.len() {
                    self.layer_p3_counts[l] = self.layer_p3_counts[l].saturating_sub(1);
                }
                if (s3 as usize) < self.active_cap_p3 {
                    self.free_p3.push(Reverse(s3));
                }
                self.telemetry.demotions_l3_to_l2 += 1;
                if is_context_shrink {
                    self.telemetry.context_demotions_l3_to_l2 += 1;
                }
                return Some(s3);
            }
        }
        None
    }

    fn evict_p2(&mut self, key: ExpertKey, is_context_shrink: bool) -> Option<u32> {
        self.demote_p3_of(key, is_context_shrink);
        if let Some(ent) = self.entries.remove(&key) {
            self.lru_p2.remove(&(ent.last_tick, key));
            let l = key.layer_id as usize;
            if l < self.layer_p2_counts.len() {
                self.layer_p2_counts[l] = self.layer_p2_counts[l].saturating_sub(1);
            }
            if (ent.p2_slot as usize) < self.active_cap_p2 {
                self.free_p2.push(Reverse(ent.p2_slot));
            }
            return Some(ent.p2_slot);
        }
        None
    }

    fn pick_p2_victim(&self, pinned: &HashSet<ExpertKey>) -> Option<ExpertKey> {
        let floor = (self.active_cap_p2 / self.arch.n_layers.max(1)) * 3 / 4;
        let mut fallback: Option<ExpertKey> = None;
        for &(_, k) in &self.lru_p2 {
            if pinned.contains(&k) {
                continue;
            }
            if fallback.is_none() {
                fallback = Some(k);
            }
            let l = k.layer_id as usize;
            if l < self.layer_p2_counts.len() && self.layer_p2_counts[l] > floor {
                return Some(k);
            }
        }
        fallback
    }

    fn pick_p3_victim(&self, pinned: &HashSet<ExpertKey>) -> Option<ExpertKey> {
        let floor = (self.active_cap_p3 / self.arch.n_layers.max(1)) * 3 / 4;
        let mut fallback: Option<ExpertKey> = None;
        for &(_, _, k) in &self.lru_p3 {
            if pinned.contains(&k) {
                continue;
            }
            if fallback.is_none() {
                fallback = Some(k);
            }
            let l = k.layer_id as usize;
            if l < self.layer_p3_counts.len() && self.layer_p3_counts[l] > floor {
                return Some(k);
            }
        }
        fallback
    }

    fn pick_p4_victim(&self, pinned: &HashSet<ExpertKey>) -> Option<ExpertKey> {
        let floor = (self.active_cap_p4 / self.arch.n_layers.max(1)) * 3 / 4;
        let mut fallback: Option<ExpertKey> = None;
        for &(_, k) in &self.lru_p4 {
            if pinned.contains(&k) {
                continue;
            }
            if fallback.is_none() {
                fallback = Some(k);
            }
            let l = k.layer_id as usize;
            if l < self.layer_p4_counts.len() && self.layer_p4_counts[l] > floor {
                return Some(k);
            }
        }
        fallback
    }

    fn decide_target_level(&self, key: ExpertKey, cur_level: u8, total_hits: u32, max_wt: f32) -> u8 {
        match &self.mode {
            Pbp4PrecisionMode::FixedLevel(lvl) => (*lvl).clamp(2, 4),
            Pbp4PrecisionMode::Dynamic(pol) => {
                let is_guarded =
                    pol.guard_boundary_layers && self.arch.is_boundary_anchor_layer(key.layer_id as usize);
                let mut target = if cur_level == 0 {
                    // Cold miss
                    if is_guarded {
                        pol.boundary_initial_level.clamp(2, 4)
                    } else if max_wt >= pol.immediate_p3_weight || total_hits >= pol.promote_p3_hits {
                        3
                    } else {
                        pol.initial_level.clamp(2, 4)
                    }
                } else if cur_level == 2 {
                    // Resident at P2: check promotion to P3!
                    if total_hits >= pol.promote_p3_hits
                        || is_guarded
                        || max_wt >= pol.immediate_p3_weight
                    {
                        3
                    } else {
                        2
                    }
                } else if cur_level == 3 {
                    // Resident at P2+P3: check promotion to P4!
                    let p4_thresh = if is_guarded {
                        pol.promote_p4_hits.saturating_sub(1).max(2)
                    } else {
                        pol.promote_p4_hits.max(2)
                    };
                    if total_hits >= p4_thresh
                        || (total_hits >= 2 && max_wt >= pol.immediate_p4_weight)
                    {
                        4
                    } else {
                        3
                    }
                } else {
                    4
                };

                // Clamp dynamic promotions to currently active delta pools (respects P0.3 shrinking!)
                if self.active_cap_p4 == 0 {
                    target = target.min(3);
                }
                if self.active_cap_p3 == 0 {
                    target = target.min(2);
                }
                target
            }
        }
    }

    /// Plans one MoE layer's authoritative expert precision levels, promotions, zero-I/O demotions,
    /// and exact delta-only NVMe `pread` targets!
    pub fn plan_layer(&mut self, unique_exps: &[(ExpertKey, f32)]) -> Pbp4LayerPlan {
        self.tick += 1;
        let now = self.tick;
        let pinned: HashSet<ExpertKey> = unique_exps.iter().map(|&(k, _)| k).collect();

        let mut experts = Vec::with_capacity(unique_exps.len());
        let mut loads = Vec::new();
        let mut bytes_hit = 0u64;
        let mut bytes_miss = 0u64;
        let mut expert_hits = 0u64;
        let mut expert_misses = 0u64;
        let mut scr_p2_next = 0u32;
        let mut scr_p3_next = 0u32;
        let mut scr_p4_next = 0u32;

        for &(key, max_wt) in unique_exps {
            let total_hits = {
                let c = self.seen_hits.entry(key).or_insert(0);
                *c = c.saturating_add(1);
                *c
            };
            let cur_level = self
                .entries
                .get(&key)
                .map(|e| {
                    if e.p4_slot.is_some() {
                        4
                    } else if e.p3_slot.is_some() {
                        3
                    } else {
                        2
                    }
                })
                .unwrap_or(0);
            let target_level = self.decide_target_level(key, cur_level, total_hits, max_wt);

            // 1. Resolve P2 base plane
            let (p2_loc, p2_is_persistent) = if let Some(ent) = self.entries.get_mut(&key) {
                self.lru_p2.remove(&(ent.last_tick, key));
                ent.last_tick = now;
                self.lru_p2.insert((now, key));
                ent.hits = ent.hits.saturating_add(1);
                self.telemetry.p2_hits += 1;
                bytes_hit += self.p2_bytes;
                expert_hits += 1;
                (Pbp4SlotLoc::Pool(ent.p2_slot), true)
            } else {
                self.telemetry.p2_misses += 1;
                bytes_miss += self.p2_bytes;
                self.telemetry.bytes_read_p2 += self.p2_bytes;
                expert_misses += 1;
                let maybe_slot = if self.active_cap_p2 == 0 {
                    None
                } else if let Some(s) = self.pop_free_p2() {
                    Some(s)
                } else if let Some(vk) = self.pick_p2_victim(&pinned) {
                    self.evict_p2(vk, false);
                    self.pop_free_p2()
                } else {
                    None
                };
                if let Some(s2) = maybe_slot {
                    let l = key.layer_id as usize;
                    if l < self.layer_p2_counts.len() {
                        self.layer_p2_counts[l] += 1;
                    }
                    self.entries.insert(
                        key,
                        Pbp4ResidentEntry {
                            key,
                            p2_slot: s2,
                            p3_slot: None,
                            p4_slot: None,
                            last_tick: now,
                            p3_tick: 0,
                            p4_tick: 0,
                            hits: 1,
                        },
                    );
                    self.lru_p2.insert((now, key));
                    let loc = Pbp4SlotLoc::Pool(s2);
                    loads.push(Pbp4PlaneLoad {
                        key,
                        plane: Pbp4Plane::P2,
                        loc,
                    });
                    (loc, true)
                } else {
                    let loc = Pbp4SlotLoc::Scratch(scr_p2_next);
                    scr_p2_next += 1;
                    loads.push(Pbp4PlaneLoad {
                        key,
                        plane: Pbp4Plane::P2,
                        loc,
                    });
                    (loc, false)
                }
            };

            // 2. Resolve P3 delta plane (if target_level >= 3)
            let mut actual_level = 2u8;
            let p3_loc = if target_level >= 3 {
                if p2_is_persistent {
                    let existing_p3 = self.entries.get_mut(&key).and_then(|e| {
                        if let Some(s3) = e.p3_slot {
                            let has_p4 = e.p4_slot.is_some();
                            let old_t = e.p3_tick;
                            e.p3_tick = now;
                            Some((s3, has_p4, old_t))
                        } else {
                            None
                        }
                    });
                    if let Some((s3, has_p4, old_t)) = existing_p3 {
                        self.lru_p3.remove(&(has_p4, old_t, key));
                        self.lru_p3.insert((has_p4, now, key));
                        self.telemetry.p3_hits += 1;
                        bytes_hit += self.delta_bytes;
                        actual_level = 3;
                        Pbp4SlotLoc::Pool(s3)
                    } else {
                        let maybe_s3 = if self.active_cap_p3 == 0 {
                            None
                        } else if let Some(s) = self.pop_free_p3() {
                            Some(s)
                        } else if let Some(vk) = self.pick_p3_victim(&pinned) {
                            self.demote_p3_of(vk, false);
                            self.pop_free_p3()
                        } else {
                            None
                        };
                        if let Some(s3) = maybe_s3 {
                            if let Some(ent) = self.entries.get_mut(&key) {
                                ent.p3_slot = Some(s3);
                                ent.p3_tick = now;
                            }
                            self.lru_p3.insert((false, now, key));
                            let l = key.layer_id as usize;
                            if l < self.layer_p3_counts.len() {
                                self.layer_p3_counts[l] += 1;
                            }
                            if cur_level == 2 {
                                self.telemetry.promotions_l2_to_l3 += 1;
                            }
                            self.telemetry.p3_misses += 1;
                            bytes_miss += self.delta_bytes;
                            self.telemetry.bytes_read_p3 += self.delta_bytes;
                            let loc = Pbp4SlotLoc::Pool(s3);
                            loads.push(Pbp4PlaneLoad {
                                key,
                                plane: Pbp4Plane::P3,
                                loc,
                            });
                            actual_level = 3;
                            loc
                        } else if matches!(self.mode, Pbp4PrecisionMode::FixedLevel(_)) {
                            // FixedLevel(3/4) still executes faithfully via scratch even at cap=0!
                            self.telemetry.p3_misses += 1;
                            bytes_miss += self.delta_bytes;
                            self.telemetry.bytes_read_p3 += self.delta_bytes;
                            let loc = Pbp4SlotLoc::Scratch(scr_p3_next);
                            scr_p3_next += 1;
                            loads.push(Pbp4PlaneLoad {
                                key,
                                plane: Pbp4Plane::P3,
                                loc,
                            });
                            actual_level = 3;
                            loc
                        } else {
                            Pbp4SlotLoc::None
                        }
                    }
                } else {
                    // P2 itself went to scratch; put P3 in scratch too!
                    self.telemetry.p3_misses += 1;
                    bytes_miss += self.delta_bytes;
                    self.telemetry.bytes_read_p3 += self.delta_bytes;
                    let loc = Pbp4SlotLoc::Scratch(scr_p3_next);
                    scr_p3_next += 1;
                    loads.push(Pbp4PlaneLoad {
                        key,
                        plane: Pbp4Plane::P3,
                        loc,
                    });
                    actual_level = 3;
                    loc
                }
            } else {
                Pbp4SlotLoc::None
            };

            // 3. Resolve P4 delta plane (if target_level >= 4 AND P3 is active!)
            let p4_loc = if target_level >= 4 && actual_level >= 3 {
                if p2_is_persistent && matches!(p3_loc, Pbp4SlotLoc::Pool(_)) {
                    let existing_p4 = self.entries.get_mut(&key).and_then(|e| {
                        if let Some(s4) = e.p4_slot {
                            let old_t = e.p4_tick;
                            e.p4_tick = now;
                            Some((s4, old_t))
                        } else {
                            None
                        }
                    });
                    if let Some((s4, old_t)) = existing_p4 {
                        self.lru_p4.remove(&(old_t, key));
                        self.lru_p4.insert((now, key));
                        self.telemetry.p4_hits += 1;
                        bytes_hit += self.delta_bytes;
                        actual_level = 4;
                        Pbp4SlotLoc::Pool(s4)
                    } else {
                        let maybe_s4 = if self.active_cap_p4 == 0 {
                            None
                        } else if let Some(s) = self.pop_free_p4() {
                            Some(s)
                        } else if let Some(vk) = self.pick_p4_victim(&pinned) {
                            self.demote_p4_of(vk, false);
                            self.pop_free_p4()
                        } else {
                            None
                        };
                        if let Some(s4) = maybe_s4 {
                            if let Some(ent) = self.entries.get_mut(&key) {
                                ent.p4_slot = Some(s4);
                                ent.p4_tick = now;
                                if ent.p3_slot.is_some() {
                                    self.lru_p3.remove(&(false, ent.p3_tick, key));
                                    self.lru_p3.insert((true, ent.p3_tick, key));
                                }
                            }
                            self.lru_p4.insert((now, key));
                            let l = key.layer_id as usize;
                            if l < self.layer_p4_counts.len() {
                                self.layer_p4_counts[l] += 1;
                            }
                            if cur_level == 3 {
                                self.telemetry.promotions_l3_to_l4 += 1;
                            }
                            self.telemetry.p4_misses += 1;
                            bytes_miss += self.delta_bytes;
                            self.telemetry.bytes_read_p4 += self.delta_bytes;
                            let loc = Pbp4SlotLoc::Pool(s4);
                            loads.push(Pbp4PlaneLoad {
                                key,
                                plane: Pbp4Plane::P4,
                                loc,
                            });
                            actual_level = 4;
                            loc
                        } else if matches!(self.mode, Pbp4PrecisionMode::FixedLevel(4)) {
                            self.telemetry.p4_misses += 1;
                            bytes_miss += self.delta_bytes;
                            self.telemetry.bytes_read_p4 += self.delta_bytes;
                            let loc = Pbp4SlotLoc::Scratch(scr_p4_next);
                            scr_p4_next += 1;
                            loads.push(Pbp4PlaneLoad {
                                key,
                                plane: Pbp4Plane::P4,
                                loc,
                            });
                            actual_level = 4;
                            loc
                        } else {
                            Pbp4SlotLoc::None
                        }
                    }
                } else {
                    self.telemetry.p4_misses += 1;
                    bytes_miss += self.delta_bytes;
                    self.telemetry.bytes_read_p4 += self.delta_bytes;
                    let loc = Pbp4SlotLoc::Scratch(scr_p4_next);
                    scr_p4_next += 1;
                    loads.push(Pbp4PlaneLoad {
                        key,
                        plane: Pbp4Plane::P4,
                        loc,
                    });
                    actual_level = 4;
                    loc
                }
            } else {
                Pbp4SlotLoc::None
            };

            match actual_level {
                2 => self.telemetry.dispatches_l2 += 1,
                3 => self.telemetry.dispatches_l3 += 1,
                _ => self.telemetry.dispatches_l4 += 1,
            }

            experts.push(Pbp4ResolvedExpert {
                key,
                level: actual_level,
                p2_loc,
                p3_loc,
                p4_loc,
            });
        }

        self.telemetry.recompute_effective_bpp();
        Pbp4LayerPlan {
            experts,
            loads,
            bytes_hit,
            bytes_miss,
            expert_hits,
            expert_misses,
        }
    }
}

/// Exact dynamic GPU/unified memory breakdown emitted by [`ContextMemoryBudgeter`] (Sommelier v9 P0.3).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ContextBudgetBreakdown {
    pub max_seq: usize,
    pub max_batch: usize,
    pub has_draft_gpu: bool,
    pub kv_cache_bytes: u64,
    pub deltanet_state_bytes: u64,
    pub scores_and_scratch_bytes: u64,
    pub draft_session_bytes: u64,
    pub total_session_bytes: u64,
    pub baseline_session_bytes: u64,
    pub reclaim_target_bytes: u64,
    pub base_slab_budget_bytes: u64,
    pub effective_slab_budget_bytes: u64,
    pub physically_reclaimed_bytes: u64,
    pub active_p2_cap: usize,
    pub active_p3_cap: usize,
    pub active_p4_cap: usize,
}

/// **Sommelier v9 P0.3 — Context-Aware Dynamic Memory Budgeter**.
///
/// Computes exact GPU session overhead (GQA KV caches, DeltaNet recurrent/conv + 1-snapshot replay
/// buffers, attention `scores_buf`, batch activation scratch, and co-resident speculative draft KV
/// cache) as sequence length scales (`512 -> 1K -> 4K -> 32K`) and deducts excess context growth
/// from the active expert slab pool so peak unified memory stays strictly inside physical RAM
/// (`swap_delta_mb == 0.0 MB`)!
pub struct ContextMemoryBudgeter;

impl ContextMemoryBudgeter {
    /// Default short-context reference length below which zero slab reclamation is triggered.
    pub const BASELINE_SHORT_SEQ: usize = 640;

    /// Computes exact per-session dynamic buffer bytes for `arch` at `(max_seq, max_batch)`.
    /// `draft_kv_bytes_per_tok`: exact `draft_layers * 2 * draft_kv_dim * 4` (or `0` if no draft).
    pub fn compute_session_overhead(
        arch: &SommelierArchConfig,
        max_seq: usize,
        max_batch: usize,
        has_draft_gpu: bool,
        draft_kv_bytes_per_tok: u64,
    ) -> (u64, u64, u64, u64, u64) {
        let mb = max_batch.max(1) as u64;
        let ms = max_seq.max(1) as u64;

        let n_full = (0..arch.n_layers)
            .filter(|&l| !arch.is_linear_attn_layer(l))
            .count() as u64;
        let n_lin = (arch.n_layers as u64).saturating_sub(n_full);

        // Full-attention KV caches (K + V, f32)
        let kv_cache_bytes = n_full * 2 * ms * (arch.kv_dim() as u64) * 4;

        // GatedDeltaNet persistent states + 1-snapshot speculative replay buffer (2x)
        let conv_per_layer = (arch.linear_conv_dim() as u64)
            * (arch.linear_conv_kernel_dim.saturating_sub(1) as u64)
            * 4;
        let rec_per_layer = (arch.linear_num_value_heads as u64)
            * (arch.linear_key_head_dim as u64)
            * (arch.linear_value_head_dim as u64)
            * 4;
        let deltanet_state_bytes = n_lin * 2 * (conv_per_layer + rec_per_layer);

        // Attention scores buffer + batch activation scratch
        let scores_bytes = mb * (arch.n_heads as u64) * ms * 4;
        let act_bytes = mb
            * ((arch.dim as u64) * 12
                + (arch.q_dim() as u64) * 4
                + (arch.kv_dim() as u64) * 4
                + (arch.moe_intermediate_size as u64) * 32)
            * 4;
        let scores_and_scratch_bytes = scores_bytes + act_bytes;

        // Co-resident speculative draft KV cache + scores + scratch (default Riesling ~24 KiB/tok)
        let draft_session_bytes = if has_draft_gpu {
            let per_tok = if draft_kv_bytes_per_tok > 0 {
                draft_kv_bytes_per_tok
            } else {
                // Conservative default for 0.5B draft (24L * 2 * 256 * 4 = 49,152 B/tok)
                49_152
            };
            per_tok * ms + 14 * ms * 4 + 16 * 1024 * 1024
        } else {
            0
        };

        let total =
            kv_cache_bytes + deltanet_state_bytes + scores_and_scratch_bytes + draft_session_bytes;
        (
            kv_cache_bytes,
            deltanet_state_bytes,
            scores_and_scratch_bytes,
            draft_session_bytes,
            total,
        )
    }

    /// Computes how many slab-pool bytes should be reclaimed for a turn with `max_seq` tokens.
    ///
    /// - For short contexts (`max_seq <= 512`), returns `reclaim_target_bytes = 0` (preserving
    ///   100% of short-context throughput and v8/v9 gate capacity!).
    /// - For longer contexts (`max_seq > 512`), computes the exact KV + scores + draft growth
    ///   over the short-context baseline with a `1.50x` Metal command/staging multiplier plus
    ///   a `128 MiB` unified-memory page-fault cushion so macOS stays strictly at `0.0 MB` swap!
    pub fn plan_budget(
        arch: &SommelierArchConfig,
        base_slab_budget_bytes: u64,
        max_seq: usize,
        max_batch: usize,
        has_draft_gpu: bool,
        draft_kv_bytes_per_tok: u64,
    ) -> ContextBudgetBreakdown {
        let (kv_b, dn_b, sc_b, dr_b, total_b) = Self::compute_session_overhead(
            arch,
            max_seq,
            max_batch,
            has_draft_gpu,
            draft_kv_bytes_per_tok,
        );
        let (_, _, _, _, base_sess_b) = Self::compute_session_overhead(
            arch,
            Self::BASELINE_SHORT_SEQ,
            max_batch,
            has_draft_gpu,
            draft_kv_bytes_per_tok,
        );

        let reclaim_target = if max_seq <= Self::BASELINE_SHORT_SEQ {
            0u64
        } else {
            let excess = total_b.saturating_sub(base_sess_b);
            let scaled = ((excess as f64) * 1.50).ceil() as u64;
            // Add 128 MiB unified-memory page-fault / prefill-staging cushion once context crosses 512t
            scaled.saturating_add(128 * 1024 * 1024)
        };

        // Never shrink below 2 experts per layer (minimum forward progress guarantee)
        let min_slab_bytes = (arch.n_layers.max(1) as u64) * 2 * arch.expert_pbp4_p2_bytes().max(1);
        let effective = base_slab_budget_bytes
            .saturating_sub(reclaim_target)
            .max(min_slab_bytes.min(base_slab_budget_bytes));

        ContextBudgetBreakdown {
            max_seq,
            max_batch,
            has_draft_gpu,
            kv_cache_bytes: kv_b,
            deltanet_state_bytes: dn_b,
            scores_and_scratch_bytes: sc_b,
            draft_session_bytes: dr_b,
            total_session_bytes: total_b,
            baseline_session_bytes: base_sess_b,
            reclaim_target_bytes: base_slab_budget_bytes.saturating_sub(effective),
            base_slab_budget_bytes,
            effective_slab_budget_bytes: effective,
            physically_reclaimed_bytes: 0,
            active_p2_cap: 0,
            active_p3_cap: 0,
            active_p4_cap: 0,
        }
    }

    /// Hierarchical precision-preserving slab shed planner for `PBP4` plane pools:
    /// sheds `P4` delta chunks FIRST (zero-I/O `P4 -> P3`), then `P3` delta chunks (zero-I/O `P3 -> P2`),
    /// and ONLY sheds `P2` base chunks if long context still exceeds the reclaimed budget!
    ///
    /// Returns `(keep_p2_chunks, keep_p3_chunks, keep_p4_chunks, reclaimed_bytes)`.
    pub fn plan_pbp4_chunk_shed(
        reclaim_target_bytes: u64,
        p2_chunk_bytes: &[u64],
        p3_chunk_bytes: &[u64],
        p4_chunk_bytes: &[u64],
    ) -> (usize, usize, usize, u64) {
        let mut keep_p2 = p2_chunk_bytes.len();
        let mut keep_p3 = p3_chunk_bytes.len();
        let mut keep_p4 = p4_chunk_bytes.len();
        let mut reclaimed = 0u64;

        // 1. Shed P4 chunks from tail first (instant zero-I/O P4 -> P3 demotion)
        while reclaimed < reclaim_target_bytes && keep_p4 > 0 {
            keep_p4 -= 1;
            reclaimed += p4_chunk_bytes[keep_p4];
        }
        // 2. Shed P3 chunks from tail next (instant zero-I/O P3 -> P2 demotion)
        while reclaimed < reclaim_target_bytes && keep_p3 > 0 {
            keep_p3 -= 1;
            reclaimed += p3_chunk_bytes[keep_p3];
        }
        // 3. Only shed P2 tail chunks if still needed (always keep >= 1 P2 chunk if any exist)
        while reclaimed < reclaim_target_bytes && keep_p2 > 1 {
            keep_p2 -= 1;
            reclaimed += p2_chunk_bytes[keep_p2];
        }

        (keep_p2, keep_p3, keep_p4, reclaimed)
    }
}

impl SommelierTelemetry {
    pub fn byte_hit_rate(&self) -> f64 {
        let tot = self.bytes_hit + self.bytes_miss;
        if tot == 0 {
            0.0
        } else {
            self.bytes_hit as f64 / tot as f64
        }
    }

    pub fn expert_hit_rate(&self) -> f64 {
        let tot = self.expert_hits + self.expert_misses;
        if tot == 0 {
            0.0
        } else {
            self.expert_hits as f64 / tot as f64
        }
    }

    pub fn ssd_reads_per_token(&self) -> f64 {
        if self.tokens_processed == 0 {
            0.0
        } else {
            self.ssd_reads_issued as f64 / self.tokens_processed as f64
        }
    }

    pub fn ssd_mb_per_token(&self) -> f64 {
        if self.tokens_processed == 0 {
            0.0
        } else {
            (self.ssd_bytes_read as f64 / (1024.0 * 1024.0)) / self.tokens_processed as f64
        }
    }

    pub fn prefetch_accuracy(&self) -> f64 {
        if self.prefetch_issued == 0 {
            0.0
        } else {
            self.prefetch_used as f64 / self.prefetch_issued as f64
        }
    }

    pub fn gpu_stall_ms_per_token(&self) -> f64 {
        if self.tokens_processed == 0 {
            0.0
        } else {
            (self.gpu_stall_ns as f64 / 1e6) / self.tokens_processed as f64
        }
    }

    pub fn predictor_overhead_ms_per_token(&self) -> f64 {
        if self.tokens_processed == 0 {
            0.0
        } else {
            (self.predictor_overhead_ns as f64 / 1e6) / self.tokens_processed as f64
        }
    }

    pub fn effective_tok_per_sec(&self) -> f64 {
        if self.total_wall_ns == 0 {
            0.0
        } else {
            (self.tokens_processed as f64) / (self.total_wall_ns as f64 / 1e9)
        }
    }
}

/// Asynchronous NVMe prefetch worker with contiguous read coalescing.
struct AsyncIoState {
    queue: VecDeque<Vec<ExpertKey>>,
    in_flight: HashSet<ExpertKey>,
    completed: HashMap<ExpertKey, Arc<ExpertSlab>>,
    ssd_reads_issued: u64,
    ssd_coalesced_batches: u64,
    ssd_experts_loaded: u64,
    ssd_bytes_read: u64,
    shutdown: bool,
}

/// Direct unified-memory destination for zero-copy NVMe `pread` straight into an `MTLBuffer` slot.
#[derive(Clone, Copy)]
pub struct RawSlabTarget {
    pub key: ExpertKey,
    pub ptr: *mut u8,
    pub len: usize,
}
// SAFETY: Callers guarantee disjoint byte ranges per target and that no Metal GPU command is in flight.
unsafe impl Send for RawSlabTarget {}
unsafe impl Sync for RawSlabTarget {}

/// Direct unified-memory destination for one `PBP4_G64` bit-plane (`P2`, `P3`, or `P4`).
#[derive(Clone, Copy)]
pub struct RawPbp4PlaneTarget {
    pub key: ExpertKey,
    pub plane: Pbp4Plane,
    pub ptr: *mut u8,
    pub len: usize,
}
// SAFETY: Callers guarantee disjoint byte ranges per target and that no Metal GPU command is in flight.
unsafe impl Send for RawPbp4PlaneTarget {}
unsafe impl Sync for RawPbp4PlaneTarget {}

pub struct AsyncExpertPager {
    file: Arc<File>,
    entries: Arc<HashMap<ExpertKey, ExpertIndexEntry>>,
    progressive_guard: Option<ProgressiveRangeGuard>,
    state: Arc<(Mutex<AsyncIoState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    verify_checksums: bool,
    /// Hard slab cap for in-flight + completed prefetches (`prefetch_budget`), preventing RAM blowup.
    max_prefetch_slabs: usize,
}

impl AsyncExpertPager {
    pub fn new(somm: &SommelierFile, verify_checksums: bool) -> Self {
        Self::with_prefetch_limit(somm, verify_checksums, 32)
    }

    pub fn with_prefetch_limit(
        somm: &SommelierFile,
        verify_checksums: bool,
        max_prefetch_slabs: usize,
    ) -> Self {
        let mut entries = HashMap::with_capacity(somm.header.expert_index.len());
        for e in &somm.header.expert_index {
            entries.insert(e.key(), e.clone());
        }
        let entries = Arc::new(entries);
        let file = somm.file.clone();
        let progressive_guard = somm.progressive_guard.clone();
        let state = Arc::new((
            Mutex::new(AsyncIoState {
                queue: VecDeque::new(),
                in_flight: HashSet::new(),
                completed: HashMap::new(),
                ssd_reads_issued: 0,
                ssd_coalesced_batches: 0,
                ssd_experts_loaded: 0,
                ssd_bytes_read: 0,
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let st_bg = state.clone();
        let file_bg = file.clone();
        let ent_bg = entries.clone();
        let guard_bg = progressive_guard.clone();
        let worker = thread::Builder::new()
            .name("sommelier-io".into())
            .spawn(move || {
                loop {
                    let batch = {
                        let (lock, cv) = &*st_bg;
                        let mut g = lock.lock().unwrap();
                        while g.queue.is_empty() && !g.shutdown {
                            g = cv.wait(g).unwrap();
                        }
                        if g.shutdown && g.queue.is_empty() {
                            break;
                        }
                        g.queue.pop_front().unwrap()
                    };

                    // Sort batch by physical disk offset and coalesce physically contiguous slabs!
                    let mut metas: Vec<ExpertIndexEntry> = batch
                        .iter()
                        .filter_map(|k| ent_bg.get(k).cloned())
                        .collect();
                    metas.sort_by_key(|m| m.file_offset);

                    let mut spans: Vec<(u64, usize, usize, usize)> = Vec::new();
                    let mut i = 0usize;
                    while i < metas.len() {
                        let start_off = metas[i].file_offset;
                        let mut end_off = start_off + metas[i].byte_len;
                        let mut j = i + 1;
                        while j < metas.len() {
                            let gap = metas[j].file_offset.saturating_sub(end_off);
                            let next_end = metas[j].file_offset + metas[j].byte_len;
                            if gap <= 65_536 && (next_end - start_off) <= 16 * 1024 * 1024 {
                                end_off = next_end;
                                j += 1;
                            } else {
                                break;
                            }
                        }
                        let span_len = (end_off - start_off) as usize;
                        let guard_ok = guard_bg
                            .as_ref()
                            .map(|g| g(start_off, span_len as u64).is_ok())
                            .unwrap_or(true);
                        if guard_ok {
                            spans.push((start_off, span_len, i, j));
                        }
                        i = j;
                    }

                    let mut loaded_slabs: Vec<(ExpertKey, Arc<ExpertSlab>)> =
                        Vec::with_capacity(metas.len());
                    let mut reads_delta = 0u64;
                    let mut coalesced_delta = 0u64;
                    let mut bytes_delta = 0u64;

                    let read_bg_span = |start_off: u64,
                                        span_len: usize,
                                        slice: &[ExpertIndexEntry]|
                     -> Option<(Vec<(ExpertKey, Arc<ExpertSlab>)>, u64, u64)> {
                        let mut span_buf = vec![0u8; span_len];
                        if read_exact_at_file(&file_bg, &mut span_buf, start_off).is_err() {
                            return None;
                        }
                        let coal = u64::from(slice.len() > 1);
                        if slice.len() == 1 {
                            let m = &slice[0];
                            let slab = Arc::new(ExpertSlab {
                                key: m.key(),
                                quant_tier: m.quant_tier,
                                gate_len: m.gate_len as usize,
                                up_len: m.up_len as usize,
                                down_len: m.down_len as usize,
                                data: span_buf,
                            });
                            return Some((vec![(m.key(), slab)], coal, span_len as u64));
                        }
                        let mut loc = Vec::with_capacity(slice.len());
                        for m in slice {
                            let rel = (m.file_offset - start_off) as usize;
                            let len = m.byte_len as usize;
                            let data = span_buf[rel..rel + len].to_vec();
                            let slab = Arc::new(ExpertSlab {
                                key: m.key(),
                                quant_tier: m.quant_tier,
                                gate_len: m.gate_len as usize,
                                up_len: m.up_len as usize,
                                down_len: m.down_len as usize,
                                data,
                            });
                            loc.push((m.key(), slab));
                        }
                        Some((loc, coal, span_len as u64))
                    };

                    if spans.len() <= 1 {
                        for &(start_off, span_len, si, sj) in &spans {
                            if let Some((loc, coal, b_len)) =
                                read_bg_span(start_off, span_len, &metas[si..sj])
                            {
                                reads_delta += 1;
                                coalesced_delta += coal;
                                bytes_delta += b_len;
                                loaded_slabs.extend(loc);
                            }
                        }
                    } else {
                        // Parallel QD=4 background NVMe prefetcher hidden behind Metal GPU compute!
                        let next_idx = AtomicUsize::new(0);
                        let workers = spans.len().min(4);
                        let outs: Vec<Mutex<Vec<(Vec<(ExpertKey, Arc<ExpertSlab>)>, u64, u64)>>> =
                            (0..workers).map(|_| Mutex::new(Vec::new())).collect();
                        let spans_ref = &spans;
                        let metas_ref = &metas;
                        let rfn = &read_bg_span;
                        thread::scope(|s| {
                            for wi in 0..workers {
                                let nr = &next_idx;
                                let dst = &outs[wi];
                                s.spawn(move || loop {
                                    let idx = nr.fetch_add(1, Ordering::Relaxed);
                                    if idx >= spans_ref.len() {
                                        break;
                                    }
                                    let (start_off, span_len, si, sj) = spans_ref[idx];
                                    if let Some(res) = rfn(start_off, span_len, &metas_ref[si..sj]) {
                                        dst.lock().unwrap().push(res);
                                    }
                                });
                            }
                        });
                        for o in outs {
                            for (loc, coal, b_len) in o.into_inner().unwrap() {
                                reads_delta += 1;
                                coalesced_delta += coal;
                                bytes_delta += b_len;
                                loaded_slabs.extend(loc);
                            }
                        }
                    }

                    let (lock, cv) = &*st_bg;
                    let mut g = lock.lock().unwrap();
                    g.ssd_reads_issued += reads_delta;
                    g.ssd_coalesced_batches += coalesced_delta;
                    g.ssd_experts_loaded += loaded_slabs.len() as u64;
                    g.ssd_bytes_read += bytes_delta;
                    for k in &batch {
                        g.in_flight.remove(k);
                    }
                    for (k, slab) in loaded_slabs {
                        g.completed.insert(k, slab);
                    }
                    cv.notify_all();
                }
            })
            .expect("spawn sommelier-io thread");

        Self {
            file,
            entries,
            progressive_guard,
            state,
            worker: Some(worker),
            verify_checksums,
            max_prefetch_slabs: max_prefetch_slabs.max(8),
        }
    }

    /// Enqueues a background prefetch batch (already deduplicated against in-flight/completed and
    /// strictly bounded by `max_prefetch_slabs` so prefetching can never exhaust system RAM).
    /// Returns the number of newly scheduled expert prefetches.
    pub fn enqueue_prefetch(&self, keys: &[ExpertKey]) -> u64 {
        let (lock, cv) = &*self.state;
        let mut g = lock.lock().unwrap();
        if g.queue.len() >= 4 || (g.in_flight.len() + g.completed.len()) >= self.max_prefetch_slabs {
            return 0;
        }
        let budget = self
            .max_prefetch_slabs
            .saturating_sub(g.in_flight.len() + g.completed.len());
        let mut to_fetch = Vec::new();
        for &k in keys {
            if to_fetch.len() >= budget {
                break;
            }
            if !g.in_flight.contains(&k) && !g.completed.contains_key(&k) {
                g.in_flight.insert(k);
                to_fetch.push(k);
            }
        }
        let n = to_fetch.len() as u64;
        if !to_fetch.is_empty() {
            g.queue.push_back(to_fetch);
            cv.notify_one();
        }
        n
    }

    /// Drains any completed background prefetches into the cache (non-blocking!).
    pub fn drain_completed(&self) -> Vec<(ExpertKey, Arc<ExpertSlab>)> {
        let (lock, _) = &*self.state;
        let mut g = lock.lock().unwrap();
        g.completed.drain().collect()
    }

    /// Synchronous demand load (blocks GPU if expert is neither cached nor completed; waits if already in-flight).
    /// Returns `(slab, was_already_in_flight, stall_ns, direct_bytes_read)`.
    pub fn demand_load_blocking(&self, key: ExpertKey) -> Result<(Arc<ExpertSlab>, bool, u64, u64)> {
        let t0 = Instant::now();
        {
            let (lock, cv) = &*self.state;
            let mut g = lock.lock().unwrap();
            if let Some(slab) = g.completed.remove(&key) {
                return Ok((slab, true, t0.elapsed().as_nanos() as u64, 0));
            }
            if g.in_flight.contains(&key) {
                while g.in_flight.contains(&key) && !g.completed.contains_key(&key) {
                    g = cv.wait(g).unwrap();
                }
                if let Some(slab) = g.completed.remove(&key) {
                    return Ok((slab, true, t0.elapsed().as_nanos() as u64, 0));
                }
            }
        }

        // Not in flight — synchronous direct `pread`
        let ent = self
            .entries
            .get(&key)
            .ok_or_else(|| anyhow!("unknown expert key {key:?}"))?;
        if let Some(ref g) = self.progressive_guard {
            g(ent.file_offset, ent.byte_len)?;
        }
        let mut data = vec![0u8; ent.byte_len as usize];
        read_exact_at_file(&self.file, &mut data, ent.file_offset)?;
        if self.verify_checksums && !ent.sha256_prefix.is_empty() {
            let mut h = Sha256::new();
            h.update(&data);
            let got = hex::encode(&h.finalize()[..8]);
            if got != ent.sha256_prefix {
                bail!("Sommelier checksum mismatch for {key:?}");
            }
        }
        let slab = Arc::new(ExpertSlab {
            key,
            quant_tier: ent.quant_tier,
            gate_len: ent.gate_len as usize,
            up_len: ent.up_len as usize,
            down_len: ent.down_len as usize,
            data,
        });
        let stall_ns = t0.elapsed().as_nanos() as u64;
        let bytes = ent.byte_len;
        {
            let (lock, _) = &*self.state;
            let mut g = lock.lock().unwrap();
            g.ssd_reads_issued += 1;
            g.ssd_experts_loaded += 1;
            g.ssd_bytes_read += bytes;
        }
        Ok((slab, false, stall_ns, bytes))
    }

    /// Synchronously fetches a batch of missed experts with contiguous coalescing (used when multiple
    /// experts in the SAME layer miss simultaneously!).
    /// Each tuple includes `was_prefetched: bool` (true if already completed or in-flight from async prefetch).
    pub fn demand_load_batch_coalesced(
        &self,
        keys: &[ExpertKey],
    ) -> Result<(Vec<(ExpertKey, Arc<ExpertSlab>, bool)>, u64)> {
        let t0 = Instant::now();
        let mut out = Vec::with_capacity(keys.len());
        let mut missing = Vec::new();

        // First collect any already-completed or in-flight prefetched slabs
        for &k in keys {
            let mut waited_slab = None;
            {
                let (lock, cv) = &*self.state;
                let mut g = lock.lock().unwrap();
                if let Some(s) = g.completed.remove(&k) {
                    waited_slab = Some(s);
                } else if g.in_flight.contains(&k) {
                    while g.in_flight.contains(&k) && !g.completed.contains_key(&k) {
                        g = cv.wait(g).unwrap();
                    }
                    waited_slab = g.completed.remove(&k);
                }
            }
            if let Some(s) = waited_slab {
                out.push((k, s, true));
            } else {
                missing.push(k);
            }
        }

        if !missing.is_empty() {
            let mut metas: Vec<ExpertIndexEntry> = missing
                .iter()
                .filter_map(|k| self.entries.get(k).cloned())
                .collect();
            metas.sort_by_key(|m| m.file_offset);

            // Group contiguous or near-contiguous slabs into coalesced spans
            let mut spans: Vec<(u64, usize, usize, usize)> = Vec::new();
            let mut i = 0usize;
            while i < metas.len() {
                let start_off = metas[i].file_offset;
                let mut end_off = start_off + metas[i].byte_len;
                let mut j = i + 1;
                while j < metas.len() {
                    let gap = metas[j].file_offset.saturating_sub(end_off);
                    let next_end = metas[j].file_offset + metas[j].byte_len;
                    if gap <= 65_536 && (next_end - start_off) <= 16 * 1024 * 1024 {
                        end_off = next_end;
                        j += 1;
                    } else {
                        break;
                    }
                }
                let span_len = (end_off - start_off) as usize;
                if let Some(ref g) = self.progressive_guard {
                    g(start_off, span_len as u64)?;
                }
                spans.push((start_off, span_len, i, j));
                i = j;
            }

            let nvme_qd = *SOMMELIER_NVME_QD.get_or_init(|| {
                std::env::var("SOMMELIER_NVME_QD")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(6)
                    .clamp(1, 16)
            });

            let mut reads_delta = spans.len() as u64;
            let mut coalesced_delta = 0u64;
            let mut bytes_delta = 0u64;
            let mut loaded_cnt = 0u64;
            for &(_, span_len, si, sj) in &spans {
                if sj - si > 1 {
                    coalesced_delta += 1;
                }
                bytes_delta += span_len as u64;
                loaded_cnt += (sj - si) as u64;
            }

            let read_one_span = |start_off: u64,
                                 span_len: usize,
                                 slice: &[ExpertIndexEntry]|
             -> Result<Vec<(ExpertKey, Arc<ExpertSlab>, bool)>> {
                let mut span_buf = vec![0u8; span_len];
                read_exact_at_file(&self.file, &mut span_buf, start_off)?;
                if slice.len() == 1 {
                    // Zero-copy move for single-slab spans (no redundant Vec clone!)
                    let m = &slice[0];
                    let slab = Arc::new(ExpertSlab {
                        key: m.key(),
                        quant_tier: m.quant_tier,
                        gate_len: m.gate_len as usize,
                        up_len: m.up_len as usize,
                        down_len: m.down_len as usize,
                        data: span_buf,
                    });
                    return Ok(vec![(m.key(), slab, false)]);
                }
                let mut local = Vec::with_capacity(slice.len());
                for m in slice {
                    let rel = (m.file_offset - start_off) as usize;
                    let len = m.byte_len as usize;
                    let data = span_buf[rel..rel + len].to_vec();
                    let slab = Arc::new(ExpertSlab {
                        key: m.key(),
                        quant_tier: m.quant_tier,
                        gate_len: m.gate_len as usize,
                        up_len: m.up_len as usize,
                        down_len: m.down_len as usize,
                        data,
                    });
                    local.push((m.key(), slab, false));
                }
                Ok(local)
            };

            if spans.len() <= 1 || nvme_qd <= 1 {
                for &(start_off, span_len, si, sj) in &spans {
                    let batch_res = read_one_span(start_off, span_len, &metas[si..sj])?;
                    out.extend(batch_res);
                }
            } else {
                // Parallel QD=6 NVMe pread via scoped worker pool (unlocks ~2x Apple NVMe F_NOCACHE BW!)
                let next_idx = AtomicUsize::new(0);
                let workers = spans.len().min(nvme_qd);
                let worker_outs: Vec<Mutex<Option<Result<Vec<(ExpertKey, Arc<ExpertSlab>, bool)>>>>> =
                    (0..workers).map(|_| Mutex::new(None)).collect();
                let spans_ref = &spans;
                let metas_ref = &metas;
                let read_fn = &read_one_span;

                thread::scope(|s| {
                    for wi in 0..workers {
                        let next_ref = &next_idx;
                        let dst_slot = &worker_outs[wi];
                        s.spawn(move || {
                            let mut acc = Vec::new();
                            let mut err: Option<anyhow::Error> = None;
                            loop {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= spans_ref.len() {
                                    break;
                                }
                                let (start_off, span_len, si, sj) = spans_ref[idx];
                                match read_fn(start_off, span_len, &metas_ref[si..sj]) {
                                    Ok(v) => acc.extend(v),
                                    Err(e) => {
                                        err = Some(e);
                                        break;
                                    }
                                }
                            }
                            *dst_slot.lock().unwrap() = Some(match err {
                                Some(e) => Err(e),
                                None => Ok(acc),
                            });
                        });
                    }
                });
                for slot in worker_outs {
                    let res = slot.into_inner().unwrap().unwrap()?;
                    out.extend(res);
                }
            }
            let _ = &mut reads_delta;
            let (lock, _) = &*self.state;
            let mut g = lock.lock().unwrap();
            g.ssd_reads_issued += reads_delta;
            g.ssd_coalesced_batches += coalesced_delta;
            g.ssd_experts_loaded += loaded_cnt;
            g.ssd_bytes_read += bytes_delta;
        }

        Ok((out, t0.elapsed().as_nanos() as u64))
    }

    pub fn entry_of(&self, key: ExpertKey) -> Option<&ExpertIndexEntry> {
        self.entries.get(&key)
    }

    /// Zero-copy parallel `QD=6` NVMe `pread` writing missed experts DIRECTLY into pre-allocated
    /// unified-memory `MTLBuffer` pointers (`targets`) with ZERO heap allocation, ZERO OS zero-fill,
    /// and ZERO `memcpy`! Coalesced multi-slab spans reuse a per-worker scratch buffer.
    pub fn demand_load_direct_into_targets(
        &self,
        targets: &[RawSlabTarget],
    ) -> Result<(usize, u64)> {
        let t0 = Instant::now();
        if targets.is_empty() {
            return Ok((0, 0));
        }
        let mut prefetched_used = 0usize;
        let mut missing: Vec<(ExpertIndexEntry, RawSlabTarget)> = Vec::with_capacity(targets.len());

        for &tgt in targets {
            let mut waited_slab = None;
            {
                let (lock, cv) = &*self.state;
                let mut g = lock.lock().unwrap();
                if let Some(s) = g.completed.remove(&tgt.key) {
                    waited_slab = Some(s);
                } else if g.in_flight.contains(&tgt.key) {
                    while g.in_flight.contains(&tgt.key) && !g.completed.contains_key(&tgt.key) {
                        g = cv.wait(g).unwrap();
                    }
                    waited_slab = g.completed.remove(&tgt.key);
                }
            }
            if let Some(s) = waited_slab {
                let n = s.data.len().min(tgt.len);
                unsafe {
                    std::ptr::copy_nonoverlapping(s.data.as_ptr(), tgt.ptr, n);
                }
                prefetched_used += 1;
            } else if let Some(m) = self.entries.get(&tgt.key) {
                missing.push((m.clone(), tgt));
            }
        }

        if !missing.is_empty() {
            missing.sort_by_key(|(m, _)| m.file_offset);

            let mut spans: Vec<(u64, usize, usize, usize)> = Vec::new();
            let mut i = 0usize;
            while i < missing.len() {
                let start_off = missing[i].0.file_offset;
                let mut end_off = start_off + missing[i].0.byte_len;
                let mut j = i + 1;
                while j < missing.len() {
                    let gap = missing[j].0.file_offset.saturating_sub(end_off);
                    let next_end = missing[j].0.file_offset + missing[j].0.byte_len;
                    if gap <= 65_536 && (next_end - start_off) <= 16 * 1024 * 1024 {
                        end_off = next_end;
                        j += 1;
                    } else {
                        break;
                    }
                }
                let span_len = (end_off - start_off) as usize;
                if let Some(ref g) = self.progressive_guard {
                    g(start_off, span_len as u64)?;
                }
                spans.push((start_off, span_len, i, j));
                i = j;
            }

            let nvme_qd = *SOMMELIER_NVME_QD.get_or_init(|| {
                std::env::var("SOMMELIER_NVME_QD")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(6)
                    .clamp(1, 16)
            });

            let mut reads_delta = spans.len() as u64;
            let mut coalesced_delta = 0u64;
            let mut bytes_delta = 0u64;
            let mut loaded_cnt = 0u64;
            for &(_, span_len, si, sj) in &spans {
                if sj - si > 1 {
                    coalesced_delta += 1;
                }
                bytes_delta += span_len as u64;
                loaded_cnt += (sj - si) as u64;
            }

            let read_one_span_direct = |start_off: u64,
                                        span_len: usize,
                                        slice: &[(ExpertIndexEntry, RawSlabTarget)],
                                        scratch: &mut Vec<u8>|
             -> Result<()> {
                if slice.len() == 1 {
                    let (ref m, tgt) = slice[0];
                    debug_assert_eq!(m.byte_len as usize, tgt.len);
                    // ZERO-COPY DIRECT DMA `pread` STRAIGHT INTO MTLBUFFER UNIFIED MEMORY!
                    let dst = unsafe { std::slice::from_raw_parts_mut(tgt.ptr, tgt.len) };
                    read_exact_at_file(&self.file, dst, start_off)?;
                    return Ok(());
                }
                if scratch.len() < span_len {
                    scratch.resize(span_len, 0);
                }
                let buf = &mut scratch[..span_len];
                read_exact_at_file(&self.file, buf, start_off)?;
                for (m, tgt) in slice {
                    let rel = (m.file_offset - start_off) as usize;
                    let len = (m.byte_len as usize).min(tgt.len);
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr().add(rel), tgt.ptr, len);
                    }
                }
                Ok(())
            };

            if spans.len() <= 1 || nvme_qd <= 1 {
                let mut scratch = Vec::new();
                for &(start_off, span_len, si, sj) in &spans {
                    read_one_span_direct(start_off, span_len, &missing[si..sj], &mut scratch)?;
                }
            } else {
                let next_idx = AtomicUsize::new(0);
                let workers = spans.len().min(nvme_qd);
                let worker_errs: Vec<Mutex<Option<anyhow::Error>>> =
                    (0..workers).map(|_| Mutex::new(None)).collect();
                let spans_ref = &spans;
                let missing_ref = &missing;
                let read_fn = &read_one_span_direct;

                thread::scope(|s| {
                    for wi in 0..workers {
                        let next_ref = &next_idx;
                        let err_slot = &worker_errs[wi];
                        s.spawn(move || {
                            let mut scratch = Vec::new();
                            loop {
                                let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                                if idx >= spans_ref.len() {
                                    break;
                                }
                                let (start_off, span_len, si, sj) = spans_ref[idx];
                                if let Err(e) =
                                    read_fn(start_off, span_len, &missing_ref[si..sj], &mut scratch)
                                {
                                    *err_slot.lock().unwrap() = Some(e);
                                    break;
                                }
                            }
                        });
                    }
                });
                for slot in worker_errs {
                    if let Some(e) = slot.into_inner().unwrap() {
                        return Err(e);
                    }
                }
            }
            let _ = &mut reads_delta;
            let (lock, _) = &*self.state;
            let mut g = lock.lock().unwrap();
            g.ssd_reads_issued += reads_delta;
            g.ssd_coalesced_batches += coalesced_delta;
            g.ssd_experts_loaded += loaded_cnt;
            g.ssd_bytes_read += bytes_delta;
        }

        Ok((prefetched_used, t0.elapsed().as_nanos() as u64))
    }

    /// Zero-copy parallel `QD=6..8` NVMe `pread` for Sommelier v9 `PBP4_G64` additive planes
    /// (`P2`, `P3`, or `P4`) writing directly into per-plane `MTLBuffer` slot pointers!
    ///
    /// Adjacent plane reads within the same progressive section automatically coalesce into a single
    /// sequential NVMe span. Returns `(total_bytes_read, elapsed_ns)`.
    pub fn demand_load_pbp4_planes_direct(
        &self,
        targets: &[RawPbp4PlaneTarget],
    ) -> Result<(u64, u64)> {
        let t0 = Instant::now();
        if targets.is_empty() {
            return Ok((0, 0));
        }

        let mut jobs: Vec<(u64, u64, RawPbp4PlaneTarget)> = Vec::with_capacity(targets.len());
        for &tgt in targets {
            let ent = self
                .entries
                .get(&tgt.key)
                .ok_or_else(|| anyhow!("missing PBP4 index entry for {:?}", tgt.key))?;
            let (off, len) = ent.plane_span(tgt.plane);
            if len == 0 {
                bail!(
                    "PBP4 plane {:?} has zero length for {:?}",
                    tgt.plane,
                    tgt.key
                );
            }
            jobs.push((off, len, tgt));
        }
        jobs.sort_by_key(|&(off, _, _)| off);

        let mut spans: Vec<(u64, usize, usize, usize)> = Vec::new();
        let mut i = 0usize;
        while i < jobs.len() {
            let start_off = jobs[i].0;
            let mut end_off = start_off + jobs[i].1;
            let mut j = i + 1;
            while j < jobs.len() {
                let gap = jobs[j].0.saturating_sub(end_off);
                let next_end = jobs[j].0 + jobs[j].1;
                if gap <= 65_536 && (next_end - start_off) <= 16 * 1024 * 1024 {
                    end_off = next_end;
                    j += 1;
                } else {
                    break;
                }
            }
            let span_len = (end_off - start_off) as usize;
            if let Some(ref g) = self.progressive_guard {
                g(start_off, span_len as u64)?;
            }
            spans.push((start_off, span_len, i, j));
            i = j;
        }

        let nvme_qd = *SOMMELIER_NVME_QD.get_or_init(|| {
            std::env::var("SOMMELIER_NVME_QD")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(8)
                .clamp(1, 16)
        });

        let reads_delta = spans.len() as u64;
        let mut coalesced_delta = 0u64;
        let mut bytes_delta = 0u64;
        let mut loaded_cnt = 0u64;
        for &(_, span_len, si, sj) in &spans {
            if sj - si > 1 {
                coalesced_delta += 1;
            }
            bytes_delta += span_len as u64;
            loaded_cnt += (sj - si) as u64;
        }

        let read_one_span = |start_off: u64,
                             span_len: usize,
                             slice: &[(u64, u64, RawPbp4PlaneTarget)],
                             scratch: &mut Vec<u8>|
         -> Result<()> {
            if slice.len() == 1 {
                let (_, len, tgt) = slice[0];
                let copy_len = (len as usize).min(tgt.len);
                let dst = unsafe { std::slice::from_raw_parts_mut(tgt.ptr, copy_len) };
                read_exact_at_file(&self.file, dst, start_off)?;
                return Ok(());
            }
            if scratch.len() < span_len {
                scratch.resize(span_len, 0);
            }
            let buf = &mut scratch[..span_len];
            read_exact_at_file(&self.file, buf, start_off)?;
            for &(off, len, tgt) in slice {
                let rel = (off - start_off) as usize;
                let copy_len = (len as usize).min(tgt.len);
                unsafe {
                    std::ptr::copy_nonoverlapping(buf.as_ptr().add(rel), tgt.ptr, copy_len);
                }
            }
            Ok(())
        };

        if spans.len() <= 1 || nvme_qd <= 1 {
            let mut scratch = Vec::new();
            for &(start_off, span_len, si, sj) in &spans {
                read_one_span(start_off, span_len, &jobs[si..sj], &mut scratch)?;
            }
        } else {
            let next_idx = AtomicUsize::new(0);
            let workers = spans.len().min(nvme_qd);
            let worker_errs: Vec<Mutex<Option<anyhow::Error>>> =
                (0..workers).map(|_| Mutex::new(None)).collect();
            let spans_ref = &spans;
            let jobs_ref = &jobs;
            let read_fn = &read_one_span;

            thread::scope(|s| {
                for wi in 0..workers {
                    let next_ref = &next_idx;
                    let err_slot = &worker_errs[wi];
                    s.spawn(move || {
                        let mut scratch = Vec::new();
                        loop {
                            let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                            if idx >= spans_ref.len() {
                                break;
                            }
                            let (start_off, span_len, si, sj) = spans_ref[idx];
                            if let Err(e) =
                                read_fn(start_off, span_len, &jobs_ref[si..sj], &mut scratch)
                            {
                                *err_slot.lock().unwrap() = Some(e);
                                break;
                            }
                        }
                    });
                }
            });
            for slot in worker_errs {
                if let Some(e) = slot.into_inner().unwrap() {
                    return Err(e);
                }
            }
        }

        let (lock, _) = &*self.state;
        let mut g = lock.lock().unwrap();
        g.ssd_reads_issued += reads_delta;
        g.ssd_coalesced_batches += coalesced_delta;
        g.ssd_experts_loaded += loaded_cnt;
        g.ssd_bytes_read += bytes_delta;

        Ok((bytes_delta, t0.elapsed().as_nanos() as u64))
    }

    pub fn io_counters(&self) -> (u64, u64, u64, u64) {
        let (lock, _) = &*self.state;
        let g = lock.lock().unwrap();
        (
            g.ssd_reads_issued,
            g.ssd_coalesced_batches,
            g.ssd_experts_loaded,
            g.ssd_bytes_read,
        )
    }
}

impl Drop for AsyncExpertPager {
    fn drop(&mut self) {
        let (lock, cv) = &*self.state;
        {
            let mut g = lock.lock().unwrap();
            g.shutdown = true;
            cv.notify_all();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

/// Chronological sync event keeping a bounded GPU slab pool strictly isomorphic to `SommelierSlabCache`.
#[derive(Clone)]
pub enum GpuSlabSyncEvent {
    Evict(ExpertKey),
    Upload(ExpertKey, Arc<ExpertSlab>),
}

/// Configurable NVMe queue depth for parallel `pread` (default 6; override with `SOMMELIER_NVME_QD`).
static SOMMELIER_NVME_QD: OnceLock<usize> = OnceLock::new();

struct CacheSlot {
    slab: Arc<ExpertSlab>,
    byte_len: u64,
    slot_units: usize,
    last_used_tick: u64,
    freq_score: f64,
    hit_count: u32,
    prefetched: bool,
    used_since_prefetch: bool,
}

/// Cache partitioning & reservation strategy for bounded expert slab pools.
/// All policies preserve 100% exact authoritative routing (zero model-quality modification!).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum CachePartitionStrategy {
    /// Classic global flat LRU across all layers.
    GlobalLru,
    /// Global Scan-Resistant Pinned-Hot (80% protected multi-hit / 20% streaming probation).
    PinnedHotStreaming,
    /// Uniform Per-Layer Reserved Capacity (`cap / n_layers` per layer, each with 75/25 pinned-hot
    /// + streaming) — prevents Layer `l+1` from evicting Layer `l`'s hot experts!
    PerLayerReserved { n_layers: usize },
    /// Adaptive Per-Layer Allocation: periodically shifts capacity toward layers with higher
    /// empirical expert reuse & active miss pressure while enforcing a minimum per-layer floor.
    AdaptivePerLayer { n_layers: usize },
    /// Shelf-Aware Reservations: per-layer reservations + per-layer EMA shelf affinity that
    /// shields resident experts in each layer's top `active_shelves` contiguous Cellar Shelves!
    ShelfAwareReserved {
        n_layers: usize,
        n_groups: usize,
        active_shelves: usize,
    },
}

impl Default for CachePartitionStrategy {
    fn default() -> Self {
        Self::GlobalLru
    }
}

impl CachePartitionStrategy {
    pub fn label(&self) -> String {
        match self {
            Self::GlobalLru => "global-lru".into(),
            Self::PinnedHotStreaming => "pinned-hot-streaming".into(),
            Self::PerLayerReserved { n_layers } => format!("per-layer-reserved(L={n_layers})"),
            Self::AdaptivePerLayer { n_layers } => format!("adaptive-per-layer(L={n_layers})"),
            Self::ShelfAwareReserved {
                n_layers,
                n_groups,
                active_shelves,
            } => format!("shelf-aware-reserved(L={n_layers},s={active_shelves}/{n_groups})"),
        }
    }
}

/// **Cache-Aware Speculative Length Controller** using a 3-cost online marginal model:
/// 1. Expected probability the `j`-th drafted token will be accepted (`P_accept(j)`).
/// 2. Additional cold expert SSD bytes required to verify token `j` (`delta_miss_bytes`).
/// 3. Useful resident expert bytes displaced when per-layer batch union exceeds streaming headroom
///    (`delta_evict_bytes`).
/// Stops extending the draft the instant marginal paging + displacement cost exceeds expected
/// latency benefit, or when predicted per-layer batch union would thrash the layer reservation!
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheAwareSpecController {
    pub n_layers: usize,
    pub top_k: usize,
    pub slab_mb: f64,
    pub capacity_experts: usize,
    pub hot_fraction: f64,
    pub ema_accept_rate: f64,
    pub ema_b1_ms: f64,
    pub ema_ssd_bw_mb_per_ms: f64,
    pub ema_union_growth_per_tok: f64,
    pub chosen_k_sum: u64,
    pub decisions: u64,
    pub cache_capped_stops: u64,
    pub cost_exceeded_stops: u64,
}

impl CacheAwareSpecController {
    pub fn new(
        n_layers: usize,
        top_k: usize,
        slab_bytes: u64,
        capacity_experts: usize,
        initial_b1_ms: f64,
    ) -> Self {
        Self {
            n_layers: n_layers.max(1),
            top_k: top_k.max(1),
            slab_mb: slab_bytes as f64 / (1024.0 * 1024.0),
            capacity_experts: capacity_experts.max(1),
            hot_fraction: 0.70,
            ema_accept_rate: 0.72,
            ema_b1_ms: initial_b1_ms.max(10.0),
            ema_ssd_bw_mb_per_ms: 2.2, // ~2.2 GiB/s effective NVMe F_NOCACHE throughput
            ema_union_growth_per_tok: (top_k as f64) * 0.55,
            chosen_k_sum: 0,
            decisions: 0,
            cache_capped_stops: 0,
            cost_exceeded_stops: 0,
        }
    }

    /// Chooses the optimal speculation length `k in 0..=k_max` before drafting, balancing
    /// expected acceptance benefit against marginal SSD fetch + hot-cache eviction cost!
    pub fn choose_k(&mut self, k_max: usize, observed_hit_rate: f64) -> usize {
        let layer_cap = (self.capacity_experts as f64 / self.n_layers as f64).max(1.0);
        let streaming_headroom = (layer_cap * (1.0 - self.hot_fraction)).max(2.0);
        let safe_union_ceiling = (layer_cap * 0.85).max(self.top_k as f64);
        let hit_r = observed_hit_rate.clamp(0.05, 0.98);
        let miss_r = 1.0 - hit_r;

        let mut best_k = 0usize;
        let mut pred_union = self.top_k as f64;
        for j in 1..=k_max {
            // Sublinear diminishing union growth as batch increases
            let delta_u = (self.ema_union_growth_per_tok / (1.0 + 0.12 * (j as f64 - 1.0))).max(0.5);
            let next_union = pred_union + delta_u;

            // Hard safety stop: never let batch union exceed per-layer reserved pool capacity!
            if next_union > safe_union_ceiling {
                self.cache_capped_stops += 1;
                break;
            }

            // Cost 1: Expected acceptance benefit of drafting token `j`
            let p_acc_j = self.ema_accept_rate.clamp(0.05, 0.98).powi(j as i32);
            let expected_benefit_ms = p_acc_j * self.ema_b1_ms;

            // Cost 2: Marginal cold expert bytes read from SSD for token `j`
            let delta_miss_mb = (self.n_layers as f64) * delta_u * miss_r * self.slab_mb;

            // Cost 3: Resident hot expert bytes displaced when union exceeds streaming headroom
            let prev_over = (pred_union - streaming_headroom).max(0.0);
            let next_over = (next_union - streaming_headroom).max(0.0);
            let displaced_per_layer = (next_over - prev_over).max(0.0);
            let delta_evict_mb =
                (self.n_layers as f64) * displaced_per_layer * hit_r * self.slab_mb * 1.5;

            let marginal_cost_ms =
                (delta_miss_mb + delta_evict_mb) / self.ema_ssd_bw_mb_per_ms.max(0.2);

            if expected_benefit_ms > marginal_cost_ms {
                best_k = j;
                pred_union = next_union;
            } else {
                self.cost_exceeded_stops += 1;
                break;
            }
        }
        self.decisions += 1;
        self.chosen_k_sum += best_k as u64;
        best_k
    }

    /// Updates online acceptance, union growth, and effective SSD bandwidth from the last cycle.
    pub fn observe_cycle(
        &mut self,
        draft_k: usize,
        accepted: usize,
        batch_unique_per_layer: f64,
        ssd_mb_cycle: f64,
        verify_ms: f64,
    ) {
        if draft_k > 0 {
            let obs_acc = (accepted as f64 / draft_k as f64).clamp(0.05, 0.99);
            self.ema_accept_rate = 0.65 * self.ema_accept_rate + 0.35 * obs_acc;
            let obs_growth = ((batch_unique_per_layer - self.top_k as f64) / draft_k as f64)
                .clamp(0.5, self.top_k as f64);
            self.ema_union_growth_per_tok =
                0.70 * self.ema_union_growth_per_tok + 0.30 * obs_growth;
        }
        if ssd_mb_cycle > 10.0 && verify_ms > 5.0 {
            let obs_bw = (ssd_mb_cycle / verify_ms).clamp(0.3, 8.0);
            self.ema_ssd_bw_mb_per_ms = 0.80 * self.ema_ssd_bw_mb_per_ms + 0.20 * obs_bw;
        }
    }

    pub fn mean_chosen_k(&self) -> f64 {
        if self.decisions == 0 {
            0.0
        } else {
            self.chosen_k_sum as f64 / self.decisions as f64
        }
    }
}

/// Bounded resident expert slab cache implementing Global LRU, LFU, Pinned-Hot + Streaming,
/// Per-Layer Reserved Capacity, Adaptive Per-Layer Allocation, Shelf-Aware Reservations,
/// Markov, Firewater-Predictor, and Oracle.
pub struct SommelierSlabCache {
    capacity_experts: usize,
    /// Total unified byte-budget capacity in half-slab units (`2 * capacity_experts`: `Q4_0=2`, `Q2_0=1`).
    capacity_units: usize,
    current_units: usize,
    policy: PagingPolicy,
    /// Active cache partition & reservation strategy.
    partition_strategy: CachePartitionStrategy,
    /// Scan-resistant Pinned-Hot (80% protected multi-hit working set / 20% probation FIFO-LRU)
    /// eviction mode eliminating the speculative batch Belady cliff!
    pinned_hot_2q: bool,
    /// Per-layer reservation state in half-slab units (`2 * q4_cap_l` — holds 2x as many Q2_0 slabs!)
    layer_cap_units: Vec<usize>,
    layer_units_used: Vec<usize>,
    /// Optional zero-compaction per-tier fixed-slot budgets `[Q4_slots, Q3_slots, Q2_slots]`.
    tier_slot_caps: Option<[usize; 3]>,
    tier_slots_used: [usize; 3],
    layer_tier_caps: Vec<[usize; 3]>,
    layer_tier_used: Vec<[usize; 3]>,
    layer_hits: Vec<u64>,
    layer_misses: Vec<u64>,
    adaptive_accesses: u64,
    /// Optional Shelf-Aware reservation metadata
    shelf_n_groups: usize,
    shelf_active_k: usize,
    shelf_n_experts_per_layer: usize,
    shelf_expert_groups: Option<Vec<Vec<u16>>>,
    layer_shelf_ema: Vec<Vec<f32>>,
    /// When true (GPU-resident pool), drops CPU `slab.data` bytes immediately after queuing GPU upload
    /// so Apple Silicon unified memory never stores two copies of the expert slab pool!
    gpu_only_slabs: bool,
    slots: HashMap<ExpertKey, CacheSlot>,
    tick: u64,
    current_bytes: u64,
    pub telemetry: SommelierTelemetry,
    /// Optional oracle future-access schedule: `next_use[key] -> sorted VecDeque of access ticks`.
    oracle_schedule: HashMap<ExpertKey, VecDeque<u64>>,
    oracle_cursor: u64,
    /// Chronological eviction & upload events so a GPU slab pool stays in 100% exact lockstep.
    /// ONLY populated when `track_gpu_sync == true` (prevents unbounded slab retention in CPU/trace mode!).
    track_gpu_sync: bool,
    pub pending_gpu_events: Vec<GpuSlabSyncEvent>,
}

impl SommelierSlabCache {
    pub fn new(
        capacity_experts: usize,
        policy: PagingPolicy,
        total_model_experts: usize,
        expert_bytes: u64,
        clustered_disk_layout: bool,
        direct_io_nocache: bool,
        workload: &str,
        resident_skeleton_bytes: u64,
        predictor_memory_bytes: u64,
    ) -> Self {
        let mut telemetry = SommelierTelemetry {
            policy: policy.label(),
            workload: workload.to_string(),
            clustered_disk_layout,
            direct_io_nocache,
            cache_capacity_experts: capacity_experts,
            cache_capacity_bytes: capacity_experts as u64 * expert_bytes,
            total_model_experts,
            resident_skeleton_bytes,
            predictor_memory_bytes,
            ..Default::default()
        };
        telemetry.peak_slab_cache_bytes = 0;
        let cap = capacity_experts.max(1);
        Self {
            capacity_experts: cap,
            capacity_units: cap * 10,
            current_units: 0,
            policy,
            partition_strategy: CachePartitionStrategy::GlobalLru,
            pinned_hot_2q: false,
            layer_cap_units: Vec::new(),
            layer_units_used: Vec::new(),
            tier_slot_caps: None,
            tier_slots_used: [0; 3],
            layer_tier_caps: Vec::new(),
            layer_tier_used: Vec::new(),
            layer_hits: Vec::new(),
            layer_misses: Vec::new(),
            adaptive_accesses: 0,
            shelf_n_groups: 0,
            shelf_active_k: 0,
            shelf_n_experts_per_layer: 0,
            shelf_expert_groups: None,
            layer_shelf_ema: Vec::new(),
            gpu_only_slabs: false,
            slots: HashMap::with_capacity(cap * 2 + 16),
            tick: 0,
            current_bytes: 0,
            telemetry,
            oracle_schedule: HashMap::new(),
            oracle_cursor: 0,
            track_gpu_sync: false,
            pending_gpu_events: Vec::new(),
        }
    }

    /// Configures a cache partitioning / reservation policy (`GlobalLru`, `PinnedHotStreaming`,
    /// `PerLayerReserved`, `AdaptivePerLayer`, or `ShelfAwareReserved`).
    pub fn set_partition_strategy(
        &mut self,
        strategy: CachePartitionStrategy,
        n_experts_per_layer: usize,
        expert_groups: Option<Vec<Vec<u16>>>,
    ) {
        self.partition_strategy = strategy.clone();
        self.shelf_n_experts_per_layer = n_experts_per_layer.max(1);
        self.shelf_expert_groups = expert_groups;
        match strategy {
            CachePartitionStrategy::GlobalLru => {
                self.pinned_hot_2q = false;
                self.layer_cap_units.clear();
                self.layer_units_used.clear();
            }
            CachePartitionStrategy::PinnedHotStreaming => {
                self.pinned_hot_2q = true;
                self.layer_cap_units.clear();
                self.layer_units_used.clear();
            }
            CachePartitionStrategy::PerLayerReserved { n_layers }
            | CachePartitionStrategy::AdaptivePerLayer { n_layers } => {
                let nl = n_layers.max(1);
                self.pinned_hot_2q = true;
                let base = self.capacity_experts / nl;
                let rem = self.capacity_experts % nl;
                self.layer_cap_units = (0..nl)
                    .map(|l| (base + usize::from(l < rem)).max(1) * 10)
                    .collect();
                self.layer_units_used = vec![0; nl];
                for (k, s) in &self.slots {
                    if (k.layer_id as usize) < nl {
                        self.layer_units_used[k.layer_id as usize] += s.slot_units;
                    }
                }
                self.layer_hits = vec![0; nl];
                self.layer_misses = vec![0; nl];
                self.adaptive_accesses = 0;
            }
            CachePartitionStrategy::ShelfAwareReserved {
                n_layers,
                n_groups,
                active_shelves,
            } => {
                let nl = n_layers.max(1);
                let ng = n_groups.max(2);
                self.pinned_hot_2q = true;
                let base = self.capacity_experts / nl;
                let rem = self.capacity_experts % nl;
                self.layer_cap_units = (0..nl)
                    .map(|l| (base + usize::from(l < rem)).max(1) * 10)
                    .collect();
                self.layer_units_used = vec![0; nl];
                for (k, s) in &self.slots {
                    if (k.layer_id as usize) < nl {
                        self.layer_units_used[k.layer_id as usize] += s.slot_units;
                    }
                }
                self.layer_hits = vec![0; nl];
                self.layer_misses = vec![0; nl];
                self.shelf_n_groups = ng;
                self.shelf_active_k = active_shelves.clamp(1, ng);
                self.layer_shelf_ema = vec![vec![1.0 / ng as f32; ng]; nl];
            }
        }
    }

    pub fn partition_strategy_label(&self) -> String {
        self.partition_strategy.label()
    }

    #[inline]
    fn tier_idx(t: ExpertQuantTier) -> usize {
        if t.is_q2() {
            2
        } else if t.is_q3() {
            1
        } else {
            0
        }
    }

    /// Enables **Zero-Compaction Per-Tier Fixed-Slot Partitioning** (`[Q4, Q3, Q2]` slot counts)
    /// so each tier evicts strictly within its own fixed-stride GPU slab pool (O(1) free-list,
    /// `0` chunk compactions, and hot `Q4` experts immune to cold `Q3`/`Q2` streaming bursts!).
    pub fn enable_tier_partitioned_slots(&mut self, caps: [usize; 3]) {
        self.tier_slot_caps = Some(caps);
        self.tier_slots_used = [0; 3];
        for s in self.slots.values() {
            self.tier_slots_used[Self::tier_idx(s.slab.quant_tier)] += 1;
        }
        let nl = self.layer_cap_units.len();
        if nl > 0 {
            let mut lcaps = vec![[0usize; 3]; nl];
            for ti in 0..3 {
                let base = caps[ti] / nl;
                let rem = caps[ti] % nl;
                for l in 0..nl {
                    lcaps[l][ti] = base + usize::from(l < rem);
                }
            }
            let mut lused = vec![[0usize; 3]; nl];
            for (k, s) in &self.slots {
                let l = k.layer_id as usize;
                if l < nl {
                    lused[l][Self::tier_idx(s.slab.quant_tier)] += 1;
                }
            }
            self.layer_tier_caps = lcaps;
            self.layer_tier_used = lused;
        }
    }

    /// Evicts a specific set of keys (e.g., residing in shed tail `MTLBuffer` chunks under
    /// Sommelier v9 P0.3 context-aware memory budgeting) and updates active tier slot caps cleanly.
    pub fn evict_keys_and_update_tier_caps(&mut self, keys: &[ExpertKey], new_caps: [usize; 3]) {
        for &k in keys {
            if let Some(removed) = self.slots.remove(&k) {
                let u = removed.slab.quant_tier.slot_units();
                self.current_units = self.current_units.saturating_sub(u);
                self.current_bytes = self
                    .current_bytes
                    .saturating_sub(removed.slab.byte_len() as u64);
                let l = k.layer_id as usize;
                if l < self.layer_units_used.len() {
                    self.layer_units_used[l] = self.layer_units_used[l].saturating_sub(u);
                }
            }
        }
        self.enable_tier_partitioned_slots(new_caps);
        self.pending_gpu_events.clear();
    }

    /// Reallocates per-layer reservations proportional to empirical reuse & active miss pressure.
    fn rebalance_adaptive_layer_caps(&mut self) {
        let nl = self.layer_cap_units.len();
        if nl <= 1 {
            return;
        }
        let min_floor_q4 = (self.capacity_experts / (nl * 2)).max(4).min(self.capacity_experts / nl);
        let pool_rem_q4 = self.capacity_experts.saturating_sub(min_floor_q4 * nl);
        let mut weights = Vec::with_capacity(nl);
        let mut w_sum = 0.0f64;
        for l in 0..nl {
            let h = self.layer_hits[l] as f64;
            let m = self.layer_misses[l] as f64;
            let tot = (h + m).max(1.0);
            let reuse = h / tot;
            let miss_r = m / tot;
            // Reward layers with genuine reuse AND ongoing miss pressure (high marginal cache value!)
            let w = 0.25 + 0.75 * (0.55 * reuse + 0.45 * (reuse * miss_r).sqrt());
            weights.push(w);
            w_sum += w;
        }
        let mut assigned = 0usize;
        let mut fracs: Vec<(usize, f64)> = Vec::with_capacity(nl);
        for l in 0..nl {
            let exact = if w_sum > 0.0 {
                (pool_rem_q4 as f64) * (weights[l] / w_sum)
            } else {
                0.0
            };
            let whole = exact.floor() as usize;
            self.layer_cap_units[l] = (min_floor_q4 + whole) * 10;
            assigned += whole;
            fracs.push((l, exact - whole as f64));
        }
        fracs.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(l, _) in fracs.iter().take(pool_rem_q4.saturating_sub(assigned)) {
            self.layer_cap_units[l] += 10;
        }
    }

    fn shelf_of(&self, key: ExpertKey) -> usize {
        let ng = self.shelf_n_groups.max(1);
        if let Some(ref groups) = self.shelf_expert_groups {
            if let Some(lg) = groups.get(key.layer_id as usize) {
                if let Some(&g) = lg.get(key.expert_id as usize) {
                    return (g as usize).min(ng - 1);
                }
            }
        }
        let gsz = (self.shelf_n_experts_per_layer + ng - 1) / ng;
        ((key.expert_id as usize) / gsz.max(1)).min(ng - 1)
    }

    fn layer_active_shelf_mask(&self, l: usize) -> Vec<bool> {
        let ng = self.shelf_n_groups.max(1);
        let mut mask = vec![false; ng];
        if let Some(ema) = self.layer_shelf_ema.get(l) {
            let mut rank: Vec<(usize, f32)> = ema.iter().copied().enumerate().collect();
            rank.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(g, _) in rank.iter().take(self.shelf_active_k.max(1)) {
                mask[g] = true;
            }
        }
        mask
    }

    /// Enables GPU slab-pool event tracking (must be paired with `drain_gpu_sync_events()` per layer).
    pub fn enable_gpu_sync_tracking(&mut self) {
        self.track_gpu_sync = true;
    }

    /// Enables GPU-only slab storage: releases CPU `Vec<u8>` slab payloads once queued for GPU
    /// upload, cutting unified RAM consumption in half on Apple Silicon!
    pub fn enable_gpu_only_slabs(&mut self) {
        self.track_gpu_sync = true;
        self.gpu_only_slabs = true;
    }

    /// Enables Scan-Resistant Pinned-Hot (80/20 2Q) eviction so speculative batch tail bursts
    /// (`B = 4..8`) evict from the 20% single-hit probation queue instead of thrashing the 80%
    /// hot multi-token expert working set!
    pub fn enable_pinned_hot_2q(&mut self) {
        self.pinned_hot_2q = true;
    }

    /// Level-1 Firewater task-level semantic preloader: warms the bounded resident cache with the
    /// predicted task working set BEFORE generation starts (overlapped with prompt prefill).
    /// Counts every loaded slab honestly in `ssd_bytes_read` / `prefetch_issued` telemetry!
    pub fn warm_load_working_set(
        &mut self,
        prior_experts: &[ExpertKey],
        pager: &AsyncExpertPager,
    ) -> Result<usize> {
        let max_warm = ((self.capacity_experts * 3) / 4).max(1).min(prior_experts.len());
        let to_load: Vec<ExpertKey> = prior_experts
            .iter()
            .copied()
            .filter(|k| !self.slots.contains_key(k))
            .take(max_warm)
            .collect();
        if to_load.is_empty() {
            return Ok(0);
        }
        let pinned = HashSet::new();
        let mut loaded_total = 0usize;
        for chunk in to_load.chunks(16) {
            self.telemetry.prefetch_issued += chunk.len() as u64;
            let (slabs, _io_ns) = pager.demand_load_batch_coalesced(chunk)?;
            for (k, slab, _) in slabs {
                self.telemetry.prefetch_completed_in_time += 1;
                self.insert_slab(k, slab, true, &pinned);
                loaded_total += 1;
            }
        }
        Ok(loaded_total)
    }

    /// Drains pending chronological GPU slab pool synchronization events.
    pub fn drain_gpu_sync_events(&mut self) -> Vec<GpuSlabSyncEvent> {
        std::mem::take(&mut self.pending_gpu_events)
    }

    /// Preloads exact future-use schedule for Belady's MIN (`PagingPolicy::Oracle`).
    pub fn set_oracle_trace(&mut self, trace: &WorkloadActivationTrace) {
        self.oracle_schedule.clear();
        let mut step = 0u64;
        for tok in &trace.tokens {
            for (l, exps) in tok.layer_experts.iter().enumerate() {
                for &e in exps {
                    self.oracle_schedule
                        .entry(ExpertKey::new(l, e as usize))
                        .or_default()
                        .push_back(step);
                    step += 1;
                }
            }
        }
        self.oracle_cursor = 0;
    }

    pub fn contains(&self, key: &ExpertKey) -> bool {
        self.slots.contains_key(key)
    }

    /// Absorbs completed async prefetches into the bounded slab cache.
    pub fn absorb_prefetches(&mut self, completed: Vec<(ExpertKey, Arc<ExpertSlab>)>, pinned: &HashSet<ExpertKey>) {
        for (k, slab) in completed {
            if self.slots.contains_key(&k) {
                continue;
            }
            self.telemetry.prefetch_completed_in_time += 1;
            self.insert_slab(k, slab, true, pinned);
        }
    }

    fn insert_slab(
        &mut self,
        key: ExpertKey,
        slab: Arc<ExpertSlab>,
        prefetched: bool,
        pinned: &HashSet<ExpertKey>,
    ) -> bool {
        if self.slots.contains_key(&key) {
            return true;
        }
        let slab_units = slab.quant_tier.slot_units();
        let ti = Self::tier_idx(slab.quant_tier);
        let target_layer = key.layer_id as usize;
        let has_layer_res =
            !self.layer_cap_units.is_empty() && target_layer < self.layer_cap_units.len();

        // 0. Zero-compaction per-tier fixed-slot enforcement (evicts strictly same tier!)
        if let Some(tcaps) = self.tier_slot_caps {
            if tcaps[ti] == 0 {
                return false;
            }
            if has_layer_res && target_layer < self.layer_tier_caps.len() {
                if self.layer_tier_caps[target_layer][ti] == 0 {
                    return false;
                }
                while self.layer_tier_used[target_layer][ti] + 1
                    > self.layer_tier_caps[target_layer][ti]
                {
                    if !self.evict_one_from_layer_opt_tier(target_layer, Some(ti), pinned) {
                        return false;
                    }
                }
            }
            while self.tier_slots_used[ti] + 1 > tcaps[ti] {
                let evicted = if has_layer_res && target_layer < self.layer_tier_caps.len() {
                    self.evict_one_from_layer_opt_tier(target_layer, Some(ti), pinned)
                } else {
                    self.evict_one_opt_tier(Some(ti), pinned)
                };
                if !evicted {
                    return false;
                }
            }
        } else {
            // 1. Enforce strict per-layer reservation first so Layer `l` evicts ONLY inside Layer `l`!
            if has_layer_res {
                while self.layer_units_used[target_layer] + slab_units
                    > self.layer_cap_units[target_layer]
                {
                    if !self.evict_one_from_layer_opt_tier(target_layer, None, pinned) {
                        // Never allow Layer `l` to steal capacity from layers `l+1, l+2, ...`!
                        return false;
                    }
                }
            }
            // 2. Enforce strict global GPU slab pool ceiling (`current_units + slab_units <= capacity_units`)
            while self.current_units + slab_units > self.capacity_units {
                let mut evicted = false;
                if has_layer_res {
                    // First reclaim surplus ONLY from over-budget layers (e.g. after adaptive rebalance)
                    let over_layer = (0..self.layer_cap_units.len())
                        .filter(|&l| self.layer_units_used[l] > self.layer_cap_units[l])
                        .max_by_key(|&l| self.layer_units_used[l] - self.layer_cap_units[l]);
                    if let Some(ol) = over_layer {
                        evicted = self.evict_one_from_layer_opt_tier(ol, None, pinned);
                    }
                    if !evicted {
                        evicted = self.evict_one_from_layer_opt_tier(target_layer, None, pinned);
                    }
                    if !evicted {
                        // Strict layer isolation: refuse cross-layer eviction!
                        return false;
                    }
                } else if !self.evict_one_opt_tier(None, pinned) {
                    return false;
                }
            }
        }
        let sz = slab.byte_len() as u64;
        self.tick += 1;
        self.current_bytes += sz;
        self.current_units += slab_units;
        self.tier_slots_used[ti] += 1;
        if self.current_bytes > self.telemetry.peak_slab_cache_bytes {
            self.telemetry.peak_slab_cache_bytes = self.current_bytes;
        }
        if self.track_gpu_sync {
            self.pending_gpu_events
                .push(GpuSlabSyncEvent::Upload(key, slab.clone()));
        }
        let stored_slab = if self.gpu_only_slabs {
            Arc::new(ExpertSlab {
                key: slab.key,
                quant_tier: slab.quant_tier,
                gate_len: slab.gate_len,
                up_len: slab.up_len,
                down_len: slab.down_len,
                data: Vec::new(),
            })
        } else {
            slab
        };
        if self
            .slots
            .insert(
                key,
                CacheSlot {
                    slab: stored_slab,
                    byte_len: sz,
                    slot_units: slab_units,
                    last_used_tick: self.tick,
                    freq_score: if prefetched { 1.5 } else { 1.0 },
                    hit_count: 1,
                    prefetched,
                    used_since_prefetch: false,
                },
            )
            .is_none()
        {
            if has_layer_res {
                self.layer_units_used[target_layer] += slab_units;
            }
            if target_layer < self.layer_tier_used.len() {
                self.layer_tier_used[target_layer][ti] += 1;
            }
        }
        true
    }

    fn remove_victim(&mut self, vk: ExpertKey) -> bool {
        if let Some(removed) = self.slots.remove(&vk) {
            let l = vk.layer_id as usize;
            let ti = Self::tier_idx(removed.slab.quant_tier);
            self.tier_slots_used[ti] = self.tier_slots_used[ti].saturating_sub(1);
            if l < self.layer_units_used.len() {
                self.layer_units_used[l] =
                    self.layer_units_used[l].saturating_sub(removed.slot_units);
            }
            if l < self.layer_tier_used.len() {
                self.layer_tier_used[l][ti] = self.layer_tier_used[l][ti].saturating_sub(1);
            }
            self.current_units = self.current_units.saturating_sub(removed.slot_units);
            if self.track_gpu_sync {
                self.pending_gpu_events.push(GpuSlabSyncEvent::Evict(vk));
            }
            let sz = removed.byte_len;
            self.current_bytes = self.current_bytes.saturating_sub(sz);
            if removed.prefetched && !removed.used_since_prefetch {
                self.telemetry.prefetch_wasted_reads += 1;
                self.telemetry.prefetch_wasted_bytes += sz;
            }
            return true;
        }
        false
    }

    /// Evicts one non-pinned expert strictly from `layer`'s own reserved partition (and optionally
    /// strictly matching `tier_filter`) using per-layer 75/25 Pinned-Hot + Streaming LRU.
    fn evict_one_from_layer_opt_tier(
        &mut self,
        layer: usize,
        tier_filter: Option<usize>,
        pinned: &HashSet<ExpertKey>,
    ) -> bool {
        let tier_ok = |s: &CacheSlot| {
            tier_filter.map_or(true, |tf| Self::tier_idx(s.slab.quant_tier) == tf)
        };
        let cap_u = if let Some(tf) = tier_filter {
            let unit_sz = match tf { 2 => 5, 1 => 7, _ => 10 };
            self.layer_tier_caps
                .get(layer)
                .map(|c| c[tf] * unit_sz)
                .unwrap_or(10)
                .max(unit_sz)
        } else {
            self.layer_cap_units.get(layer).copied().unwrap_or(10).max(10)
        };
        let hot_limit_u = ((cap_u * 3) / 4).max(10);
        let hot_units: usize = self
            .slots
            .iter()
            .filter(|(k, s)| k.layer_id as usize == layer && tier_ok(s) && s.hit_count >= 2)
            .map(|(_, s)| s.slot_units)
            .sum();

        let use_shelf = matches!(
            self.partition_strategy,
            CachePartitionStrategy::ShelfAwareReserved { .. }
        );
        let shelf_mask = if use_shelf {
            Some(self.layer_active_shelf_mask(layer))
        } else {
            None
        };

        // 1. In Shelf-Aware mode: first evict cold single-hit OUT-OF-SHELF streaming slabs!
        if let Some(ref sm) = shelf_mask {
            let out_prob = self
                .slots
                .iter()
                .filter(|(k, s)| {
                    k.layer_id as usize == layer
                        && tier_ok(s)
                        && !pinned.contains(k)
                        && s.hit_count <= 1
                        && !sm[self.shelf_of(**k)]
                })
                .min_by_key(|(_, s)| s.last_used_tick)
                .map(|(&k, _)| k);
            if let Some(vk) = out_prob {
                return self.remove_victim(vk);
            }
            let out_any = self
                .slots
                .iter()
                .filter(|(k, s)| {
                    k.layer_id as usize == layer
                        && tier_ok(s)
                        && !pinned.contains(k)
                        && !sm[self.shelf_of(**k)]
                })
                .min_by(|(_, a), (_, b)| {
                    a.hit_count
                        .cmp(&b.hit_count)
                        .then_with(|| a.last_used_tick.cmp(&b.last_used_tick))
                })
                .map(|(&k, _)| k);
            if let Some(vk) = out_any {
                return self.remove_victim(vk);
            }
        }

        // 2. Per-layer 75/25 Pinned-Hot + Streaming probation eviction
        let prob_victim = if hot_units <= hot_limit_u {
            self.slots
                .iter()
                .filter(|(k, s)| {
                    k.layer_id as usize == layer
                        && tier_ok(s)
                        && !pinned.contains(k)
                        && s.hit_count <= 1
                })
                .min_by_key(|(_, s)| {
                    let bonus = if s.prefetched && !s.used_since_prefetch { 16 } else { 0 };
                    s.last_used_tick.saturating_add(bonus)
                })
                .map(|(&k, _)| k)
        } else {
            None
        };

        let victim = prob_victim.or_else(|| {
            self.slots
                .iter()
                .filter(|(k, s)| k.layer_id as usize == layer && tier_ok(s) && !pinned.contains(k))
                .min_by(|(_, a), (_, b)| {
                    a.hit_count
                        .cmp(&b.hit_count)
                        .then_with(|| a.last_used_tick.cmp(&b.last_used_tick))
                })
                .map(|(&k, _)| k)
        });
        if let Some(vk) = victim {
            return self.remove_victim(vk);
        }
        false
    }

    fn evict_one_opt_tier(&mut self, tier_filter: Option<usize>, pinned: &HashSet<ExpertKey>) -> bool {
        let tier_ok = |s: &CacheSlot| {
            tier_filter.map_or(true, |tf| Self::tier_idx(s.slab.quant_tier) == tf)
        };
        // Periodic LFU aging every 4096 ticks so stale historical bursts decay gracefully
        if matches!(
            self.policy,
            PagingPolicy::Lfu
                | PagingPolicy::MarkovTransition { .. }
                | PagingPolicy::FirewaterPredictor { .. }
                | PagingPolicy::FirewaterThreeLevel { .. }
        ) && self.tick % 4096 == 0
        {
            for slot in self.slots.values_mut() {
                slot.freq_score *= 0.85;
            }
        }

        let victim = if self.pinned_hot_2q && !matches!(self.policy, PagingPolicy::Oracle { .. }) {
            let hot_limit_u = ((self.capacity_units * 4) / 5).max(10);
            let hot_units: usize = self
                .slots
                .values()
                .filter(|s| tier_ok(s) && s.hit_count >= 2)
                .map(|s| s.slot_units)
                .sum();
            let evict_from_probation = hot_units <= hot_limit_u;
            let prob_victim = if evict_from_probation {
                self.slots
                    .iter()
                    .filter(|(k, s)| tier_ok(s) && !pinned.contains(k) && s.hit_count <= 1)
                    .min_by_key(|(_, s)| {
                        let bonus = if s.prefetched && !s.used_since_prefetch { 16 } else { 0 };
                        s.last_used_tick.saturating_add(bonus)
                    })
                    .map(|(&k, _)| k)
            } else {
                None
            };
            prob_victim.or_else(|| {
                self.slots
                    .iter()
                    .filter(|(k, s)| tier_ok(s) && !pinned.contains(k))
                    .min_by(|(_, a), (_, b)| {
                        a.hit_count
                            .cmp(&b.hit_count)
                            .then_with(|| a.last_used_tick.cmp(&b.last_used_tick))
                    })
                    .map(|(&k, _)| k)
            })
        } else {
            match &self.policy {
                PagingPolicy::Lru
                | PagingPolicy::MarkovTransition { .. }
                | PagingPolicy::FirewaterPredictor { .. }
                | PagingPolicy::FirewaterThreeLevel { .. } => self
                    .slots
                    .iter()
                    .filter(|(k, s)| tier_ok(s) && !pinned.contains(k))
                    .min_by_key(|(_, s)| {
                        let bonus = if s.prefetched && !s.used_since_prefetch { 16 } else { 0 };
                        s.last_used_tick.saturating_add(bonus)
                    })
                    .map(|(&k, _)| k),
                PagingPolicy::Lfu => self
                    .slots
                    .iter()
                    .filter(|(k, s)| tier_ok(s) && !pinned.contains(k))
                    .min_by(|(_, a), (_, b)| {
                        a.freq_score
                            .total_cmp(&b.freq_score)
                            .then_with(|| a.last_used_tick.cmp(&b.last_used_tick))
                    })
                    .map(|(&k, _)| k),
                PagingPolicy::Oracle { .. } => {
                    let cur = self.oracle_cursor;
                    self.slots
                        .iter()
                        .filter(|(k, s)| tier_ok(s) && !pinned.contains(k))
                        .max_by_key(|(k, _)| {
                            self.oracle_schedule
                                .get(k)
                                .and_then(|q| q.iter().find(|&&t| t >= cur).copied())
                                .unwrap_or(u64::MAX)
                        })
                        .map(|(&k, _)| k)
                }
            }
        };

        if let Some(vk) = victim {
            return self.remove_victim(vk);
        }
        false
    }

    /// Plans cache admissions & evictions BEFORE disk I/O so Apple Silicon zero-copy `pread`
    /// can write directly into pre-reserved `MTLBuffer` unified-memory slots (ZERO heap alloc,
    /// ZERO memcpy!). Returns `(admitted_to_pool, bypass_to_scratch)` as `(key, tier, byte_len)`.
    pub fn reserve_layer_experts_direct(
        &mut self,
        keys_with_priority: &[(ExpertKey, usize)],
        pager: &AsyncExpertPager,
    ) -> (
        Vec<(ExpertKey, ExpertQuantTier, usize)>,
        Vec<(ExpertKey, ExpertQuantTier, usize)>,
    ) {
        let req_set: HashSet<ExpertKey> = keys_with_priority.iter().map(|&(k, _)| k).collect();
        self.absorb_prefetches(pager.drain_completed(), &req_set);

        let mut resident_pinned: HashSet<ExpertKey> = HashSet::with_capacity(keys_with_priority.len());
        let mut resident_units = 0usize;
        let mut missing_keys: Vec<(ExpertKey, usize, ExpertQuantTier, usize)> = Vec::new();

        for &(k, prio) in keys_with_priority {
            if let Some(slot) = self.slots.get(&k) {
                if resident_pinned.insert(k) {
                    resident_units += slot.slot_units;
                }
            } else if let Some(meta) = pager.entry_of(k) {
                missing_keys.push((k, prio, meta.quant_tier, meta.byte_len as usize));
            }
        }

        let missing_set: HashSet<ExpertKey> = missing_keys.iter().map(|&(k, _, _, _)| k).collect();
        let mut admitted: Vec<(ExpertKey, ExpertQuantTier, usize)> = Vec::new();
        let mut bypass: Vec<(ExpertKey, ExpertQuantTier, usize)> = Vec::new();

        if !missing_keys.is_empty() {
            missing_keys.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.slot_units().cmp(&a.2.slot_units()))
            });

            let first_layer = keys_with_priority.first().map(|&(k, _)| k.layer_id as usize);
            let same_layer = first_layer.is_some()
                && keys_with_priority
                    .iter()
                    .all(|&(k, _)| k.layer_id as usize == first_layer.unwrap());
            let has_layer_res = same_layer
                && !self.layer_cap_units.is_empty()
                && first_layer.unwrap() < self.layer_cap_units.len();

            let budget_units = if has_layer_res {
                self.layer_cap_units[first_layer.unwrap()].min(self.capacity_units)
            } else {
                self.capacity_units
            };
            let mut admit_units_left = budget_units.saturating_sub(resident_units);

            for (k, _prio, tier, byte_len) in missing_keys {
                let sz = byte_len as u64;
                self.telemetry.expert_misses += 1;
                self.telemetry.bytes_miss += sz;
                let u = tier.slot_units();
                let placeholder = Arc::new(ExpertSlab {
                    key: k,
                    quant_tier: tier,
                    gate_len: byte_len / 3,
                    up_len: byte_len / 3,
                    down_len: byte_len / 3,
                    data: Vec::new(),
                });
                let prev_track = self.track_gpu_sync;
                let ev_before = self.pending_gpu_events.len();
                let inserted =
                    u <= admit_units_left && self.insert_slab(k, placeholder, false, &resident_pinned);
                if inserted {
                    if prev_track && self.pending_gpu_events.len() > ev_before {
                        if matches!(self.pending_gpu_events.last(), Some(GpuSlabSyncEvent::Upload(uk, _)) if *uk == k) {
                            self.pending_gpu_events.pop();
                        }
                    }
                    if let Some(slot) = self.slots.get_mut(&k) {
                        self.current_bytes += sz;
                        slot.byte_len = sz;
                        if self.current_bytes > self.telemetry.peak_slab_cache_bytes {
                            self.telemetry.peak_slab_cache_bytes = self.current_bytes;
                        }
                    }
                    resident_pinned.insert(k);
                    admit_units_left -= u;
                    admitted.push((k, tier, byte_len));
                } else {
                    self.telemetry.scratch_bypass_experts += 1;
                    bypass.push((k, tier, byte_len));
                }
            }
        }

        let use_shelf = matches!(
            self.partition_strategy,
            CachePartitionStrategy::ShelfAwareReserved { .. }
        );
        for &(k, _) in keys_with_priority {
            if let Some(q) = self.oracle_schedule.get_mut(&k) {
                while q.front().is_some_and(|&t| t <= self.oracle_cursor) {
                    q.pop_front();
                }
            }
            self.oracle_cursor += 1;
            let li = k.layer_id as usize;
            let is_miss = missing_set.contains(&k);
            if li < self.layer_hits.len() {
                if is_miss {
                    self.layer_misses[li] += 1;
                } else {
                    self.layer_hits[li] += 1;
                }
            }
            if use_shelf && li < self.layer_shelf_ema.len() {
                let g = self.shelf_of(k);
                let ema = &mut self.layer_shelf_ema[li];
                for (gi, v) in ema.iter_mut().enumerate() {
                    *v = 0.96 * *v + if gi == g { 0.04 } else { 0.0 };
                }
            }

            if let Some(slot) = self.slots.get_mut(&k) {
                self.tick += 1;
                slot.last_used_tick = self.tick;
                slot.freq_score += 1.0;
                if !is_miss {
                    slot.hit_count = slot.hit_count.saturating_add(1);
                    self.telemetry.expert_hits += 1;
                    self.telemetry.bytes_hit += slot.byte_len;
                    if slot.prefetched && !slot.used_since_prefetch {
                        slot.used_since_prefetch = true;
                        self.telemetry.prefetch_used += 1;
                    }
                }
            }
        }
        if matches!(
            self.partition_strategy,
            CachePartitionStrategy::AdaptivePerLayer { .. }
        ) {
            self.adaptive_accesses += keys_with_priority.len() as u64;
            if self.adaptive_accesses >= 512 {
                self.adaptive_accesses = 0;
                self.rebalance_adaptive_layer_caps();
            }
        }
        (admitted, bypass)
    }

    /// Resolves all authoritative top-K experts needed for the current layer with **Zero-Overflow
    /// Layer-Isolated Scratch-Stream Bypass**:
    /// - Prioritizes already-resident slabs and multi-token batch-shared misses for cache admission.
    /// - Any overflow misses beyond `layer_cap_units[l]` (e.g. `k=8..16` speculative verify bursts)
    ///   strictly bypass `insert_slab` and are returned in `ephemeral` to execute straight from GPU
    ///   scratch memory — eliminating cross-layer cache eviction into layers `l+1, l+2, ...`!
    pub fn fetch_layer_experts_with_bypass(
        &mut self,
        keys_with_priority: &[(ExpertKey, usize)],
        pager: &AsyncExpertPager,
    ) -> Result<Vec<(ExpertKey, Arc<ExpertSlab>)>> {
        let req_set: HashSet<ExpertKey> = keys_with_priority.iter().map(|&(k, _)| k).collect();
        self.absorb_prefetches(pager.drain_completed(), &req_set);

        let mut resident_pinned: HashSet<ExpertKey> = HashSet::with_capacity(keys_with_priority.len());
        let mut resident_units = 0usize;
        let mut missing_keys = Vec::new();
        let mut prio_map: HashMap<ExpertKey, usize> = HashMap::with_capacity(keys_with_priority.len());

        for &(k, prio) in keys_with_priority {
            prio_map.insert(k, prio);
            if let Some(slot) = self.slots.get(&k) {
                if resident_pinned.insert(k) {
                    resident_units += slot.slot_units;
                }
            } else {
                missing_keys.push(k);
            }
        }

        let missing_set: HashSet<ExpertKey> = missing_keys.iter().copied().collect();
        let mut ephemeral: Vec<(ExpertKey, Arc<ExpertSlab>)> = Vec::new();

        if !missing_keys.is_empty() {
            let (mut loaded, stall_ns) = pager.demand_load_batch_coalesced(&missing_keys)?;
            self.telemetry.gpu_stall_ns += stall_ns;

            // Prioritize multi-token shared misses (and Q4 hot core) for cache admission;
            // cold 1-token tail overflow misses stream through ephemeral scratch!
            loaded.sort_by(|a, b| {
                let pa = prio_map.get(&a.0).copied().unwrap_or(1);
                let pb = prio_map.get(&b.0).copied().unwrap_or(1);
                let qa = a.1.quant_tier.slot_units();
                let qb = b.1.quant_tier.slot_units();
                pb.cmp(&pa).then_with(|| qb.cmp(&qa))
            });

            let first_layer = keys_with_priority.first().map(|&(k, _)| k.layer_id as usize);
            let same_layer = first_layer.is_some()
                && keys_with_priority
                    .iter()
                    .all(|&(k, _)| k.layer_id as usize == first_layer.unwrap());
            let has_layer_res = same_layer
                && !self.layer_cap_units.is_empty()
                && first_layer.unwrap() < self.layer_cap_units.len();

            let budget_units = if has_layer_res {
                self.layer_cap_units[first_layer.unwrap()].min(self.capacity_units)
            } else {
                self.capacity_units
            };
            let mut admit_units_left = budget_units.saturating_sub(resident_units);

            for (k, slab, from_prefetch) in loaded {
                let sz = slab.byte_len() as u64;
                if from_prefetch {
                    self.telemetry.prefetch_used += 1;
                }
                self.telemetry.expert_misses += 1;
                self.telemetry.bytes_miss += sz;
                let u = slab.quant_tier.slot_units();
                if u <= admit_units_left && self.insert_slab(k, slab.clone(), false, &resident_pinned) {
                    resident_pinned.insert(k);
                    admit_units_left -= u;
                } else {
                    self.telemetry.scratch_bypass_experts += 1;
                    ephemeral.push((k, slab));
                }
            }
        }

        let use_shelf = matches!(
            self.partition_strategy,
            CachePartitionStrategy::ShelfAwareReserved { .. }
        );
        for &(k, _) in keys_with_priority {
            if let Some(q) = self.oracle_schedule.get_mut(&k) {
                while q.front().is_some_and(|&t| t <= self.oracle_cursor) {
                    q.pop_front();
                }
            }
            self.oracle_cursor += 1;
            let li = k.layer_id as usize;
            let is_miss = missing_set.contains(&k);
            if li < self.layer_hits.len() {
                if is_miss {
                    self.layer_misses[li] += 1;
                } else {
                    self.layer_hits[li] += 1;
                }
            }
            if use_shelf && li < self.layer_shelf_ema.len() {
                let g = self.shelf_of(k);
                let ema = &mut self.layer_shelf_ema[li];
                for (gi, v) in ema.iter_mut().enumerate() {
                    *v = 0.96 * *v + if gi == g { 0.04 } else { 0.0 };
                }
            }

            if let Some(slot) = self.slots.get_mut(&k) {
                self.tick += 1;
                slot.last_used_tick = self.tick;
                slot.freq_score += 1.0;
                if !is_miss {
                    slot.hit_count = slot.hit_count.saturating_add(1);
                    self.telemetry.expert_hits += 1;
                    self.telemetry.bytes_hit += slot.byte_len;
                    if slot.prefetched && !slot.used_since_prefetch {
                        slot.used_since_prefetch = true;
                        self.telemetry.prefetch_used += 1;
                    }
                }
            }
        }
        if matches!(
            self.partition_strategy,
            CachePartitionStrategy::AdaptivePerLayer { .. }
        ) {
            self.adaptive_accesses += keys_with_priority.len() as u64;
            if self.adaptive_accesses >= 512 {
                self.adaptive_accesses = 0;
                self.rebalance_adaptive_layer_caps();
            }
        }
        Ok(ephemeral)
    }

    /// Resolves all authoritative top-K experts needed for the current layer:
    /// hits are returned immediately; misses are demand-loaded via coalesced `pread` and timed as GPU stall.
    pub fn fetch_layer_experts(
        &mut self,
        keys: &[ExpertKey],
        pager: &AsyncExpertPager,
    ) -> Result<Vec<Arc<ExpertSlab>>> {
        let keyed: Vec<(ExpertKey, usize)> = keys.iter().map(|&k| (k, 1)).collect();
        let ephemeral = self.fetch_layer_experts_with_bypass(&keyed, pager)?;
        let eph_map: HashMap<ExpertKey, Arc<ExpertSlab>> = ephemeral.into_iter().collect();
        let mut out = Vec::with_capacity(keys.len());
        for &k in keys {
            if let Some(slot) = self.slots.get(&k) {
                out.push(slot.slab.clone());
            } else if let Some(slab) = eph_map.get(&k) {
                out.push(slab.clone());
            } else {
                bail!("expert {k:?} missing after demand load");
            }
        }
        Ok(out)
    }

    /// Finalizes telemetry by syncing SSD I/O counters and counting any still-unused prefetches
    /// sitting in the cache at end of run.
    pub fn finalize_telemetry(&mut self, pager: &AsyncExpertPager) {
        let (reads, coalesced, experts_loaded, bytes_read) = pager.io_counters();
        self.telemetry.ssd_reads_issued = reads;
        self.telemetry.ssd_coalesced_batches = coalesced;
        self.telemetry.ssd_experts_loaded = experts_loaded;
        self.telemetry.ssd_bytes_read = bytes_read;
        for slot in self.slots.values() {
            if slot.prefetched && !slot.used_since_prefetch {
                self.telemetry.prefetch_wasted_reads += 1;
                self.telemetry.prefetch_wasted_bytes += slot.byte_len;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Authoritative MoE Forward Engine + Parity Verifier + Synthetic Test Builder
// ---------------------------------------------------------------------------

enum ResidentWeight {
    F32 { rows: usize, cols: usize, data: Vec<f32> },
    Q4_0 { rows: usize, cols: usize, blocks: Vec<u8> },
}

impl ResidentWeight {
    fn from_entry(ent: &TensorEntry, raw: &[u8]) -> Result<Self> {
        let rows = ent.shape.first().copied().unwrap_or(1);
        let cols = ent.shape.get(1).copied().unwrap_or(1);
        match ent.dtype {
            TensorStorageDtype::F32 => {
                let data: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(Self::F32 { rows, cols, data })
            }
            TensorStorageDtype::F16 => {
                let data = solid_pinot_core::dequantize_f16_to_f32(raw)?;
                Ok(Self::F32 { rows, cols, data })
            }
            TensorStorageDtype::Q4_0 => Ok(Self::Q4_0 {
                rows,
                cols,
                blocks: raw.to_vec(),
            }),
        }
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => matvec_f32_cpu(data, *rows, *cols, x, out),
            Self::Q4_0 { rows, cols, blocks } => matvec_q4_0_cpu(blocks, *rows, *cols, x, out),
        }
    }

    fn lookup_row(&self, row: usize, out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                let r = row.min(rows.saturating_sub(1));
                out.copy_from_slice(&data[r * cols..(r + 1) * cols]);
            }
            Self::Q4_0 { rows, cols, blocks } => {
                let r = row.min(rows.saturating_sub(1));
                let bpr = (cols + Q4_0_BLOCK_SIZE - 1) / Q4_0_BLOCK_SIZE;
                let off = r * bpr * Q4_0_BLOCK_BYTES;
                let len = bpr * Q4_0_BLOCK_BYTES;
                if let Ok(v) = dequantize_q4_0_to_f32(&blocks[off..off + len], *cols) {
                    out.copy_from_slice(&v);
                }
            }
        }
    }
}

enum ResidentAttnBlock {
    Full {
        w_q: ResidentWeight,
        w_q_gate: Option<ResidentWeight>,
        w_k: ResidentWeight,
        w_v: ResidentWeight,
        w_o: ResidentWeight,
        q_norm: Option<Vec<f32>>,
        k_norm: Option<Vec<f32>>,
    },
    LinearDeltaNet {
        w_qkv: ResidentWeight,
        w_z: ResidentWeight,
        w_b: ResidentWeight,
        w_a: ResidentWeight,
        lin_conv1d: Vec<f32>,  // [conv_dim, k_conv]
        lin_a_log: Vec<f32>,   // [nv]
        lin_dt_bias: Vec<f32>, // [nv]
        lin_norm: Vec<f32>,    // [dv]
        w_o: ResidentWeight,
    },
}

struct ResidentSharedExpert {
    gate: ResidentWeight,
    up: ResidentWeight,
    down: ResidentWeight,
    expert_gate: ResidentWeight, // [1, dim]
}

struct ResidentMoeLayer {
    attn_norm: Vec<f32>,
    attn: ResidentAttnBlock,
    ffn_norm: Vec<f32>,
    router: ResidentWeight,
    shared_expert: Option<ResidentSharedExpert>,
}

fn rms_norm_slice(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / (x.len().max(1) as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn apply_rope_moe(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos: usize,
    theta: f32,
    half_split: bool,
) {
    let pos_f = pos as f32;
    let rot_d = rotary_dim.min(head_dim);
    if half_split {
        let half = rot_d / 2;
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / (rot_d as f32));
                let (s, c) = (pos_f * freq).sin_cos();
                let v0 = vec[base + i];
                let v1 = vec[base + i + half];
                vec[base + i] = v0 * c - v1 * s;
                vec[base + i + half] = v1 * c + v0 * s;
            }
        }
    } else {
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in (0..rot_d).step_by(2) {
                let freq = 1.0 / theta.powf((i as f32) / (rot_d as f32));
                let (s, c) = (pos_f * freq).sin_cos();
                let v0 = vec[base + i];
                let v1 = vec[base + i + 1];
                vec[base + i] = v0 * c - v1 * s;
                vec[base + i + 1] = v0 * s + v1 * c;
            }
        }
    }
}

fn matvec_slab_part(tier: ExpertQuantTier, bytes: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    match tier {
        ExpertQuantTier::F32 => {
            let data: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            matvec_f32_cpu(&data, rows, cols, x, out);
        }
        ExpertQuantTier::Q3_0 => {
            matvec_q3_g64_cpu(bytes, rows, cols, x, out);
        }
        ExpertQuantTier::Q2_0 => {
            matvec_q2_g64_cpu(bytes, rows, cols, x, out);
        }
        ExpertQuantTier::Pbp4 => {
            matvec_pbp4_g64_cpu(bytes, None, None, 2, 0.90, 0.96, rows, cols, x, out);
        }
        ExpertQuantTier::Q4_0 | ExpertQuantTier::Q8_0 | ExpertQuantTier::Q2_K => {
            matvec_q4_0_cpu(bytes, rows, cols, x, out);
        }
    }
}

/// Authoritative sparse MoE engine with pluggable Sommelier paging + trace capture + parity verifier.
pub struct SommelierEngine {
    pub somm_file: SommelierFile,
    pub arch: SommelierArchConfig,
    token_emb: ResidentWeight,
    layers: Vec<ResidentMoeLayer>,
    final_norm: Vec<f32>,
    lm_head: Option<ResidentWeight>,
}

/// Parity report comparing paged Sommelier output against fully resident reference inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SommelierParityReport {
    pub policy: String,
    pub tokens_checked: usize,
    pub max_abs_logit_diff: f32,
    pub mean_abs_logit_diff: f32,
    pub top1_token_exact_match: bool,
    pub routing_exact_match: bool,
}

impl SommelierEngine {
    pub fn open(path: impl AsRef<Path>, use_nocache: bool) -> Result<Self> {
        let somm_file = SommelierFile::open(path, use_nocache)?;
        let arch = somm_file.header.arch.clone();
        let blob = somm_file.load_resident_blob()?;

        let load_w = |name: &str| -> Result<ResidentWeight> {
            let (ent, raw) = somm_file.resident_tensor(&blob, name)?;
            ResidentWeight::from_entry(ent, raw)
        };
        let load_vec = |name: &str| -> Result<Vec<f32>> {
            let (_ent, raw) = somm_file.resident_tensor(&blob, name)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        };

        let token_emb = load_w("token_emb")?;
        let mut layers = Vec::with_capacity(arch.n_layers);
        for l in 0..arch.n_layers {
            let attn = if arch.is_linear_attn_layer(l) {
                ResidentAttnBlock::LinearDeltaNet {
                    w_qkv: load_w(&format!("layers.{l}.w_qkv"))?,
                    w_z: load_w(&format!("layers.{l}.w_z"))?,
                    w_b: load_w(&format!("layers.{l}.w_b"))?,
                    w_a: load_w(&format!("layers.{l}.w_a"))?,
                    lin_conv1d: load_vec(&format!("layers.{l}.lin_conv1d"))?,
                    lin_a_log: load_vec(&format!("layers.{l}.lin_a_log"))?,
                    lin_dt_bias: load_vec(&format!("layers.{l}.lin_dt_bias"))?,
                    lin_norm: load_vec(&format!("layers.{l}.lin_norm"))?,
                    w_o: load_w(&format!("layers.{l}.w_o"))?,
                }
            } else {
                let q_norm = load_vec(&format!("layers.{l}.q_norm")).ok();
                let k_norm = load_vec(&format!("layers.{l}.k_norm")).ok();
                let w_q_gate = load_w(&format!("layers.{l}.w_q_gate")).ok();
                ResidentAttnBlock::Full {
                    w_q: load_w(&format!("layers.{l}.w_q"))?,
                    w_q_gate,
                    w_k: load_w(&format!("layers.{l}.w_k"))?,
                    w_v: load_w(&format!("layers.{l}.w_v"))?,
                    w_o: load_w(&format!("layers.{l}.w_o"))?,
                    q_norm,
                    k_norm,
                }
            };
            let shared_expert = if arch.shared_expert_intermediate_size > 0 {
                if let (Ok(gate), Ok(up), Ok(down), Ok(expert_gate)) = (
                    load_w(&format!("layers.{l}.shared_gate")),
                    load_w(&format!("layers.{l}.shared_up")),
                    load_w(&format!("layers.{l}.shared_down")),
                    load_w(&format!("layers.{l}.shared_expert_gate")),
                ) {
                    Some(ResidentSharedExpert {
                        gate,
                        up,
                        down,
                        expert_gate,
                    })
                } else {
                    None
                }
            } else {
                None
            };
            layers.push(ResidentMoeLayer {
                attn_norm: load_vec(&format!("layers.{l}.attn_norm"))?,
                attn,
                ffn_norm: load_vec(&format!("layers.{l}.ffn_norm"))?,
                router: load_w(&format!("layers.{l}.router"))?,
                shared_expert,
            });
        }
        let final_norm = load_vec("final_norm")?;
        let lm_head = if arch.tied_lm_head {
            None
        } else {
            Some(load_w("lm_head")?)
        };

        Ok(Self {
            somm_file,
            arch,
            token_emb,
            layers,
            final_norm,
            lm_head,
        })
    }

    /// Runs authoritative MoE forward over `tokens` using the requested `policy`, bounded
    /// `cache_capacity_experts`, optional `predictor`, and optional `oracle_trace`.
    /// Returns `(final_logits, recorded_trace, telemetry)`.
    pub fn forward_tokens_paged(
        &self,
        tokens: &[u32],
        workload_name: &str,
        policy: PagingPolicy,
        cache_capacity_experts: usize,
        predictor: Option<&FirewaterExpertPredictor>,
        oracle_trace: Option<&WorkloadActivationTrace>,
    ) -> Result<(Vec<f32>, WorkloadActivationTrace, SommelierTelemetry)> {
        let pbp4_mode = if self.somm_file.is_pbp4() {
            Some(Pbp4PrecisionMode::default())
        } else {
            None
        };
        self.forward_tokens_paged_with_pbp4(
            tokens,
            workload_name,
            policy,
            cache_capacity_experts,
            predictor,
            oracle_trace,
            pbp4_mode,
        )
    }

    /// Executes a Sommelier v9 `PBP4_G64` bottle on CPU at the exact requested [`Pbp4PrecisionMode`]
    /// (fixed Level 2/3/4 or dynamic promotion/demotion) using [`Pbp4DynamicCache`].
    pub fn forward_tokens_pbp4(
        &self,
        tokens: &[u32],
        mode: Pbp4PrecisionMode,
        cache_capacity_experts: usize,
    ) -> Result<(Vec<f32>, SommelierTelemetry)> {
        let (logits, _trace, tel) = self.forward_tokens_paged_with_pbp4(
            tokens,
            "pbp4_cpu",
            PagingPolicy::Lru,
            cache_capacity_experts,
            None,
            None,
            Some(mode),
        )?;
        Ok((logits, tel))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_tokens_paged_with_pbp4(
        &self,
        tokens: &[u32],
        workload_name: &str,
        policy: PagingPolicy,
        cache_capacity_experts: usize,
        predictor: Option<&FirewaterExpertPredictor>,
        oracle_trace: Option<&WorkloadActivationTrace>,
        pbp4_mode: Option<Pbp4PrecisionMode>,
    ) -> Result<(Vec<f32>, WorkloadActivationTrace, SommelierTelemetry)> {
        let wall_t0 = Instant::now();
        let d = self.arch.dim;
        let hd = self.arch.moe_intermediate_size;
        let qd = self.arch.q_dim();
        let kvd = self.arch.kv_dim();
        let head_dim = self.arch.head_dim;
        let kv_mul = (self.arch.n_heads / self.arch.n_kv_heads).max(1);
        let scale = 1.0 / (head_dim as f32).sqrt();
        let n_layers = self.arch.n_layers;
        let n_experts = self.arch.n_experts;

        let pager = AsyncExpertPager::new(&self.somm_file, false);
        let mut cache = SommelierSlabCache::new(
            cache_capacity_experts,
            policy.clone(),
            self.arch.total_experts(),
            self.arch.expert_q4_bytes(),
            self.somm_file.header.clustered_layout,
            self.somm_file.direct_io_active,
            workload_name,
            self.somm_file.header.resident_byte_len,
            predictor.map(|p| p.memory_bytes_f32() as u64).unwrap_or(0),
        );
        if let Some(ot) = oracle_trace {
            cache.set_oracle_trace(ot);
        }

        // Optional Sommelier v9 PBP4 CPU plane cache (mirrors MetalPbp4SlabManager slot-for-slot!)
        let mut pbp4_state: Option<(
            Pbp4DynamicCache,
            Vec<Vec<u8>>,
            Vec<Vec<u8>>,
            Vec<Vec<u8>>,
            Vec<Vec<u8>>,
            Vec<Vec<u8>>,
            Vec<Vec<u8>>,
        )> = if let Some(mode) = pbp4_mode {
            if self.somm_file.is_pbp4() {
                let budget_bytes = (cache_capacity_experts as u64) * self.arch.expert_q4_bytes();
                let (c2, c3, c4) = mode.compute_plane_caps(&self.arch, budget_bytes);
                let pcache = Pbp4DynamicCache::new(self.arch.clone(), mode, c2, c3, c4);
                Some((
                    pcache,
                    vec![Vec::new(); c2],
                    vec![Vec::new(); c3],
                    vec![Vec::new(); c4],
                    vec![Vec::new(); 32],
                    vec![Vec::new(); 32],
                    vec![Vec::new(); 32],
                ))
            } else {
                None
            }
        } else {
            None
        };

        // KV cache per full-attention layer + DeltaNet rolling state per linear-attention layer
        let max_t = tokens.len().max(1);
        let mut kv_k: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| {
                if self.arch.is_linear_attn_layer(l) {
                    Vec::new()
                } else {
                    vec![0.0_f32; max_t * kvd]
                }
            })
            .collect();
        let mut kv_v: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| {
                if self.arch.is_linear_attn_layer(l) {
                    Vec::new()
                } else {
                    vec![0.0_f32; max_t * kvd]
                }
            })
            .collect();
        let lin_conv_dim = self.arch.linear_conv_dim();
        let lin_k_conv = self.arch.linear_conv_kernel_dim.max(1);
        let lin_nk = self.arch.linear_num_key_heads;
        let lin_nv = self.arch.linear_num_value_heads;
        let lin_dk = self.arch.linear_key_head_dim;
        let lin_dv = self.arch.linear_value_head_dim;
        let lin_key_dim = self.arch.linear_key_dim();
        let lin_val_dim = self.arch.linear_val_dim();
        let mut conv_states: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| {
                if self.arch.is_linear_attn_layer(l) {
                    vec![0.0_f32; lin_conv_dim * (lin_k_conv - 1)]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let mut rec_states: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| {
                if self.arch.is_linear_attn_layer(l) {
                    vec![0.0_f32; lin_nv * lin_dk * lin_dv]
                } else {
                    Vec::new()
                }
            })
            .collect();

        let rot_dim = self.arch.rotary_dim();
        let shd = self.arch.shared_expert_intermediate_size;
        let mut x = vec![0.0_f32; d];
        let mut xn = vec![0.0_f32; d];
        let mut q = vec![0.0_f32; qd];
        let mut q_gate = vec![0.0_f32; qd];
        let mut k = vec![0.0_f32; kvd];
        let mut v = vec![0.0_f32; kvd];
        let mut attn_out = vec![0.0_f32; qd];
        let mut lin_qkv = vec![0.0_f32; lin_conv_dim];
        let mut lin_qkv_act = vec![0.0_f32; lin_conv_dim];
        let mut lin_z = vec![0.0_f32; lin_val_dim];
        let mut lin_b = vec![0.0_f32; lin_nv];
        let mut lin_a = vec![0.0_f32; lin_nv];
        let mut lin_out = vec![0.0_f32; lin_val_dim];
        let mut proj = vec![0.0_f32; d];
        let mut sh_gate = vec![0.0_f32; shd];
        let mut sh_up = vec![0.0_f32; shd];
        let mut sh_down = vec![0.0_f32; d];
        let mut sh_scalar = [0.0_f32; 1];
        let mut router_logits = vec![0.0_f32; n_experts];
        let mut router_probs = vec![0.0_f32; n_experts];
        let mut gate_buf = vec![0.0_f32; hd];
        let mut up_buf = vec![0.0_f32; hd];
        let mut down_buf = vec![0.0_f32; d];
        let mut moe_acc = vec![0.0_f32; d];
        let mut scores = vec![0.0_f32; max_t];

        // Exponentially decayed activation history per layer for neural predictor
        let mut recent_hist = vec![vec![0.0_f32; n_experts]; n_layers];

        let mut trace = WorkloadActivationTrace {
            workload_name: workload_name.to_string(),
            model_id: self.somm_file.header.info.id.clone(),
            n_layers,
            n_experts,
            top_k: self.arch.top_k,
            tokens: Vec::with_capacity(tokens.len()),
        };

        for (pos, &tok) in tokens.iter().enumerate() {
            let tok_comp_t0 = Instant::now();
            self.token_emb.lookup_row(tok as usize, &mut x);

            let mut tok_layer_experts = Vec::with_capacity(n_layers);
            let mut tok_layer_weights = Vec::with_capacity(n_layers);
            let mut tok_hidden_proj = Vec::with_capacity(n_layers);

            for l in 0..n_layers {
                let layer = &self.layers[l];
                rms_norm_slice(&x, &layer.attn_norm, self.arch.rms_norm_eps, &mut xn);

                match &layer.attn {
                    ResidentAttnBlock::Full {
                        w_q,
                        w_q_gate,
                        w_k,
                        w_v,
                        w_o,
                        q_norm,
                        k_norm,
                    } => {
                        w_q.matvec(&xn, &mut q);
                        if let Some(wg) = w_q_gate {
                            wg.matvec(&xn, &mut q_gate);
                        }
                        w_k.matvec(&xn, &mut k);
                        w_v.matvec(&xn, &mut v);

                        match self.arch.qk_norm_mode {
                            QkNormMode::PerHead => {
                                if let Some(qn) = q_norm {
                                    let mut tmp = vec![0.0_f32; head_dim];
                                    for h in 0..self.arch.n_heads {
                                        let sl = &mut q[h * head_dim..(h + 1) * head_dim];
                                        rms_norm_slice(sl, qn, self.arch.rms_norm_eps, &mut tmp);
                                        sl.copy_from_slice(&tmp);
                                    }
                                }
                                if let Some(kn) = k_norm {
                                    let mut tmp = vec![0.0_f32; head_dim];
                                    for h in 0..self.arch.n_kv_heads {
                                        let sl = &mut k[h * head_dim..(h + 1) * head_dim];
                                        rms_norm_slice(sl, kn, self.arch.rms_norm_eps, &mut tmp);
                                        sl.copy_from_slice(&tmp);
                                    }
                                }
                            }
                            QkNormMode::FullDim => {
                                if let Some(qn) = q_norm {
                                    let mut tmp = vec![0.0_f32; qd];
                                    rms_norm_slice(&q, qn, self.arch.rms_norm_eps, &mut tmp);
                                    q.copy_from_slice(&tmp);
                                }
                                if let Some(kn) = k_norm {
                                    let mut tmp = vec![0.0_f32; kvd];
                                    rms_norm_slice(&k, kn, self.arch.rms_norm_eps, &mut tmp);
                                    k.copy_from_slice(&tmp);
                                }
                            }
                            QkNormMode::None => {}
                        }

                        apply_rope_moe(
                            &mut q,
                            self.arch.n_heads,
                            head_dim,
                            rot_dim,
                            pos,
                            self.arch.rope_theta,
                            self.arch.rope_half_split,
                        );
                        apply_rope_moe(
                            &mut k,
                            self.arch.n_kv_heads,
                            head_dim,
                            rot_dim,
                            pos,
                            self.arch.rope_theta,
                            self.arch.rope_half_split,
                        );

                        kv_k[l][pos * kvd..(pos + 1) * kvd].copy_from_slice(&k);
                        kv_v[l][pos * kvd..(pos + 1) * kvd].copy_from_slice(&v);

                        attn_out.fill(0.0);
                        for h in 0..self.arch.n_heads {
                            let qh = &q[h * head_dim..(h + 1) * head_dim];
                            let kvh = h / kv_mul;
                            let mut max_s = f32::NEG_INFINITY;
                            for s in 0..=pos {
                                let kh = &kv_k[l]
                                    [s * kvd + kvh * head_dim..s * kvd + (kvh + 1) * head_dim];
                                let mut dot = 0.0_f32;
                                for i in 0..head_dim {
                                    dot += qh[i] * kh[i];
                                }
                                let sc = dot * scale;
                                scores[s] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                            let mut sum_e = 0.0_f32;
                            for s in 0..=pos {
                                let e = (scores[s] - max_s).exp();
                                scores[s] = e;
                                sum_e += e;
                            }
                            let inv_s = 1.0 / sum_e.max(1e-12);
                            let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                            for s in 0..=pos {
                                let w = scores[s] * inv_s;
                                let vh = &kv_v[l]
                                    [s * kvd + kvh * head_dim..s * kvd + (kvh + 1) * head_dim];
                                for i in 0..head_dim {
                                    oh[i] += w * vh[i];
                                }
                            }
                        }
                        if w_q_gate.is_some() {
                            for i in 0..qd {
                                attn_out[i] *= 1.0 / (1.0 + (-q_gate[i]).exp());
                            }
                        }
                        w_o.matvec(&attn_out, &mut proj);
                    }
                    ResidentAttnBlock::LinearDeltaNet {
                        w_qkv,
                        w_z,
                        w_b,
                        w_a,
                        lin_conv1d,
                        lin_a_log,
                        lin_dt_bias,
                        lin_norm,
                        w_o,
                    } => {
                        w_qkv.matvec(&xn, &mut lin_qkv);
                        w_z.matvec(&xn, &mut lin_z);
                        w_b.matvec(&xn, &mut lin_b);
                        w_a.matvec(&xn, &mut lin_a);

                        // Causal depthwise conv1d + SiLU
                        let km1 = lin_k_conv - 1;
                        let st = &mut conv_states[l];
                        for c in 0..lin_conv_dim {
                            let st_base = c * km1;
                            let w_base = c * lin_k_conv;
                            let mut acc = 0.0f32;
                            for j in 0..km1 {
                                acc += st[st_base + j] * lin_conv1d[w_base + j];
                            }
                            let cur = lin_qkv[c];
                            acc += cur * lin_conv1d[w_base + km1];
                            for j in 0..km1.saturating_sub(1) {
                                st[st_base + j] = st[st_base + j + 1];
                            }
                            if km1 > 0 {
                                st[st_base + km1 - 1] = cur;
                            }
                            lin_qkv_act[c] = acc / (1.0 + (-acc).exp());
                        }

                        // Gated Delta Rule recurrence per value head + Qwen3NextRMSNormGated(out, z)
                        let v_per_k = (lin_nv / lin_nk).max(1);
                        let q_dk_scale = 1.0 / (lin_dk as f32).sqrt();
                        let s_all = &mut rec_states[l];
                        let mut qh = vec![0.0f32; lin_dk];
                        let mut kh = vec![0.0f32; lin_dk];
                        let mut oh = vec![0.0f32; lin_dv];
                        for vh in 0..lin_nv {
                            let k_head = vh / v_per_k;
                            let q_src = &lin_qkv_act[k_head * lin_dk..(k_head + 1) * lin_dk];
                            let k_src =
                                &lin_qkv_act[lin_key_dim + k_head * lin_dk..lin_key_dim + (k_head + 1) * lin_dk];
                            let v_src =
                                &lin_qkv_act[2 * lin_key_dim + vh * lin_dv..2 * lin_key_dim + (vh + 1) * lin_dv];
                            let q_inv = 1.0
                                / (q_src.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt()
                                * q_dk_scale;
                            let k_inv = 1.0
                                / (k_src.iter().map(|&v| v * v).sum::<f32>() + 1e-6).sqrt();
                            for i in 0..lin_dk {
                                qh[i] = q_src[i] * q_inv;
                                kh[i] = k_src[i] * k_inv;
                            }
                            let beta = 1.0 / (1.0 + (-lin_b[vh]).exp());
                            let u = lin_a[vh] + lin_dt_bias[vh];
                            let sp = if u > 20.0 { u } else { (1.0 + u.exp()).ln() };
                            let decay = (-lin_a_log[vh].exp() * sp).exp();

                            let s_base = vh * lin_dk * lin_dv;
                            let mut o_ss = 0.0f32;
                            for j in 0..lin_dv {
                                let mut kv_mem = 0.0f32;
                                for i in 0..lin_dk {
                                    kv_mem += (s_all[s_base + i * lin_dv + j] * decay) * kh[i];
                                }
                                let delta_j = (v_src[j] - kv_mem) * beta;
                                let mut out_j = 0.0f32;
                                for i in 0..lin_dk {
                                    let idx = s_base + i * lin_dv + j;
                                    let s_new = s_all[idx] * decay + kh[i] * delta_j;
                                    s_all[idx] = s_new;
                                    out_j += s_new * qh[i];
                                }
                                oh[j] = out_j;
                                o_ss += out_j * out_j;
                            }
                            let inv_rms =
                                1.0 / (o_ss / (lin_dv as f32) + self.arch.rms_norm_eps).sqrt();
                            for j in 0..lin_dv {
                                let zj = lin_z[vh * lin_dv + j];
                                let z_silu = zj / (1.0 + (-zj).exp());
                                lin_out[vh * lin_dv + j] = oh[j] * inv_rms * lin_norm[j] * z_silu;
                            }
                        }
                        w_o.matvec(&lin_out, &mut proj);
                    }
                }
                for i in 0..d {
                    x[i] += proj[i];
                }

                // Authoritative MoE Router (NEVER overridden by predictor!)
                rms_norm_slice(&x, &layer.ffn_norm, self.arch.rms_norm_eps, &mut xn);
                layer.router.matvec(&xn, &mut router_logits);
                let max_r = router_logits
                    .iter()
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let mut sum_r = 0.0_f32;
                for e in 0..n_experts {
                    let v = (router_logits[e] - max_r).exp();
                    router_probs[e] = v;
                    sum_r += v;
                }
                for p in &mut router_probs {
                    *p /= sum_r.max(1e-12);
                }

                let mut ranked: Vec<(u16, f32)> = router_probs
                    .iter()
                    .enumerate()
                    .map(|(e, &p)| (e as u16, p))
                    .collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                ranked.truncate(self.arch.top_k);
                if self.arch.norm_topk_prob {
                    let top_sum: f32 = ranked.iter().map(|(_, p)| *p).sum();
                    if top_sum > 0.0 {
                        for (_, p) in &mut ranked {
                            *p /= top_sum;
                        }
                    }
                }

                let selected_ids: Vec<u16> = ranked.iter().map(|&(e, _)| e).collect();
                let selected_wts: Vec<f32> = ranked.iter().map(|&(_, w)| w).collect();
                let selected_keys: Vec<ExpertKey> = selected_ids
                    .iter()
                    .map(|&e| ExpertKey::new(l, e as usize))
                    .collect();

                // Issue asynchronous predictive prefetches for future layers BEFORE executing current MoE FFN
                // so NVMe reads overlap with current layer compute!
                let h_summary: Vec<f32> = xn.iter().take(16).copied().collect();
                match &policy {
                    PagingPolicy::MarkovTransition {
                        lookahead,
                        prefetch_k,
                    } => {
                        let pred_t0 = Instant::now();
                        let mut to_prefetch = Vec::new();
                        for h in 1..=(*lookahead).min(self.somm_file.header.affinity.cross_layer_transitions.len()) {
                            let target_l = l + h;
                            if target_l >= n_layers {
                                break;
                            }
                            let tab = &self.somm_file.header.affinity.cross_layer_transitions[h - 1];
                            let mut scores_next = vec![0.0_f32; n_experts];
                            for (&e_cur, &w_cur) in selected_ids.iter().zip(selected_wts.iter()) {
                                let idx = l * n_experts + e_cur as usize;
                                if let Some(neighbors) = tab.get(idx) {
                                    for &(e_nxt, prob) in neighbors {
                                        if (e_nxt as usize) < n_experts {
                                            scores_next[e_nxt as usize] += w_cur * prob;
                                        }
                                    }
                                }
                            }
                            let mut cand: Vec<(u16, f32)> = scores_next
                                .iter()
                                .enumerate()
                                .filter(|(_, &s)| s > 0.0)
                                .map(|(e, &s)| (e as u16, s))
                                .collect();
                            cand.sort_by(|a, b| b.1.total_cmp(&a.1));
                            for (e_nxt, _) in cand.into_iter().take(*prefetch_k) {
                                let key = ExpertKey::new(target_l, e_nxt as usize);
                                if !cache.contains(&key) {
                                    to_prefetch.push(key);
                                }
                            }
                        }
                        cache.telemetry.predictor_overhead_ns += pred_t0.elapsed().as_nanos() as u64;
                        if !to_prefetch.is_empty() {
                            let issued = pager.enqueue_prefetch(&to_prefetch);
                            cache.telemetry.prefetch_issued += issued;
                        }
                    }
                    PagingPolicy::FirewaterPredictor {
                        lookahead,
                        prefetch_k,
                    }
                    | PagingPolicy::FirewaterThreeLevel {
                        lookahead,
                        prefetch_k,
                    } => {
                        if let Some(pred) = predictor {
                            let target_l = l + *lookahead;
                            if target_l < n_layers {
                                let (preds, ov_ns) = pred.predict_top_experts(
                                    target_l,
                                    &h_summary,
                                    &router_probs,
                                    &recent_hist[target_l],
                                    *prefetch_k,
                                );
                                cache.telemetry.predictor_overhead_ns += ov_ns;
                                let keys_pref: Vec<ExpertKey> = preds
                                    .into_iter()
                                    .map(|e| ExpertKey::new(target_l, e as usize))
                                    .filter(|k| !cache.contains(k))
                                    .collect();
                                if !keys_pref.is_empty() {
                                    let issued = pager.enqueue_prefetch(&keys_pref);
                                    cache.telemetry.prefetch_issued += issued;
                                }
                            }
                        }
                    }
                    PagingPolicy::Oracle { lookahead } => {
                        if let Some(ot) = oracle_trace {
                            let target_l = l + *lookahead;
                            if target_l < n_layers {
                                if let Some(tok_rec) = ot.tokens.get(pos) {
                                    if let Some(fut_exps) = tok_rec.layer_experts.get(target_l) {
                                        let keys_pref: Vec<ExpertKey> = fut_exps
                                            .iter()
                                            .map(|&e| ExpertKey::new(target_l, e as usize))
                                            .filter(|k| !cache.contains(k))
                                            .collect();
                                        if !keys_pref.is_empty() {
                                            let issued = pager.enqueue_prefetch(&keys_pref);
                                            cache.telemetry.prefetch_issued += issued;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    PagingPolicy::Lru | PagingPolicy::Lfu => {}
                }

                // Fetch authoritative experts and execute SwiGLU MoE FFN
                moe_acc.fill(0.0);
                if let Some((
                    ref mut pcache,
                    ref mut pool2,
                    ref mut pool3,
                    ref mut pool4,
                    ref mut scr2,
                    ref mut scr3,
                    ref mut scr4,
                )) = pbp4_state
                {
                    let unique_exps: Vec<(ExpertKey, f32)> = selected_keys
                        .iter()
                        .copied()
                        .zip(selected_wts.iter().copied())
                        .collect();
                    let plan = pcache.plan_layer(&unique_exps);
                    cache.telemetry.bytes_hit += plan.bytes_hit;
                    cache.telemetry.bytes_miss += plan.bytes_miss;
                    cache.telemetry.expert_hits += plan.expert_hits;
                    cache.telemetry.expert_misses += plan.expert_misses;
                    for ld in &plan.loads {
                        let raw = self.somm_file.read_pbp4_plane(ld.key, ld.plane)?;
                        cache.telemetry.ssd_bytes_read += raw.len() as u64;
                        cache.telemetry.ssd_reads_issued += 1;
                        cache.telemetry.ssd_experts_loaded += 1;
                        match (ld.plane, ld.loc) {
                            (Pbp4Plane::P2, Pbp4SlotLoc::Pool(s)) => pool2[s as usize] = raw,
                            (Pbp4Plane::P2, Pbp4SlotLoc::Scratch(s)) => scr2[s as usize] = raw,
                            (Pbp4Plane::P3, Pbp4SlotLoc::Pool(s)) => pool3[s as usize] = raw,
                            (Pbp4Plane::P3, Pbp4SlotLoc::Scratch(s)) => scr3[s as usize] = raw,
                            (Pbp4Plane::P4, Pbp4SlotLoc::Pool(s)) => pool4[s as usize] = raw,
                            (Pbp4Plane::P4, Pbp4SlotLoc::Scratch(s)) => scr4[s as usize] = raw,
                            _ => {}
                        }
                    }
                    let g2 = self.somm_file.header.pbp4_gamma_q2;
                    let g3 = self.somm_file.header.pbp4_gamma_q3;
                    let p2_mat = (self.arch.expert_pbp4_p2_bytes() / 3) as usize;
                    let pd_mat = (self.arch.expert_pbp4_delta_bytes() / 3) as usize;
                    for (res, &wt) in plan.experts.iter().zip(selected_wts.iter()) {
                        let p2_buf: &[u8] = match res.p2_loc {
                            Pbp4SlotLoc::Pool(s) => &pool2[s as usize],
                            Pbp4SlotLoc::Scratch(s) => &scr2[s as usize],
                            Pbp4SlotLoc::None => continue,
                        };
                        let p3_buf: Option<&[u8]> = match res.p3_loc {
                            Pbp4SlotLoc::Pool(s) => Some(&pool3[s as usize]),
                            Pbp4SlotLoc::Scratch(s) => Some(&scr3[s as usize]),
                            Pbp4SlotLoc::None => None,
                        };
                        let p4_buf: Option<&[u8]> = match res.p4_loc {
                            Pbp4SlotLoc::Pool(s) => Some(&pool4[s as usize]),
                            Pbp4SlotLoc::Scratch(s) => Some(&scr4[s as usize]),
                            Pbp4SlotLoc::None => None,
                        };
                        matvec_pbp4_g64_cpu(
                            &p2_buf[..p2_mat],
                            p3_buf.map(|b| &b[..pd_mat]),
                            p4_buf.map(|b| &b[..pd_mat]),
                            res.level,
                            g2,
                            g3,
                            hd,
                            d,
                            &xn,
                            &mut gate_buf,
                        );
                        matvec_pbp4_g64_cpu(
                            &p2_buf[p2_mat..2 * p2_mat],
                            p3_buf.map(|b| &b[pd_mat..2 * pd_mat]),
                            p4_buf.map(|b| &b[pd_mat..2 * pd_mat]),
                            res.level,
                            g2,
                            g3,
                            hd,
                            d,
                            &xn,
                            &mut up_buf,
                        );
                        for i in 0..hd {
                            let g = gate_buf[i];
                            gate_buf[i] = (g / (1.0 + (-g).exp())) * up_buf[i];
                        }
                        matvec_pbp4_g64_cpu(
                            &p2_buf[2 * p2_mat..3 * p2_mat],
                            p3_buf.map(|b| &b[2 * pd_mat..3 * pd_mat]),
                            p4_buf.map(|b| &b[2 * pd_mat..3 * pd_mat]),
                            res.level,
                            g2,
                            g3,
                            d,
                            hd,
                            &gate_buf,
                            &mut down_buf,
                        );
                        for i in 0..d {
                            moe_acc[i] += wt * down_buf[i];
                        }
                    }
                } else {
                    let slabs = cache.fetch_layer_experts(&selected_keys, &pager)?;
                    for (slab, &wt) in slabs.iter().zip(selected_wts.iter()) {
                        matvec_slab_part(slab.quant_tier, slab.gate_bytes(), hd, d, &xn, &mut gate_buf);
                        matvec_slab_part(slab.quant_tier, slab.up_bytes(), hd, d, &xn, &mut up_buf);
                        for i in 0..hd {
                            let g = gate_buf[i];
                            gate_buf[i] = (g / (1.0 + (-g).exp())) * up_buf[i];
                        }
                        matvec_slab_part(slab.quant_tier, slab.down_bytes(), d, hd, &gate_buf, &mut down_buf);
                        for i in 0..d {
                            moe_acc[i] += wt * down_buf[i];
                        }
                    }
                }
                for i in 0..d {
                    x[i] += moe_acc[i];
                }

                // Always-resident Shared Expert (Amarone / Qwen3-Next): x += sigmoid(gate(xn)) * SwiGLU(xn)
                if let Some(se) = &layer.shared_expert {
                    se.gate.matvec(&xn, &mut sh_gate);
                    se.up.matvec(&xn, &mut sh_up);
                    for i in 0..shd {
                        let g = sh_gate[i];
                        sh_gate[i] = (g / (1.0 + (-g).exp())) * sh_up[i];
                    }
                    se.down.matvec(&sh_gate, &mut sh_down);
                    se.expert_gate.matvec(&xn, &mut sh_scalar);
                    let sg = 1.0 / (1.0 + (-sh_scalar[0]).exp());
                    for i in 0..d {
                        x[i] += sg * sh_down[i];
                    }
                }

                // Update decayed history after authoritative routing
                for v in &mut recent_hist[l] {
                    *v *= 0.75;
                }
                for &e in &selected_ids {
                    recent_hist[l][e as usize] = (recent_hist[l][e as usize] + 1.0).min(2.0);
                }

                tok_layer_experts.push(selected_ids);
                tok_layer_weights.push(selected_wts);
                tok_hidden_proj.push(h_summary);
            }

            cache.telemetry.tokens_processed += 1;
            cache.telemetry.total_compute_ns += tok_comp_t0.elapsed().as_nanos() as u64;
            trace.tokens.push(TokenRoutingRecord {
                token_pos: pos as u32,
                token_id: tok,
                layer_experts: tok_layer_experts,
                layer_weights: tok_layer_weights,
                layer_hidden_proj: tok_hidden_proj,
            });
        }

        rms_norm_slice(&x, &self.final_norm, self.arch.rms_norm_eps, &mut xn);
        let mut logits = vec![0.0_f32; self.arch.vocab_size];
        match &self.lm_head {
            Some(head) => head.matvec(&xn, &mut logits),
            None => self.token_emb.matvec(&xn, &mut logits),
        }

        cache.finalize_telemetry(&pager);
        if let Some((pcache, ..)) = pbp4_state {
            cache.telemetry.peak_slab_cache_bytes = pcache.resident_bytes_now();
            cache.telemetry.pbp4 = Some(pcache.telemetry);
        }
        cache.telemetry.total_wall_ns = wall_t0.elapsed().as_nanos() as u64;
        Ok((logits, trace, cache.telemetry))
    }

    /// Verifies exact numerical & routing parity of a paged policy against fully resident reference
    /// execution (`capacity = total_experts`, zero evictions).
    pub fn verify_parity(
        &self,
        tokens: &[u32],
        policy: PagingPolicy,
        bounded_capacity: usize,
        predictor: Option<&FirewaterExpertPredictor>,
    ) -> Result<SommelierParityReport> {
        let (ref_logits, ref_trace, _) = self.forward_tokens_paged(
            tokens,
            "parity_ref",
            PagingPolicy::Lru,
            self.arch.total_experts(),
            None,
            None,
        )?;
        let (paged_logits, paged_trace, _) = self.forward_tokens_paged(
            tokens,
            "parity_paged",
            policy.clone(),
            bounded_capacity,
            predictor,
            Some(&ref_trace),
        )?;

        let mut max_diff = 0.0_f32;
        let mut sum_diff = 0.0_f64;
        for (&a, &b) in ref_logits.iter().zip(paged_logits.iter()) {
            let d = (a - b).abs();
            if d > max_diff {
                max_diff = d;
            }
            sum_diff += d as f64;
        }
        let argmax = |v: &[f32]| -> usize {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
        let routing_exact_match = ref_trace.tokens.len() == paged_trace.tokens.len()
            && ref_trace
                .tokens
                .iter()
                .zip(paged_trace.tokens.iter())
                .all(|(a, b)| a.layer_experts == b.layer_experts);

        Ok(SommelierParityReport {
            policy: policy.label(),
            tokens_checked: tokens.len(),
            max_abs_logit_diff: max_diff,
            mean_abs_logit_diff: (sum_diff / ref_logits.len().max(1) as f64) as f32,
            top1_token_exact_match: argmax(&ref_logits) == argmax(&paged_logits),
            routing_exact_match,
        })
    }
}

/// Benchmarks ALL policies head-to-head on a real `SOMM01` file and real `WorkloadActivationTrace`
/// using REAL `pread` NVMe I/O (respecting `F_NOCACHE` and physical disk layout!) overlapped with
/// realistic GPU layer compute intervals!
pub fn benchmark_trace_real_io(
    somm: &SommelierFile,
    trace: &WorkloadActivationTrace,
    policy: PagingPolicy,
    cache_capacity_experts: usize,
    layer_compute_overlap_us: u64,
    predictor: Option<&FirewaterExpertPredictor>,
) -> Result<SommelierTelemetry> {
    benchmark_trace_real_io_with_prior(
        somm,
        trace,
        policy,
        cache_capacity_experts,
        layer_compute_overlap_us,
        predictor,
        None,
    )
}

/// Same as `benchmark_trace_real_io`, plus optional Level-1 Firewater task-level semantic working-set
/// prior experts preloaded before token 0 when `policy` is `PagingPolicy::FirewaterThreeLevel`.
pub fn benchmark_trace_real_io_with_prior(
    somm: &SommelierFile,
    trace: &WorkloadActivationTrace,
    policy: PagingPolicy,
    cache_capacity_experts: usize,
    layer_compute_overlap_us: u64,
    predictor: Option<&FirewaterExpertPredictor>,
    task_prior_experts: Option<&[ExpertKey]>,
) -> Result<SommelierTelemetry> {
    let wall_t0 = Instant::now();
    let n_layers = somm.header.arch.n_layers;
    let n_experts = somm.header.arch.n_experts;

    let pager = AsyncExpertPager::new(somm, false);
    let mut cache = SommelierSlabCache::new(
        cache_capacity_experts,
        policy.clone(),
        somm.header.arch.total_experts(),
        somm.header.arch.expert_q4_bytes(),
        somm.header.clustered_layout,
        somm.direct_io_active,
        &trace.workload_name,
        somm.header.resident_byte_len,
        predictor.map(|p| p.memory_bytes_f32() as u64).unwrap_or(0),
    );
    if matches!(policy, PagingPolicy::Oracle { .. }) {
        cache.set_oracle_trace(trace);
    }
    if matches!(policy, PagingPolicy::FirewaterThreeLevel { .. }) {
        if let Some(prior) = task_prior_experts {
            let _ = cache.warm_load_working_set(prior, &pager)?;
        }
    }

    let mut recent_hist = vec![vec![0.0_f32; n_experts]; n_layers];
    let mut router_probs = vec![0.0_f32; n_experts];

    for (pos, tok) in trace.tokens.iter().enumerate() {
        for l in 0..n_layers.min(tok.layer_experts.len()) {
            let exps = &tok.layer_experts[l];
            let wts = tok.layer_weights.get(l);
            let keys: Vec<ExpertKey> = exps
                .iter()
                .map(|&e| ExpertKey::new(l, e as usize))
                .collect();

            // Fetch authoritative experts from cache / SSD
            let _slabs = cache.fetch_layer_experts(&keys, &pager)?;

            // Schedule asynchronous predictive prefetch for upcoming layers
            router_probs.fill(0.0);
            for (ki, &e) in exps.iter().enumerate() {
                if (e as usize) < n_experts {
                    router_probs[e as usize] = wts.and_then(|v| v.get(ki)).copied().unwrap_or(1.0 / exps.len().max(1) as f32);
                }
            }
            let h_sum: &[f32] = tok.layer_hidden_proj.get(l).map(|v| v.as_slice()).unwrap_or(&[]);

            match &policy {
                PagingPolicy::MarkovTransition {
                    lookahead,
                    prefetch_k,
                } => {
                    let pt = Instant::now();
                    let mut to_pref = Vec::new();
                    for h in 1..=(*lookahead).min(somm.header.affinity.cross_layer_transitions.len()) {
                        let tl = l + h;
                        if tl >= n_layers {
                            break;
                        }
                        let tab = &somm.header.affinity.cross_layer_transitions[h - 1];
                        let mut scores_n = vec![0.0_f32; n_experts];
                        for (ki, &e_cur) in exps.iter().enumerate() {
                            let w_cur = wts.and_then(|v| v.get(ki)).copied().unwrap_or(1.0);
                            if let Some(neigh) = tab.get(l * n_experts + e_cur as usize) {
                                for &(en, pr) in neigh {
                                    if (en as usize) < n_experts {
                                        scores_n[en as usize] += w_cur * pr;
                                    }
                                }
                            }
                        }
                        let mut cand: Vec<(u16, f32)> = scores_n
                            .iter()
                            .enumerate()
                            .filter(|(_, &s)| s > 0.0)
                            .map(|(e, &s)| (e as u16, s))
                            .collect();
                        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
                        for (en, _) in cand.into_iter().take(*prefetch_k) {
                            let k = ExpertKey::new(tl, en as usize);
                            if !cache.contains(&k) {
                                to_pref.push(k);
                            }
                        }
                    }
                    cache.telemetry.predictor_overhead_ns += pt.elapsed().as_nanos() as u64;
                    if !to_pref.is_empty() {
                        cache.telemetry.prefetch_issued += pager.enqueue_prefetch(&to_pref);
                    }
                }
                PagingPolicy::FirewaterPredictor {
                    lookahead,
                    prefetch_k,
                }
                | PagingPolicy::FirewaterThreeLevel {
                    lookahead,
                    prefetch_k,
                } => {
                    if let Some(pred) = predictor {
                        let tl = l + *lookahead;
                        if tl < n_layers {
                            let (preds, ov_ns) = pred.predict_top_experts(
                                tl,
                                h_sum,
                                &router_probs,
                                &recent_hist[tl],
                                *prefetch_k,
                            );
                            cache.telemetry.predictor_overhead_ns += ov_ns;
                            let keys_pref: Vec<ExpertKey> = preds
                                .into_iter()
                                .map(|e| ExpertKey::new(tl, e as usize))
                                .filter(|k| !cache.contains(k))
                                .collect();
                            if !keys_pref.is_empty() {
                                cache.telemetry.prefetch_issued += pager.enqueue_prefetch(&keys_pref);
                            }
                        }
                    }
                }
                PagingPolicy::Oracle { lookahead } => {
                    let tl = l + *lookahead;
                    if tl < n_layers {
                        if let Some(fut_exps) = tok.layer_experts.get(tl) {
                            let keys_pref: Vec<ExpertKey> = fut_exps
                                .iter()
                                .map(|&e| ExpertKey::new(tl, e as usize))
                                .filter(|k| !cache.contains(k))
                                .collect();
                            if !keys_pref.is_empty() {
                                cache.telemetry.prefetch_issued += pager.enqueue_prefetch(&keys_pref);
                            }
                        }
                    }
                }
                PagingPolicy::Lru | PagingPolicy::Lfu => {}
            }

            // Simulate measured Metal GPU layer compute time so async prefetch genuinely overlaps I/O!
            if layer_compute_overlap_us > 0 {
                let ct = Instant::now();
                let target_ns = layer_compute_overlap_us * 1000;
                while (ct.elapsed().as_nanos() as u64) < target_ns {
                    std::hint::spin_loop();
                }
                cache.telemetry.total_compute_ns += target_ns;
            }

            for v in &mut recent_hist[l] {
                *v *= 0.75;
            }
            for &e in exps {
                if (e as usize) < n_experts {
                    recent_hist[l][e as usize] = (recent_hist[l][e as usize] + 1.0).min(2.0);
                }
            }
        }
        cache.telemetry.tokens_processed += 1;
        let _ = pos;
    }

    cache.finalize_telemetry(&pager);
    cache.telemetry.total_wall_ns = wall_t0.elapsed().as_nanos() as u64;
    Ok(cache.telemetry)
}

/// Builds a compact, mathematically valid synthetic `SOMM01` bottle on disk for unit tests,
/// parity verification, and co-activation repacking validation.
pub fn write_synthetic_sommelier_bottle(
    out_path: &Path,
    arch: &SommelierArchConfig,
) -> Result<SommelierHeader> {
    use crate::cellar::{BottleSize, Quantization, DEFAULT_VINTAGE};
    use solid_pinot_core::quantize_f32_to_q4_0;

    let tok_data = PinotTokenizerData::solid_default();
    let mut rng = 0x534F_4D4D_3031_CAFEu64;
    let mut make_f32 = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    };
    let f32_bytes = |vals: &[f32]| -> Vec<u8> {
        let mut b = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    };

    let d = arch.dim;
    let hd = arch.moe_intermediate_size;
    let qd = arch.q_dim();
    let kvd = arch.kv_dim();
    let vs = arch.vocab_size;

    let mut resident_blob = Vec::new();
    let mut resident_tensors = Vec::new();
    let mut push_res = |name: String, shape: Vec<usize>, dtype: TensorStorageDtype, data: Vec<u8>| {
        while resident_blob.len() % 16 != 0 {
            resident_blob.push(0);
        }
        let offset = resident_blob.len();
        let byte_len = data.len();
        resident_blob.extend_from_slice(&data);
        resident_tensors.push(TensorEntry {
            name,
            shape,
            dtype,
            offset,
            byte_len,
        });
    };

    let sc = 0.25 / (d as f32).sqrt();
    let is_qnext = arch.has_linear_attn();
    push_res("token_emb".into(), vec![vs, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(vs * d, sc)));
    for l in 0..arch.n_layers {
        push_res(format!("layers.{l}.attn_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&vec![1.0; d]));
        if arch.is_linear_attn_layer(l) {
            let cdim = arch.linear_conv_dim();
            let vdim = arch.linear_val_dim();
            let nv = arch.linear_num_value_heads;
            let dv = arch.linear_value_head_dim;
            let k_conv = arch.linear_conv_kernel_dim.max(1);
            push_res(format!("layers.{l}.w_qkv"), vec![cdim, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(cdim * d, sc)));
            push_res(format!("layers.{l}.w_z"), vec![vdim, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(vdim * d, sc)));
            push_res(format!("layers.{l}.w_b"), vec![nv, d], TensorStorageDtype::F32, f32_bytes(&make_f32(nv * d, sc)));
            push_res(format!("layers.{l}.w_a"), vec![nv, d], TensorStorageDtype::F32, f32_bytes(&make_f32(nv * d, sc)));
            push_res(format!("layers.{l}.lin_conv1d"), vec![cdim, k_conv], TensorStorageDtype::F32, f32_bytes(&make_f32(cdim * k_conv, 0.2)));
            push_res(format!("layers.{l}.lin_a_log"), vec![nv], TensorStorageDtype::F32, f32_bytes(&vec![-1.0; nv]));
            push_res(format!("layers.{l}.lin_dt_bias"), vec![nv], TensorStorageDtype::F32, f32_bytes(&vec![-0.5; nv]));
            push_res(format!("layers.{l}.lin_norm"), vec![dv], TensorStorageDtype::F32, f32_bytes(&vec![1.0; dv]));
            push_res(format!("layers.{l}.w_o"), vec![d, vdim], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(d * vdim, sc)));
        } else {
            push_res(format!("layers.{l}.w_q"), vec![qd, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(qd * d, sc)));
            if is_qnext {
                push_res(format!("layers.{l}.w_q_gate"), vec![qd, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(qd * d, sc)));
            }
            push_res(format!("layers.{l}.w_k"), vec![kvd, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(kvd * d, sc)));
            push_res(format!("layers.{l}.w_v"), vec![kvd, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(kvd * d, sc)));
            push_res(format!("layers.{l}.w_o"), vec![d, qd], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(d * qd, sc)));
            if arch.qk_norm_mode == QkNormMode::PerHead {
                push_res(format!("layers.{l}.q_norm"), vec![arch.head_dim], TensorStorageDtype::F32, f32_bytes(&vec![1.0; arch.head_dim]));
                push_res(format!("layers.{l}.k_norm"), vec![arch.head_dim], TensorStorageDtype::F32, f32_bytes(&vec![1.0; arch.head_dim]));
            }
        }
        push_res(format!("layers.{l}.ffn_norm"), vec![d], TensorStorageDtype::F32, f32_bytes(&vec![1.0; d]));
        push_res(format!("layers.{l}.router"), vec![arch.n_experts, d], TensorStorageDtype::F32, f32_bytes(&make_f32(arch.n_experts * d, 0.35)));
        if arch.shared_expert_intermediate_size > 0 {
            let shd = arch.shared_expert_intermediate_size;
            push_res(format!("layers.{l}.shared_gate"), vec![shd, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(shd * d, sc)));
            push_res(format!("layers.{l}.shared_up"), vec![shd, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(shd * d, sc)));
            push_res(format!("layers.{l}.shared_down"), vec![d, shd], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(d * shd, sc)));
            push_res(format!("layers.{l}.shared_expert_gate"), vec![1, d], TensorStorageDtype::F32, f32_bytes(&make_f32(d, sc)));
        }
    }
    push_res("final_norm".into(), vec![d], TensorStorageDtype::F32, f32_bytes(&vec![1.0; d]));
    if !arch.tied_lm_head {
        push_res("lm_head".into(), vec![vs, d], TensorStorageDtype::Q4_0, quantize_f32_to_q4_0(&make_f32(vs * d, sc)));
    }

    // Build all expert slabs
    let mut slabs: Vec<(ExpertIndexEntry, Vec<u8>)> = Vec::with_capacity(arch.total_experts());
    for l in 0..arch.n_layers {
        for e in 0..arch.n_experts {
            let g = quantize_f32_to_q4_0(&make_f32(hd * d, sc));
            let u = quantize_f32_to_q4_0(&make_f32(hd * d, sc));
            let dn = quantize_f32_to_q4_0(&make_f32(d * hd, sc));
            let mut combined = Vec::with_capacity(g.len() + u.len() + dn.len());
            combined.extend_from_slice(&g);
            combined.extend_from_slice(&u);
            combined.extend_from_slice(&dn);
            let mut h = Sha256::new();
            h.update(&combined);
            let sha_pfx = hex::encode(&h.finalize()[..8]);
            slabs.push((
                ExpertIndexEntry {
                    layer_id: l as u16,
                    expert_id: e as u16,
                    file_offset: 0,
                    byte_len: combined.len() as u64,
                    gate_len: g.len() as u32,
                    up_len: u.len() as u32,
                    down_len: dn.len() as u32,
                    quant_tier: ExpertQuantTier::Q4_0,
                    activation_freq: 0.0,
                    cluster_id: 0,
                    disk_order: e as u32,
                    sha256_prefix: sha_pfx,
                    p3_file_offset: 0,
                    p3_byte_len: 0,
                    p4_file_offset: 0,
                    p4_byte_len: 0,
                },
                combined,
            ));
        }
    }

    let info = BottleInfo {
        id: "sommelier-proto:2026-q4".into(),
        size: BottleSize::Malbec,
        vintage: DEFAULT_VINTAGE.into(),
        version: Some("0.1.0".into()),
        variant: None,
        params_millions: 1,
        approx_q4_mb: 1,
        quantization: Quantization::Q4_0,
        vocab_size: vs as u32,
        context_length: arch.max_seq_len as u32,
        sha256: String::new(),
    };

    let mut header = SommelierHeader {
        info,
        arch: arch.clone(),
        tokenizer: tok_data,
        resident_base_offset: 0,
        resident_byte_len: resident_blob.len() as u64,
        resident_tensors,
        expert_index: slabs.iter().map(|(e, _)| e.clone()).collect(),
        affinity: ExpertAffinityTable::default(),
        clustered_layout: false,
        grexie_signature: None,
        pbp4_gamma_q2: default_pbp4_gamma_q2(),
        pbp4_gamma_q3: default_pbp4_gamma_q3(),
        pbp4_p2_section_offset: 0,
        pbp4_p3_section_offset: 0,
        pbp4_p4_section_offset: 0,
    };

    let mut header_bytes = Vec::new();
    for _ in 0..3 {
        let est = 12 + header_bytes.len().max(4096) as u64;
        let res_off = align_up(est, SOMMELIER_PAGE_ALIGN);
        header.resident_base_offset = res_off;
        let mut cursor = align_up(res_off + header.resident_byte_len, SOMMELIER_PAGE_ALIGN);
        for ent in &mut header.expert_index {
            ent.file_offset = cursor;
            cursor = align_up(cursor + ent.byte_len, SOMMELIER_PAGE_ALIGN);
        }
        header_bytes = serde_json::to_vec(&header)?;
        if 12 + (header_bytes.len() as u64) <= res_off {
            break;
        }
    }

    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(out_path)?;
    f.write_all(SOMMELIER_MAGIC)?;
    f.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
    f.write_all(&header_bytes)?;
    write_zero_pad(&mut f, header.resident_base_offset)?;
    f.write_all(&resident_blob)?;
    for (ent, (_, payload)) in header.expert_index.iter().zip(slabs.iter()) {
        write_zero_pad(&mut f, ent.file_offset)?;
        f.write_all(payload)?;
    }
    f.flush()?;
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sommelier_end_to_end_parity_clustering_and_5_policy_telemetry() {
        let dir = std::env::temp_dir().join("pinot_sommelier_unit_test");
        let _ = std::fs::create_dir_all(&dir);
        let raw_path = dir.join("proto_raw.pinot");
        let clus_path = dir.join("proto_clustered.pinot");

        let tok_data = PinotTokenizerData::solid_default();
        let tok = crate::tokenizer::PinotTokenizer::from_data(&tok_data);
        let arch = SommelierArchConfig::tiny_test_config(tok.vocab_size(), 4, 16, 4);
        write_synthetic_sommelier_bottle(&raw_path, &arch).unwrap();

        let eng = SommelierEngine::open(&raw_path, false).unwrap();
        let prompt_tokens: Vec<u32> = (8..40).map(|x| (x % (arch.vocab_size as u32 - 10)) + 8).collect();

        // 1. Collect real trace + train Firewater-derived predictor + repack clustered layout
        let (_ref_logits, trace, ref_tel) = eng
            .forward_tokens_paged(
                &prompt_tokens,
                "unit_coding",
                PagingPolicy::Lru,
                arch.total_experts(),
                None,
                None,
            )
            .unwrap();
        assert_eq!(ref_tel.tokens_processed, prompt_tokens.len());
        let loc = trace.compute_locality_stats();
        assert!(loc.total_activations == prompt_tokens.len() * arch.n_layers * arch.top_k);

        let pred = FirewaterExpertPredictor::train_from_traces(
            &[&trace],
            arch.n_layers,
            arch.n_experts,
            1,
            64,
            4,
        );
        let pred_path = dir.join("proto_pred.bin");
        pred.save_binary(&pred_path).unwrap();
        let pred_reloaded = FirewaterExpertPredictor::load_binary(&pred_path).unwrap();
        assert_eq!(pred.param_count(), pred_reloaded.param_count());

        let repacked_hdr = repack_sommelier_clustered(&raw_path, &clus_path, &[&trace], 2).unwrap();
        assert!(repacked_hdr.clustered_layout);
        assert!(!repacked_hdr.affinity.cross_layer_transitions.is_empty());

        // 2. Verify EXACT authoritative routing & numerical parity across bounded cache policies!
        let clus_eng = SommelierEngine::open(&clus_path, false).unwrap();
        let cap = 20; // < 32% of 64 total experts -> forces heavy paging & eviction!
        for pol in [
            PagingPolicy::Lru,
            PagingPolicy::Lfu,
            PagingPolicy::MarkovTransition { lookahead: 1, prefetch_k: 4 },
            PagingPolicy::FirewaterPredictor { lookahead: 1, prefetch_k: 4 },
            PagingPolicy::Oracle { lookahead: 1 },
        ] {
            let parity = clus_eng
                .verify_parity(&prompt_tokens[..12], pol.clone(), cap, Some(&pred_reloaded))
                .unwrap();
            assert!(
                parity.routing_exact_match,
                "authoritative routing altered under {:?}",
                pol
            );
            assert!(
                parity.top1_token_exact_match && parity.max_abs_logit_diff < 1e-5,
                "parity mismatch under {:?}: diff={}",
                pol,
                parity.max_abs_logit_diff
            );
        }

        // 3. Verify 5-policy real-IO benchmark & exact byte/hit invariants
        let somm_clus = SommelierFile::open(&clus_path, false).unwrap();
        let lru_tel = benchmark_trace_real_io(&somm_clus, &trace, PagingPolicy::Lru, cap, 20, None).unwrap();
        let ora_tel = benchmark_trace_real_io(
            &somm_clus,
            &trace,
            PagingPolicy::Oracle { lookahead: 1 },
            cap,
            20,
            None,
        )
        .unwrap();
        assert!(
            ora_tel.byte_hit_rate() >= lru_tel.byte_hit_rate(),
            "Oracle byte hit rate ({:.3}) should beat or equal LRU ({:.3})",
            ora_tel.byte_hit_rate(),
            lru_tel.byte_hit_rate()
        );
        assert!(lru_tel.bytes_hit + lru_tel.bytes_miss > 0);
        assert!(ora_tel.prefetch_used <= ora_tel.prefetch_issued);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sommelier_progressive_guard_enforces_authoritative_verification() {
        let dir = std::env::temp_dir().join(format!("somm_prog_guard_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let raw_path = dir.join("proto.pinot");
        let arch = SommelierArchConfig::tiny_test_config(264, 2, 8, 2);
        write_synthetic_sommelier_bottle(&raw_path, &arch).unwrap();

        // 1. Failing guard (e.g. missing unverified cold expert) MUST return Err, never substitute!
        let f_block = SommelierFile::open(&raw_path, false)
            .unwrap()
            .with_progressive_guard(Arc::new(|off, len| {
                bail!("piece covering {off}..+{} not yet verified", len)
            }));
        assert!(f_block.read_expert_slab(ExpertKey::new(0, 3), true).is_err());

        // 2. Passing guard is invoked with exact (file_offset, byte_len) before authoritative read!
        let seen = Arc::new(Mutex::new(Vec::<(u64, u64)>::new()));
        let seen_c = seen.clone();
        let f_ok = SommelierFile::open(&raw_path, false)
            .unwrap()
            .with_progressive_guard(Arc::new(move |off, len| {
                seen_c.lock().unwrap().push((off, len));
                Ok(())
            }));
        let ent = f_ok.expert_entry(ExpertKey::new(1, 5)).unwrap().clone();
        let slab = f_ok.read_expert_slab(ExpertKey::new(1, 5), true).unwrap();
        assert_eq!(slab.byte_len(), ent.byte_len as usize);
        assert_eq!(*seen.lock().unwrap(), vec![(ent.file_offset, ent.byte_len)]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sommelier_self_adjusting_escape_controller_adapts_and_recovers() {
        let sa = SelfAdjustingEscapeConfig {
            recovery_tokens: 4,
            min_dwell_tokens: 2,
            hysteresis_ema: 0.5,
            ..SelfAdjustingEscapeConfig::default()
        };
        let base = SommelierRoutingConfig::self_adjusting_adaptive(8, 2, 0.92, 4, 0.85, sa.clone());
        let mut ctrl = SommelierQualityController::new(sa);
        assert!((ctrl.current_threshold() - 0.35).abs() < 1e-5);

        // 1. Predictable boilerplate tokens -> tightens threshold upward (more restrictive!)
        for tok in 10u32..17 {
            ctrl.observe_token_stats(tok, 0.94, 0.06);
        }
        assert!(
            ctrl.current_threshold() > 0.55,
            "expected tighter threshold on boilerplate, got {}",
            ctrl.current_threshold()
        );

        // 2. Repeated pure code/JSON closing braces `}` -> IGNORED (no false positive!)
        for _ in 0..4 {
            ctrl.observe_token_stats_lexical(500, false, 0.92, 0.08);
        }
        assert!(!ctrl.in_transparent_recovery());
        assert!(ctrl.telemetry().syntax_repeats_ignored >= 1);

        // 3. Uncertain tokens -> after EMA hysteresis + dwell, relaxes permissively
        for tok in 20u32..28 {
            ctrl.observe_token_stats(tok, 0.22, 0.68);
        }
        assert!(
            ctrl.current_threshold() <= 0.30,
            "expected permissive threshold on uncertain tokens, got {}",
            ctrl.current_threshold()
        );

        // 4. Genuine lexical repetition loop detected -> restores full Transparent routing!
        ctrl.observe_token_stats_lexical(99, true, 0.90, 0.08);
        ctrl.observe_token_stats_lexical(99, true, 0.90, 0.08);
        ctrl.observe_token_stats_lexical(99, true, 0.90, 0.08);
        assert!(ctrl.in_transparent_recovery());
        assert!(ctrl.effective_routing_cfg(&base).is_transparent());

        // 5. Stable generation resumes -> exits recovery & gradually re-tightens restriction!
        for tok in 100u32..118 {
            ctrl.observe_token_stats(tok, 0.94, 0.06);
        }
        assert!(!ctrl.in_transparent_recovery());
        let eff = ctrl.effective_routing_cfg(&base);
        assert!(!eff.is_transparent());
        assert!(eff.escape_out_mass_threshold >= 0.30);
        let tel = ctrl.telemetry();
        assert_eq!(tel.repetition_detections, 1);
        assert!(tel.predictable_tightens > 0 && tel.uncertain_relaxes > 0);
    }

    #[test]
    fn sommelier_per_layer_reserved_and_cache_aware_spec_prevent_thrashing() {
        // 1. Verify CacheAwareSpecController stops extending draft before thrashing layer cache
        let mut ctrl_tight = CacheAwareSpecController::new(48, 10, 1920 * 1024, 1536, 220.0);
        let k_tight = ctrl_tight.choose_k(16, 0.45);
        let mut ctrl_wide = CacheAwareSpecController::new(48, 10, 1920 * 1024, 6144, 220.0);
        let k_wide = ctrl_wide.choose_k(16, 0.85);
        assert!(
            k_tight < k_wide && k_tight <= 4,
            "tight cache should cap speculation length (got tight={k_tight}, wide={k_wide})"
        );

        // 2. Verify Per-Layer Reserved Capacity rescues cyclic cross-layer scan thrashing!
        let dir = std::env::temp_dir().join(format!("somm_per_layer_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("cyclic.pinot");
        let arch = SommelierArchConfig::tiny_test_config(264, 4, 16, 2);
        write_synthetic_sommelier_bottle(&path, &arch).unwrap();
        let file = SommelierFile::open(&path, false).unwrap();
        let pager = AsyncExpertPager::new(&file, false);

        // 4 layers, 24 global slots = 6/layer. Each step touches 4 persistent hot experts + 3 rotating cold experts = 7/layer (28 > 24 global!)
        let mut c_global = SommelierSlabCache::new(24, PagingPolicy::Lru, 64, arch.expert_q4_bytes(), false, false, "g", 0, 0);
        c_global.set_partition_strategy(CachePartitionStrategy::GlobalLru, 16, None);

        let mut c_perlayer = SommelierSlabCache::new(24, PagingPolicy::Lru, 64, arch.expert_q4_bytes(), false, false, "p", 0, 0);
        c_perlayer.set_partition_strategy(CachePartitionStrategy::PerLayerReserved { n_layers: 4 }, 16, None);

        for step in 0usize..12 {
            for l in 0usize..4 {
                let c0 = 4 + ((step * 3) % 12);
                let c1 = 4 + ((step * 3 + 1) % 12);
                let c2 = 4 + ((step * 3 + 2) % 12);
                let keys = vec![
                    ExpertKey::new(l, 0),
                    ExpertKey::new(l, 1),
                    ExpertKey::new(l, 2),
                    ExpertKey::new(l, 3),
                    ExpertKey::new(l, c0),
                    ExpertKey::new(l, c1),
                    ExpertKey::new(l, c2),
                ];
                let _ = c_global.fetch_layer_experts(&keys, &pager).unwrap();
                let _ = c_perlayer.fetch_layer_experts(&keys, &pager).unwrap();
            }
        }
        assert!(
            c_perlayer.telemetry.byte_hit_rate() > c_global.telemetry.byte_hit_rate() + 0.15,
            "PerLayerReserved ({:.3}) should beat GlobalLru ({:.3}) under cyclic multi-layer scans!",
            c_perlayer.telemetry.byte_hit_rate(),
            c_global.telemetry.byte_hit_rate()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sommelier_zero_overflow_scratch_bypass_and_tiered_q2_repack() {
        let dir = std::env::temp_dir().join(format!("somm_v7_unit_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let raw_path = dir.join("base_q4.pinot");
        let tiered_path = dir.join("tiered_q4_q2.pinot");
        let arch = SommelierArchConfig::tiny_test_config(264, 4, 16, 4);
        write_synthetic_sommelier_bottle(&raw_path, &arch).unwrap();

        // 1. Verify Zero-Overflow Scratch-Stream Bypass strictly prevents cross-layer eviction!
        let file = SommelierFile::open(&raw_path, false).unwrap();
        let pager = AsyncExpertPager::new(&file, false);
        // 4 layers, 16 Q4-equiv slots => layer_cap = 4 Q4 experts (8 units) per layer
        let mut cache = SommelierSlabCache::new(
            16,
            PagingPolicy::Lru,
            64,
            arch.expert_q4_bytes(),
            false,
            false,
            "bypass_test",
            0,
            0,
        );
        cache.set_partition_strategy(CachePartitionStrategy::PerLayerReserved { n_layers: 4 }, 16, None);

        // Warm all 4 layers with 4 hot experts each (filling 100% of each layer's 4-slot cap)
        for l in 0..4 {
            let warm: Vec<(ExpertKey, usize)> = (0..4).map(|e| (ExpertKey::new(l, e), 2)).collect();
            let eph = cache.fetch_layer_experts_with_bypass(&warm, &pager).unwrap();
            assert!(eph.is_empty());
        }
        // Now hit Layer 0 with a k=16 speculative verify burst touching 12 unique experts (> cap=4)!
        let burst: Vec<(ExpertKey, usize)> = (0..12)
            .map(|e| (ExpertKey::new(0, e), if e < 4 { 4 } else { 1 }))
            .collect();
        let eph = cache.fetch_layer_experts_with_bypass(&burst, &pager).unwrap();
        assert_eq!(eph.len(), 8, "expected exactly 8 overflow slabs to bypass into scratch");
        assert_eq!(cache.telemetry.scratch_bypass_experts, 8);
        // Layers 1, 2, 3 MUST have ZERO cross-layer evictions!
        for l in 1..4 {
            for e in 0..4 {
                assert!(
                    cache.contains(&ExpertKey::new(l, e)),
                    "layer {l} hot expert {e} was evicted by layer 0 burst!"
                );
            }
        }
        assert!(cache.current_units <= cache.capacity_units);

        // 2. Verify Asymmetric Tiered Precision repack (25% Hot Q4_0 + 75% Cold Q2_G64) + 2x Q2 cache density!
        let (_hdr, rep) =
            repack_sommelier_tiered_precision(&raw_path, &tiered_path, &[], 0.25, 2).unwrap();
        assert_eq!(rep.q4_hot_experts, 16);
        assert_eq!(rep.q2_cold_experts, 48);
        assert!(
            rep.compression_ratio > 1.55 && rep.compression_ratio < 1.65,
            "expected ~1.60x expert compression at 25% Q4 + 75% Q2, got {:.3}",
            rep.compression_ratio
        );

        let tiered_file = SommelierFile::open(&tiered_path, false).unwrap();
        let tiered_pager = AsyncExpertPager::new(&tiered_file, false);
        // In the SAME 16-Q4-equiv RAM budget (4 Q4-equiv/layer = 8 units/layer),
        // Layer 0 can hold 8 Q2_0 cold experts simultaneously (2.0x capacity)!
        let mut tcache = SommelierSlabCache::new(
            16,
            PagingPolicy::Lru,
            64,
            arch.expert_q4_bytes(),
            true,
            false,
            "tiered_test",
            0,
            0,
        );
        tcache.set_partition_strategy(CachePartitionStrategy::PerLayerReserved { n_layers: 4 }, 16, None);
        let q2_keys_l0: Vec<(ExpertKey, usize)> = tiered_file
            .header
            .expert_index
            .iter()
            .filter(|e| e.layer_id == 0 && e.quant_tier == ExpertQuantTier::Q2_0)
            .take(8)
            .map(|e| (e.key(), 1))
            .collect();
        assert_eq!(q2_keys_l0.len(), 8);
        let eph_q2 = tcache.fetch_layer_experts_with_bypass(&q2_keys_l0, &tiered_pager).unwrap();
        assert!(eph_q2.is_empty(), "all 8 Q2_0 slabs must fit inside 4-Q4-equiv layer cap!");
        for &(k, _) in &q2_keys_l0 {
            assert!(tcache.contains(&k));
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sommelier_v9_pbp4_repack_dynamic_promote_demote_and_context_budgeter() {
        let dir = std::env::temp_dir().join(format!(
            "sommelier_v9_pbp4_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let raw_path = dir.join("raw_q4.pinot");
        let pbp4_path = dir.join("v9_pbp4.pinot");

        // 4 layers x 8 experts, dim=64, hd=64, top_k=2
        let arch = SommelierArchConfig::tiny_test_config(64, 4, 8, 2);
        write_synthetic_sommelier_bottle(&raw_path, &arch).unwrap();

        // 1. Repack Q4_0 -> PBP4_G64 (progressive sections: P2 < P3 < P4, 0.90x total size!)
        let (hdr, rep) =
            repack_sommelier_pbp4(&raw_path, &pbp4_path, None, [0.45, 0.40, 0.15], 0.90, 0.96)
                .unwrap();
        assert!(hdr.is_pbp4());
        assert_eq!(rep.total_experts, 32);
        assert!(hdr.pbp4_p2_section_offset < hdr.pbp4_p3_section_offset);
        assert!(hdr.pbp4_p3_section_offset < hdr.pbp4_p4_section_offset);
        // PBP4 total is 36 B/64 vs Q4_0 40 B/64 -> compression_ratio == 40/36 = 1.1111x!
        assert!(
            (rep.compression_ratio - (40.0 / 36.0)).abs() < 1e-3,
            "expected exact 1.1111x compression, got {:.4}",
            rep.compression_ratio
        );

        // 2. Verify CPU execution across FixedLevel(2), FixedLevel(3), FixedLevel(4) approaches Q4_0 monotonically!
        let q4_eng = SommelierEngine::open(&raw_path, false).unwrap();
        let pbp4_eng = SommelierEngine::open(&pbp4_path, false).unwrap();
        let prompt = vec![3u32, 7, 11, 5, 3, 7, 11, 5];
        let (q4_logits, _, _) = q4_eng
            .forward_tokens_paged(&prompt, "q4_ref", PagingPolicy::Lru, 32, None, None)
            .unwrap();
        let (l2_logits, tel2) = pbp4_eng
            .forward_tokens_pbp4(&prompt, Pbp4PrecisionMode::FixedLevel(2), 32)
            .unwrap();
        let (l3_logits, tel3) = pbp4_eng
            .forward_tokens_pbp4(&prompt, Pbp4PrecisionMode::FixedLevel(3), 32)
            .unwrap();
        let (l4_logits, tel4) = pbp4_eng
            .forward_tokens_pbp4(&prompt, Pbp4PrecisionMode::FixedLevel(4), 32)
            .unwrap();

        let mse = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                / a.len().max(1) as f32
        };
        let mse2 = mse(&q4_logits, &l2_logits);
        let mse3 = mse(&q4_logits, &l3_logits);
        let mse4 = mse(&q4_logits, &l4_logits);
        assert!(
            mse4 <= mse3 && mse3 <= mse2,
            "expected monotonic PBP4 accuracy L4 ({mse4:.6}) <= L3 ({mse3:.6}) <= L2 ({mse2:.6})"
        );
        assert_eq!(tel2.pbp4.as_ref().unwrap().dispatches_l3, 0);
        assert_eq!(tel2.pbp4.as_ref().unwrap().dispatches_l4, 0);
        assert_eq!(tel3.pbp4.as_ref().unwrap().dispatches_l2, 0);
        assert_eq!(tel3.pbp4.as_ref().unwrap().dispatches_l4, 0);
        assert_eq!(tel4.pbp4.as_ref().unwrap().dispatches_l2, 0);
        assert_eq!(tel4.pbp4.as_ref().unwrap().dispatches_l3, 0);

        // 3. Verify Dynamic runtime promotion (L2 -> L3 -> L4) AND zero-I/O demotion (L4 -> L3 -> L2)!
        let dyn_pol = Pbp4DynamicPolicy {
            initial_level: 2,
            boundary_initial_level: 2,
            guard_boundary_layers: false,
            promote_p3_hits: 2,
            promote_p4_hits: 4,
            immediate_p3_weight: 0.99,
            immediate_p4_weight: 0.99,
            p3_pool_ratio: 0.5,
            p4_pool_ratio: 0.25,
        };
        let mut pcache = Pbp4DynamicCache::new(arch.clone(), Pbp4PrecisionMode::Dynamic(dyn_pol), 8, 3, 2);
        let k0 = ExpertKey::new(1, 0);
        let k1 = ExpertKey::new(1, 1);
        let k2 = ExpertKey::new(1, 2);
        // Hit 1: cold miss -> P2 only
        let p = pcache.plan_layer(&[(k0, 0.1)]);
        assert_eq!(p.experts[0].level, 2);
        assert_eq!(p.loads.len(), 1);
        assert_eq!(p.loads[0].plane, Pbp4Plane::P2);
        // Hit 2: runtime promote P2 -> P3 (reads ONLY P3 delta!)
        let p = pcache.plan_layer(&[(k0, 0.1)]);
        assert_eq!(p.experts[0].level, 3);
        assert_eq!(p.loads.len(), 1);
        assert_eq!(p.loads[0].plane, Pbp4Plane::P3);
        assert_eq!(pcache.telemetry.promotions_l2_to_l3, 1);
        // Hit 3: stays at P3 with ZERO disk reads!
        let p = pcache.plan_layer(&[(k0, 0.1)]);
        assert_eq!(p.experts[0].level, 3);
        assert!(p.loads.is_empty());
        // Hit 4: runtime promote P3 -> P4 (reads ONLY P4 delta!)
        let p = pcache.plan_layer(&[(k0, 0.1)]);
        assert_eq!(p.experts[0].level, 4);
        assert_eq!(p.loads.len(), 1);
        assert_eq!(p.loads[0].plane, Pbp4Plane::P4);
        assert_eq!(pcache.telemetry.promotions_l3_to_l4, 1);
        // Promote k1 and k2 to P4 (p4_cap=2 -> MUST trigger zero-I/O P4->P3 demotion of coldest P4!)
        for _ in 0..4 {
            pcache.plan_layer(&[(k1, 0.1)]);
            pcache.plan_layer(&[(k2, 0.1)]);
        }
        assert!(
            pcache.telemetry.demotions_l4_to_l3 >= 1,
            "expected zero-I/O L4->L3 demotion under P4 pool pressure"
        );
        // Context-growth shrink: shed P4 completely -> zero-I/O context demotions!
        pcache.set_active_caps(8, 2, 0);
        assert!(pcache.telemetry.context_demotions_l4_to_l3 >= 1);
        assert_eq!(pcache.active_caps(), (8, 2, 0));
        // Next hit on k2 must NOT re-promote to P4 while active_p4_cap == 0!
        let p = pcache.plan_layer(&[(k2, 0.1)]);
        assert!(p.experts[0].level <= 3);

        // 4. Verify ContextMemoryBudgeter monotonic budget shrinking & hierarchical P4->P3->P2 chunk shedding!
        let mut amarone_like = SommelierArchConfig::tiny_test_config(151_936, 48, 512, 10);
        amarone_like.dim = 2048;
        amarone_like.moe_intermediate_size = 512;
        amarone_like.n_heads = 16;
        amarone_like.n_kv_heads = 2;
        amarone_like.head_dim = 256;
        amarone_like.full_attention_interval = 4;
        amarone_like.linear_num_key_heads = 16;
        amarone_like.linear_num_value_heads = 32;
        amarone_like.linear_key_head_dim = 128;
        amarone_like.linear_value_head_dim = 128;
        amarone_like.linear_conv_kernel_dim = 4;

        let base_budget = 2560 * amarone_like.expert_q4_bytes(); // 4.686 GiB
        let b256 = ContextMemoryBudgeter::plan_budget(&amarone_like, base_budget, 256, 8, true, 0);
        let b512 = ContextMemoryBudgeter::plan_budget(&amarone_like, base_budget, 512, 8, true, 0);
        let b1224 = ContextMemoryBudgeter::plan_budget(&amarone_like, base_budget, 1224, 8, true, 0);
        let b4096 = ContextMemoryBudgeter::plan_budget(&amarone_like, base_budget, 4096, 8, true, 0);
        let b16384 = ContextMemoryBudgeter::plan_budget(&amarone_like, base_budget, 16384, 8, true, 0);
        assert_eq!(b256.reclaim_target_bytes, 0);
        assert_eq!(b512.reclaim_target_bytes, 0);
        assert!(b1224.reclaim_target_bytes >= 200 * 1024 * 1024);
        assert!(b4096.effective_slab_budget_bytes < b1224.effective_slab_budget_bytes);
        assert!(b16384.effective_slab_budget_bytes < b4096.effective_slab_budget_bytes);

        let p2_chunks = [800u64 << 20, 800 << 20, 800 << 20, 800 << 20];
        let p3_chunks = [500u64 << 20, 500 << 20];
        let p4_chunks = [200u64 << 20, 200 << 20];
        // Reclaiming 150 MiB sheds ONLY 1 P4 chunk (leaves P3 and P2 100% intact!)
        let (k2, k3, k4, rec) =
            ContextMemoryBudgeter::plan_pbp4_chunk_shed(150 << 20, &p2_chunks, &p3_chunks, &p4_chunks);
        assert_eq!((k2, k3, k4), (4, 2, 1));
        assert_eq!(rec, 200 << 20);
        // Reclaiming 600 MiB sheds both P4 chunks + 1 P3 chunk (leaves P2 100% intact!)
        let (k2, k3, k4, rec) =
            ContextMemoryBudgeter::plan_pbp4_chunk_shed(600 << 20, &p2_chunks, &p3_chunks, &p4_chunks);
        assert_eq!((k2, k3, k4), (4, 1, 0));
        assert_eq!(rec, 900 << 20);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
