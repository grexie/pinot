//! Decoder-only transformer inference engine for Pinot bottles (`Q4_0` and `F32`).
//!
//! Architecture:
//! - Pre-norm RMSNorm
//! - Grouped-Query Causal Self-Attention (GQA) with Rotary Positional Embeddings (RoPE)
//! - Per-session, per-layer KV cache
//! - SwiGLU Feed-Forward Network (`silu(gate) * up -> down`)
//! - Temperature / Top-K / Top-P (nucleus) sampling with deterministic seed support
//! - Capability-controlled `<|tool_call|>...<|end|>` parsing & allow-list enforcement

use crate::cellar::{
    dequantize_q4_0_to_f32, BottleInfo, PinotArchConfig, PinotBottle, TensorStorageDtype,
    Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE,
};
use crate::tokenizer::{PinotTokenizer, TOK_BOS, TOK_EOS};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::sync::Arc;

/// Capability-controlled tool declaration permitted for a Pinot session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub parameters_schema_json: String,
}

/// Autoregressive decoding parameters matching `solid:pinot/inference.generation-config`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub stop_sequences: Vec<String>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            seed: None,
            stop_sequences: Vec::new(),
        }
    }
}

/// Parsed and allow-list-verified tool call emitted by a Pinot session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Output produced by one Pinot generation turn.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationOutput {
    pub text: String,
    pub tokens_generated: u32,
    pub prompt_tokens: u32,
    pub finish_reason: String,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone)]
enum WeightMatrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    F16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    Q4_0 {
        rows: usize,
        cols: usize,
        blocks: Vec<u8>,
    },
}

impl WeightMatrix {
    fn from_entry_slice(
        name: &str,
        dtype: TensorStorageDtype,
        raw: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self> {
        match dtype {
            TensorStorageDtype::F32 => {
                if raw.len() != rows * cols * 4 {
                    bail!(
                        "tensor '{name}' F32 byte length {} != expected {}",
                        raw.len(),
                        rows * cols * 4
                    );
                }
                let data: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(Self::F32 { rows, cols, data })
            }
            TensorStorageDtype::F16 => {
                if raw.len() != rows * cols * 2 {
                    bail!(
                        "tensor '{name}' F16 byte length {} != expected {}",
                        raw.len(),
                        rows * cols * 2
                    );
                }
                let data: Vec<u16> = raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Ok(Self::F16 { rows, cols, data })
            }
            TensorStorageDtype::Q4_0 => Ok(Self::Q4_0 {
                rows,
                cols,
                blocks: raw.to_vec(),
            }),
        }
    }

    fn load(bottle: &PinotBottle, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let (entry, raw) = bottle.tensor(name)?;
        Self::from_entry_slice(name, entry.dtype, raw, rows, cols)
    }

    fn load_view(view: &crate::cellar::PinotBottleView<'_>, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let (entry, raw) = view.tensor(name)?;
        Self::from_entry_slice(name, entry.dtype, raw, rows, cols)
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                solid_pinot_core::matvec_f32_cpu(data, *rows, *cols, x, out);
            }
            Self::F16 { rows, cols, data } => {
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                solid_pinot_core::matvec_f16_cpu(data, *rows, *cols, x, out);
            }
            Self::Q4_0 { rows, cols, blocks } => {
                matvec_q4_0_cpu(blocks, *rows, *cols, x, out);
            }
        }
    }

    fn matmul_batch(&self, xs: &[f32], batch: usize, outs: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                solid_pinot_core::matmul_f32_batch_cpu(data, *rows, *cols, xs, batch, outs);
            }
            Self::F16 { rows, cols, data } => {
                solid_pinot_core::matmul_f16_batch_cpu(data, *rows, *cols, xs, batch, outs);
            }
            Self::Q4_0 { rows, cols, blocks } => {
                solid_pinot_core::matmul_q4_0_batch_cpu(blocks, *rows, *cols, xs, batch, outs);
            }
        }
    }

    fn lookup_row(&self, row_idx: usize, out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                let r = row_idx.min(rows.saturating_sub(1));
                out.copy_from_slice(&data[r * cols..(r + 1) * cols]);
            }
            Self::F16 { rows, cols, data } => {
                let r = row_idx.min(rows.saturating_sub(1));
                let row = &data[r * cols..(r + 1) * cols];
                for c in 0..*cols {
                    out[c] = solid_pinot_core::f16_to_f32(row[c]);
                }
            }
            Self::Q4_0 { rows, cols, blocks } => {
                let r = row_idx.min(rows.saturating_sub(1));
                let elem_start = r * cols;
                let blocks_per_row = cols.div_ceil(Q4_0_BLOCK_SIZE);
                if cols % Q4_0_BLOCK_SIZE == 0 {
                    let byte_off = r * blocks_per_row * Q4_0_BLOCK_BYTES;
                    let byte_len = blocks_per_row * Q4_0_BLOCK_BYTES;
                    if let Ok(row) = dequantize_q4_0_to_f32(&blocks[byte_off..byte_off + byte_len], *cols) {
                        out.copy_from_slice(&row);
                        return;
                    }
                }
                // General fallback when cols is not aligned to Q4_0_BLOCK_SIZE.
                let total = rows * cols;
                if let Ok(full) = dequantize_q4_0_to_f32(blocks, total) {
                    out.copy_from_slice(&full[elem_start..elem_start + cols]);
                }
            }
        }
    }
}

pub use solid_pinot_core::matvec_q4_0_cpu;

fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    half_split: bool,
) {
    let pos_f = pos as f32;
    if half_split {
        let half = head_dim / 2;
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let freq = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
                let (sin_a, cos_a) = (pos_f * freq).sin_cos();
                let v0 = vec[base + i];
                let v1 = vec[base + i + half];
                vec[base + i] = v0 * cos_a - v1 * sin_a;
                vec[base + i + half] = v1 * cos_a + v0 * sin_a;
            }
        }
    } else {
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in (0..head_dim).step_by(2) {
                let freq = 1.0 / theta.powf((i as f32) / (head_dim as f32));
                let angle = pos_f * freq;
                let (sin_a, cos_a) = angle.sin_cos();
                let v0 = vec[base + i];
                let v1 = vec[base + i + 1];
                vec[base + i] = v0 * cos_a - v1 * sin_a;
                vec[base + i + 1] = v0 * sin_a + v1 * cos_a;
            }
        }
    }
}

fn apply_head_rms_norm(vec: &mut [f32], n_heads: usize, head_dim: usize, w: &[f32], eps: f32) {
    for h in 0..n_heads {
        let slice = &mut vec[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = slice.iter().map(|&v| v * v).sum();
        let inv = 1.0 / (ss / (head_dim as f32) + eps).sqrt();
        for i in 0..head_dim {
            slice[i] = slice[i] * inv * w[i];
        }
    }
}

fn softmax_inplace(scores: &mut [f32]) {
    if scores.is_empty() {
        return;
    }
    let max_val = scores
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for s in scores.iter_mut() {
        *s = (*s - max_val).exp();
        sum += *s;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for s in scores.iter_mut() {
            *s *= inv;
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

struct TransformerLayer {
    attn_norm: Vec<f32>,
    w_q: WeightMatrix,
    b_q: Option<Vec<f32>>,
    w_k: WeightMatrix,
    b_k: Option<Vec<f32>>,
    w_v: WeightMatrix,
    b_v: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    w_o: WeightMatrix,
    ffn_norm: Vec<f32>,
    w_gate: WeightMatrix,
    w_up: WeightMatrix,
    w_down: WeightMatrix,
}

struct CpuWeights {
    token_emb: WeightMatrix,
    layers: Vec<TransformerLayer>,
    final_norm: Vec<f32>,
    lm_head: Option<WeightMatrix>,
}

enum ModelBackend {
    Cpu(CpuWeights),
    #[cfg(feature = "wgpu")]
    Gpu(Arc<crate::gpu_engine::PinotGpuModel>),
}

/// Loaded Pinot transformer model ready to spawn isolated KV-cached sessions.
pub struct PinotModel {
    pub info: BottleInfo,
    pub arch: PinotArchConfig,
    pub tokenizer: PinotTokenizer,
    backend: ModelBackend,
}

impl PinotModel {
    /// Instantiates a runnable `PinotModel` from a verified `PinotBottle`.
    /// Automatically uses native GPU acceleration (`Metal` / `Vulkan` / `DX12`) when the `wgpu`
    /// feature is enabled and a hardware GPU is available (set `PINOT_CPU=1` to force CPU).
    pub fn from_bottle(bottle: &PinotBottle) -> Result<Self> {
        #[cfg(feature = "wgpu")]
        {
            if let Ok(Some(gpu)) = crate::gpu_engine::PinotGpuModel::try_from_bottle(bottle) {
                let tokenizer = PinotTokenizer::from_data(&bottle.header.tokenizer);
                return Ok(Self {
                    info: bottle.header.info.clone(),
                    arch: bottle.header.arch.clone(),
                    tokenizer,
                    backend: ModelBackend::Gpu(Arc::new(gpu)),
                });
            }
        }
        Self::from_bottle_cpu(bottle)
    }

    /// Instantiates a runnable `PinotModel` from a verified `PinotBottle` with explicit GPU
    /// LM-head quantization (`KeepOriginal`, `Q8_0`, or `Q4_0`) for memory-bandwidth tuning
    /// and ultra-fast speculative draft models.
    #[cfg(feature = "wgpu")]
    pub fn from_bottle_with_lm_quant(
        bottle: &PinotBottle,
        lm_quant: crate::gpu_engine::LmHeadQuant,
    ) -> Result<Self> {
        if let Ok(Some(gpu)) =
            crate::gpu_engine::PinotGpuModel::try_from_bottle_with_lm_quant(bottle, lm_quant)
        {
            let tokenizer = PinotTokenizer::from_data(&bottle.header.tokenizer);
            return Ok(Self {
                info: bottle.header.info.clone(),
                arch: bottle.header.arch.clone(),
                tokenizer,
                backend: ModelBackend::Gpu(Arc::new(gpu)),
            });
        }
        Self::from_bottle_cpu(bottle)
    }

    /// Instantiates a runnable `PinotModel` from raw `.pinot` bytes with explicit GPU LM-head
    /// quantization (`KeepOriginal`, `Q8_0`, or `Q4_0`).
    #[cfg(feature = "wgpu")]
    pub fn from_bottle_bytes_with_lm_quant(
        raw: &[u8],
        lm_quant: crate::gpu_engine::LmHeadQuant,
    ) -> Result<Self> {
        let view = crate::cellar::PinotBottleView::from_bytes(raw)?;
        if let Ok(Some(gpu)) =
            crate::gpu_engine::PinotGpuModel::try_from_view_with_lm_quant(&view, lm_quant)
        {
            let tokenizer = PinotTokenizer::from_data(&view.header.tokenizer);
            return Ok(Self {
                info: view.header.info,
                arch: view.header.arch,
                tokenizer,
                backend: ModelBackend::Gpu(Arc::new(gpu)),
            });
        }
        Self::from_bottle_bytes(raw)
    }

    /// Streams a `.pinot` bottle from disk directly into GPU buffers via read-only `mmap`
    /// (zero heap copy of the multi-gigabyte file -> cuts peak 7B load RAM by ~50%!).
    #[cfg(feature = "wgpu")]
    pub fn from_path_with_lm_quant(
        path: &std::path::Path,
        lm_quant: crate::gpu_engine::LmHeadQuant,
    ) -> Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;
            unsafe extern "C" {
                fn mmap(
                    addr: *mut std::ffi::c_void,
                    len: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut std::ffi::c_void;
                fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
            }
            let file = std::fs::File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len > 0 {
                let ptr = unsafe {
                    mmap(
                        std::ptr::null_mut(),
                        len,
                        PROT_READ,
                        MAP_PRIVATE,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if ptr != MAP_FAILED && !ptr.is_null() {
                    let slice = unsafe { std::slice::from_raw_parts(ptr as *const u8, len) };
                    let res = Self::from_bottle_bytes_with_lm_quant(slice, lm_quant);
                    unsafe {
                        let _ = munmap(ptr, len);
                    }
                    return res;
                }
            }
        }
        let raw = std::fs::read(path)?;
        Self::from_bottle_bytes_with_lm_quant(&raw, lm_quant)
    }

    /// Instantiates a runnable `PinotModel` explicitly on CPU (bypassing GPU acceleration).
    pub fn from_bottle_cpu(bottle: &PinotBottle) -> Result<Self> {
        let arch = bottle.header.arch.clone();
        let d = arch.dim;
        let qd = arch.q_dim();
        let hd = arch.hidden_dim;
        let kvd = arch.kv_dim();
        let vs = arch.vocab_size;

        let token_emb = WeightMatrix::load(bottle, "token_emb", vs, d)?;
        let mut layers = Vec::with_capacity(arch.n_layers);
        for l in 0..arch.n_layers {
            layers.push(TransformerLayer {
                attn_norm: bottle.tensor_f32(&format!("layers.{l}.attn_norm"))?,
                w_q: WeightMatrix::load(bottle, &format!("layers.{l}.w_q"), qd, d)?,
                b_q: bottle.tensor_f32(&format!("layers.{l}.b_q")).ok(),
                w_k: WeightMatrix::load(bottle, &format!("layers.{l}.w_k"), kvd, d)?,
                b_k: bottle.tensor_f32(&format!("layers.{l}.b_k")).ok(),
                w_v: WeightMatrix::load(bottle, &format!("layers.{l}.w_v"), kvd, d)?,
                b_v: bottle.tensor_f32(&format!("layers.{l}.b_v")).ok(),
                q_norm: bottle.tensor_f32(&format!("layers.{l}.q_norm")).ok(),
                k_norm: bottle.tensor_f32(&format!("layers.{l}.k_norm")).ok(),
                w_o: WeightMatrix::load(bottle, &format!("layers.{l}.w_o"), d, qd)?,
                ffn_norm: bottle.tensor_f32(&format!("layers.{l}.ffn_norm"))?,
                w_gate: WeightMatrix::load(bottle, &format!("layers.{l}.w_gate"), hd, d)?,
                w_up: WeightMatrix::load(bottle, &format!("layers.{l}.w_up"), hd, d)?,
                w_down: WeightMatrix::load(bottle, &format!("layers.{l}.w_down"), d, hd)?,
            });
        }
        let final_norm = bottle.tensor_f32("final_norm")?;
        let lm_head = if arch.tied_lm_head && bottle.tensor("lm_head").is_err() {
            None
        } else {
            Some(WeightMatrix::load(bottle, "lm_head", vs, d)?)
        };
        let tokenizer = PinotTokenizer::from_data(&bottle.header.tokenizer);

        Ok(Self {
            info: bottle.header.info.clone(),
            arch,
            tokenizer,
            backend: ModelBackend::Cpu(CpuWeights {
                token_emb,
                layers,
                final_norm,
                lm_head,
            }),
        })
    }

    /// Instantiates a runnable `PinotModel` directly from raw `.pinot` bytes without copying
    /// the intermediate tensor payload (cuts peak RAM by ~33% in browser WebAssembly).
    pub fn from_bottle_bytes(raw: &[u8]) -> Result<Self> {
        let view = crate::cellar::PinotBottleView::from_bytes(raw)?;
        #[cfg(feature = "wgpu")]
        {
            if let Ok(Some(gpu)) = crate::gpu_engine::PinotGpuModel::try_from_view(&view) {
                let tokenizer = PinotTokenizer::from_data(&view.header.tokenizer);
                return Ok(Self {
                    info: view.header.info,
                    arch: view.header.arch,
                    tokenizer,
                    backend: ModelBackend::Gpu(Arc::new(gpu)),
                });
            }
        }
        let arch = view.header.arch.clone();
        let d = arch.dim;
        let qd = arch.q_dim();
        let hd = arch.hidden_dim;
        let kvd = arch.kv_dim();
        let vs = arch.vocab_size;

        let token_emb = WeightMatrix::load_view(&view, "token_emb", vs, d)?;
        let mut layers = Vec::with_capacity(arch.n_layers);
        for l in 0..arch.n_layers {
            layers.push(TransformerLayer {
                attn_norm: view.tensor_f32(&format!("layers.{l}.attn_norm"))?,
                w_q: WeightMatrix::load_view(&view, &format!("layers.{l}.w_q"), qd, d)?,
                b_q: view.tensor_f32(&format!("layers.{l}.b_q")).ok(),
                w_k: WeightMatrix::load_view(&view, &format!("layers.{l}.w_k"), kvd, d)?,
                b_k: view.tensor_f32(&format!("layers.{l}.b_k")).ok(),
                w_v: WeightMatrix::load_view(&view, &format!("layers.{l}.w_v"), kvd, d)?,
                b_v: view.tensor_f32(&format!("layers.{l}.b_v")).ok(),
                q_norm: view.tensor_f32(&format!("layers.{l}.q_norm")).ok(),
                k_norm: view.tensor_f32(&format!("layers.{l}.k_norm")).ok(),
                w_o: WeightMatrix::load_view(&view, &format!("layers.{l}.w_o"), d, qd)?,
                ffn_norm: view.tensor_f32(&format!("layers.{l}.ffn_norm"))?,
                w_gate: WeightMatrix::load_view(&view, &format!("layers.{l}.w_gate"), hd, d)?,
                w_up: WeightMatrix::load_view(&view, &format!("layers.{l}.w_up"), hd, d)?,
                w_down: WeightMatrix::load_view(&view, &format!("layers.{l}.w_down"), d, hd)?,
            });
        }
        let final_norm = view.tensor_f32("final_norm")?;
        let lm_head = if arch.tied_lm_head && view.tensor("lm_head").is_err() {
            None
        } else {
            Some(WeightMatrix::load_view(&view, "lm_head", vs, d)?)
        };
        let tokenizer = PinotTokenizer::from_data(&view.header.tokenizer);

        Ok(Self {
            info: view.header.info,
            arch,
            tokenizer,
            backend: ModelBackend::Cpu(CpuWeights {
                token_emb,
                layers,
                final_norm,
                lm_head,
            }),
        })
    }

    /// Human-readable active execution backend (e.g. `"Apple M2 (Metal)"` or `"CPU (NEON)"`).
    pub fn backend_name(&self) -> String {
        match &self.backend {
            ModelBackend::Cpu(_) => {
                #[cfg(target_arch = "aarch64")]
                {
                    "CPU (NEON)".to_string()
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    "CPU".to_string()
                }
            }
            #[cfg(feature = "wgpu")]
            ModelBackend::Gpu(g) => g.backend_label().to_string(),
        }
    }

    /// Short backend tag (`"metal"`, `"vulkan"`, `"dx12"`, `"cpu"`).
    pub fn backend_short(&self) -> &str {
        match &self.backend {
            ModelBackend::Cpu(_) => "cpu",
            #[cfg(feature = "wgpu")]
            ModelBackend::Gpu(g) => g.backend_short(),
        }
    }

    /// Returns true if this model is executing GPU-resident compute shaders.
    pub fn is_gpu(&self) -> bool {
        match &self.backend {
            ModelBackend::Cpu(_) => false,
            #[cfg(feature = "wgpu")]
            ModelBackend::Gpu(_) => true,
        }
    }
}

enum SessionBackend {
    Cpu {
        /// Per-layer K/V cache: `k_cache[layer][pos * kv_dim .. (pos+1) * kv_dim]`
        k_cache: Vec<Vec<f32>>,
        v_cache: Vec<Vec<f32>>,
    },
    #[cfg(feature = "wgpu")]
    Gpu(crate::gpu_engine::PinotGpuSession),
}

/// Isolated stateful generation session with per-layer KV cache and capability-controlled tools.
pub struct PinotSession {
    model: Arc<PinotModel>,
    state: SessionBackend,
    pos: usize,
    allowed_tools: Vec<ToolSpec>,
    allowed_tool_names: HashSet<String>,
    system_prompt: Option<String>,
    initialized_system: bool,
    needs_turn_close: bool,
    pending_prefix: String,
}

impl PinotSession {
    pub fn new(
        model: Arc<PinotModel>,
        system_prompt: Option<String>,
        tools: Vec<ToolSpec>,
    ) -> Self {
        let state = match &model.backend {
            ModelBackend::Cpu(_) => {
                let n_layers = model.arch.n_layers;
                let kv_cap = model.arch.max_seq_len * model.arch.kv_dim();
                SessionBackend::Cpu {
                    k_cache: vec![vec![0.0_f32; kv_cap]; n_layers],
                    v_cache: vec![vec![0.0_f32; kv_cap]; n_layers],
                }
            }
            #[cfg(feature = "wgpu")]
            ModelBackend::Gpu(g) => SessionBackend::Gpu(crate::gpu_engine::PinotGpuSession::new(g.clone())),
        };
        let allowed_tool_names = tools.iter().map(|t| t.name.clone()).collect();
        Self {
            model,
            state,
            pos: 0,
            allowed_tools: tools,
            allowed_tool_names,
            system_prompt,
            initialized_system: false,
            needs_turn_close: false,
            pending_prefix: String::new(),
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn model(&self) -> &Arc<PinotModel> {
        &self.model
    }

    /// O(1) KV-cache rollback to `new_pos` (used by speculative decoding upon draft rejection).
    /// Since both CPU and Metal GPU KV caches are causally indexed by `0..self.pos`,
    /// rolling back `self.pos` immediately discards speculative tail entries with zero copy.
    pub fn truncate_pos(&mut self, new_pos: usize) {
        if new_pos < self.pos {
            self.pos = new_pos;
        }
    }

    /// Single-token forward step returning ONLY the greedy argmax token ID.
    /// On Apple Metal / wgpu, executes 2-stage GPU argmax and reads back 4 bytes instead of
    /// `vocab_size * 4` bytes (608 KB on Qwen models).
    pub fn forward_token_argmax(&mut self, token: u32) -> Result<u32> {
        #[cfg(feature = "wgpu")]
        if let SessionBackend::Gpu(gpu) = &self.state {
            let id = gpu.forward_token_argmax(self.pos, token)?;
            self.pos += 1;
            return Ok(id);
        }
        let logits = self.forward_token(token)?;
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        Ok(best_idx as u32)
    }

    /// Single-pass batched speculative verification for `tokens` (`1..=8` tokens).
    /// Returns flattened `[tokens.len() * vocab_size]` logits and advances `self.pos += tokens.len()`.
    pub fn forward_tokens_verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 {
            return self.forward_token(tokens[0]);
        }
        #[cfg(feature = "wgpu")]
        if let SessionBackend::Gpu(gpu) = &self.state {
            let mut out = Vec::with_capacity(tokens.len() * self.model.arch.vocab_size);
            let mut idx = 0usize;
            while idx < tokens.len() {
                let end = (idx + crate::gpu_engine::GPU_VERIFY_MAX_BATCH).min(tokens.len());
                let chunk_logits = gpu.forward_tokens_verify_batch(self.pos, &tokens[idx..end])?;
                self.pos += end - idx;
                out.extend_from_slice(&chunk_logits);
                idx = end;
            }
            return Ok(out);
        }
        let mut out = Vec::with_capacity(tokens.len() * self.model.arch.vocab_size);
        for &tok in tokens {
            let l = self.forward_token(tok)?;
            out.extend_from_slice(&l);
        }
        Ok(out)
    }

    /// Single-pass batched greedy speculative verification for `tokens` (`1..=8` tokens).
    /// Computes GPU argmax for every verified position and reads back only `4 * tokens.len()` bytes.
    pub fn forward_tokens_verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() == 1 {
            return Ok(vec![self.forward_token_argmax(tokens[0])?]);
        }
        #[cfg(feature = "wgpu")]
        if let SessionBackend::Gpu(gpu) = &self.state {
            let mut out = Vec::with_capacity(tokens.len());
            let mut idx = 0usize;
            while idx < tokens.len() {
                let end = (idx + crate::gpu_engine::GPU_VERIFY_MAX_BATCH).min(tokens.len());
                let chunk_ids =
                    gpu.forward_tokens_verify_batch_argmax(self.pos, &tokens[idx..end])?;
                self.pos += end - idx;
                out.extend_from_slice(&chunk_ids);
                idx = end;
            }
            return Ok(out);
        }
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            out.push(self.forward_token_argmax(tok)?);
        }
        Ok(out)
    }

    pub fn max_seq_len(&self) -> usize {
        match &self.state {
            SessionBackend::Cpu { .. } => self.model.arch.max_seq_len,
            #[cfg(feature = "wgpu")]
            SessionBackend::Gpu(g) => g.max_seq_len(),
        }
    }

    /// Exports the active `0..self.pos` KV prefix of a CPU session interleaved as `[pos][K|V]`
    /// per layer, matching the browser WebGPU `kvCache[l]` layout for `SYKV02` companion artifacts.
    pub fn export_interleaved_kv_f32(&self) -> Result<Vec<Vec<f32>>> {
        let SessionBackend::Cpu { k_cache, v_cache } = &self.state else {
            bail!("export_interleaved_kv_f32 requires a CPU session (PinotModel::from_bottle_cpu)");
        };
        let n_layers = self.model.arch.n_layers;
        let kvd = self.model.arch.kv_dim();
        let seq = self.pos;
        let mut out = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let mut slab = Vec::with_capacity(seq * kvd * 2);
            for t in 0..seq {
                slab.extend_from_slice(&k_cache[l][t * kvd..(t + 1) * kvd]);
                slab.extend_from_slice(&v_cache[l][t * kvd..(t + 1) * kvd]);
            }
            out.push(slab);
        }
        Ok(out)
    }

    /// Loads an interleaved `[pos][K|V]` prefix KV cache into a fresh CPU session (used to verify
    /// numerical parity between FP16-quantized `SYKV02` caches and uncached inference).
    pub fn load_interleaved_kv_f32(&mut self, seq_len: usize, layers: &[Vec<f32>]) -> Result<()> {
        let SessionBackend::Cpu { k_cache, v_cache } = &mut self.state else {
            bail!("load_interleaved_kv_f32 requires a CPU session");
        };
        let n_layers = self.model.arch.n_layers;
        let kvd = self.model.arch.kv_dim();
        if layers.len() != n_layers {
            bail!("layer count mismatch: {} != {}", layers.len(), n_layers);
        }
        for l in 0..n_layers {
            if layers[l].len() != seq_len * kvd * 2 {
                bail!("layer {l} len {} != {}", layers[l].len(), seq_len * kvd * 2);
            }
            for t in 0..seq_len {
                let src = &layers[l][t * kvd * 2..(t + 1) * kvd * 2];
                k_cache[l][t * kvd..(t + 1) * kvd].copy_from_slice(&src[..kvd]);
                v_cache[l][t * kvd..(t + 1) * kvd].copy_from_slice(&src[kvd..]);
            }
        }
        self.pos = seq_len;
        Ok(())
    }

    /// Zero-allocation KV prefix copy (`0..active_pos`) into an existing warm `PinotSession`.
    /// On GPU, copies directly via `copy_buffer_to_buffer` (< 0.3 ms) without reallocating VRAM.
    pub fn copy_prefix_into(&self, dst: &mut Self, active_pos: usize) {
        let copy_pos = active_pos.min(self.pos).min(dst.max_seq_len());
        match (&self.state, &mut dst.state) {
            (
                SessionBackend::Cpu { k_cache: sk, v_cache: sv },
                SessionBackend::Cpu { k_cache: dk, v_cache: dv },
            ) => {
                let kvd = self.model.arch.kv_dim();
                let elems = copy_pos * kvd;
                if elems > 0 {
                    for l in 0..sk.len().min(dk.len()) {
                        dk[l][..elems].copy_from_slice(&sk[l][..elems]);
                        dv[l][..elems].copy_from_slice(&sv[l][..elems]);
                    }
                }
            }
            #[cfg(feature = "wgpu")]
            (SessionBackend::Gpu(sg), SessionBackend::Gpu(dg)) => {
                sg.copy_prefix_into(dg, copy_pos);
            }
            _ => {}
        }
        dst.pos = copy_pos;
        dst.initialized_system = copy_pos > 0;
        dst.needs_turn_close = false;
        dst.pending_prefix.clear();
    }

    /// Fast partial clone copying only the active `0..self.pos` prefix of every layer's KV cache
    /// (enables sub-millisecond system-prompt KV cache reuse across chat turns).
    pub fn clone_prefix(&self) -> Self {
        let state = match &self.state {
            SessionBackend::Cpu { k_cache, v_cache } => {
                let n_layers = self.model.arch.n_layers;
                let kvd = self.model.arch.kv_dim();
                let kv_cap = self.model.arch.max_seq_len * kvd;
                let active_elems = self.pos * kvd;
                let mut kc_out = Vec::with_capacity(n_layers);
                let mut vc_out = Vec::with_capacity(n_layers);
                for l in 0..n_layers {
                    let mut kc = vec![0.0_f32; kv_cap];
                    let mut vc = vec![0.0_f32; kv_cap];
                    if active_elems > 0 {
                        kc[..active_elems].copy_from_slice(&k_cache[l][..active_elems]);
                        vc[..active_elems].copy_from_slice(&v_cache[l][..active_elems]);
                    }
                    kc_out.push(kc);
                    vc_out.push(vc);
                }
                SessionBackend::Cpu {
                    k_cache: kc_out,
                    v_cache: vc_out,
                }
            }
            #[cfg(feature = "wgpu")]
            SessionBackend::Gpu(g) => SessionBackend::Gpu(g.clone_prefix(self.pos)),
        };
        Self {
            model: self.model.clone(),
            state,
            pos: self.pos,
            allowed_tools: self.allowed_tools.clone(),
            allowed_tool_names: self.allowed_tool_names.clone(),
            system_prompt: self.system_prompt.clone(),
            initialized_system: self.initialized_system,
            needs_turn_close: self.needs_turn_close,
            pending_prefix: self.pending_prefix.clone(),
        }
    }

    /// Prefills ONLY the formatted system prompt + tools block into the KV cache using
    /// batched matrix multiplication, marking `initialized_system = true` so subsequent
    /// turns cloned via `clone_prefix()` skip re-reading the system prompt completely.
    pub fn prefill_system_prompt(&mut self) -> Result<usize> {
        if self.initialized_system {
            return Ok(self.pos);
        }
        let is_chatml = self.model.tokenizer.chat_format() == "chatml";
        let mut sys_turn = String::new();
        if is_chatml {
            let sys_text = self
                .system_prompt
                .as_deref()
                .unwrap_or("You are Pinot, a concise and helpful local AI assistant for Solid, code, and user tasks.");
            sys_turn.push_str("<|im_start|>system\n");
            sys_turn.push_str(sys_text);
            if !self.allowed_tools.is_empty() && !sys_text.contains("<tools>") {
                sys_turn.push_str("\nAvailable tools: ");
                if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                    sys_turn.push_str(&json);
                }
            }
            sys_turn.push_str("<|im_end|>\n");
        } else {
            sys_turn.push_str("<|bos|>");
            if let Some(sys) = &self.system_prompt {
                sys_turn.push_str("<|system|>");
                sys_turn.push_str(sys);
                if !self.allowed_tools.is_empty() {
                    sys_turn.push_str("\nTools: ");
                    if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                        sys_turn.push_str(&json);
                    }
                }
                sys_turn.push_str("<|end|>\n");
            }
        }
        let toks = self.model.tokenizer.encode(&sys_turn);
        if !toks.is_empty() {
            const PREFILL_CHUNK: usize = 32;
            for chunk in toks.chunks(PREFILL_CHUNK) {
                self.forward_tokens_prefill_batch(chunk, false)?;
            }
            #[cfg(feature = "wgpu")]
            if let SessionBackend::Gpu(gpu) = &self.state {
                gpu.sync();
            }
        }
        self.initialized_system = true;
        Ok(toks.len())
    }

    /// High-throughput batched causal prefill for `tokens` (processes up to `B` prompt tokens
    /// per weight matrix pass, cutting memory bandwidth by up to `B`x vs 1-token prefill).
    /// When `compute_last_logits` is true, returns LM-head logits for the final token in `tokens`.
    pub fn forward_tokens_prefill_batch(
        &mut self,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<Vec<f32>> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch == 1 {
            return self.forward_token_internal(tokens[0], compute_last_logits);
        }
        #[cfg(feature = "wgpu")]
        if let SessionBackend::Gpu(gpu) = &self.state {
            let mut last = Vec::new();
            let mut idx = 0usize;
            while idx < batch {
                let end = (idx + crate::gpu_engine::GPU_PREFILL_MAX_BATCH).min(batch);
                let is_last = end == batch && compute_last_logits;
                let res = gpu.forward_tokens_prefill_batch(self.pos, &tokens[idx..end], is_last)?;
                self.pos += end - idx;
                if is_last {
                    last = res;
                }
                idx = end;
            }
            return Ok(last);
        }

        let ModelBackend::Cpu(cpu) = &self.model.backend else {
            bail!("mismatched PinotModel/PinotSession backend");
        };
        let SessionBackend::Cpu { k_cache, v_cache } = &mut self.state else {
            bail!("mismatched PinotModel/PinotSession backend");
        };
        let arch = &self.model.arch;
        if self.pos + batch > arch.max_seq_len {
            bail!(
                "Pinot session context length exceeded ({} + {} > {})",
                self.pos,
                batch,
                arch.max_seq_len
            );
        }
        let d = arch.dim;
        let qd = arch.q_dim();
        let hd = arch.hidden_dim;
        let kvd = arch.kv_dim();
        let head_dim = arch.head_dim();
        let kv_mul = arch.n_heads / arch.n_kv_heads;
        let base_pos = self.pos;

        let mut xs = vec![0.0_f32; batch * d];
        for (t, &tok) in tokens.iter().enumerate() {
            cpu.token_emb
                .lookup_row(tok as usize, &mut xs[t * d..(t + 1) * d]);
        }

        let mut xns = vec![0.0_f32; batch * d];
        let mut qs = vec![0.0_f32; batch * qd];
        let mut ks = vec![0.0_f32; batch * kvd];
        let mut vs = vec![0.0_f32; batch * kvd];
        let mut attn_outs = vec![0.0_f32; batch * qd];
        let mut projs = vec![0.0_f32; batch * d];
        let mut gates = vec![0.0_f32; batch * hd];
        let mut ups = vec![0.0_f32; batch * hd];
        let mut att_scores = vec![0.0_f32; base_pos + batch];
        let scale = 1.0 / (head_dim as f32).sqrt();

        for (l, layer) in cpu.layers.iter().enumerate() {
            // 1. Attention Pre-Norm for all B tokens
            for t in 0..batch {
                rms_norm(
                    &xs[t * d..(t + 1) * d],
                    &layer.attn_norm,
                    arch.rms_norm_eps,
                    &mut xns[t * d..(t + 1) * d],
                );
            }

            // 2. Batched Q, K, V projections (1 weight pass for all B tokens!)
            layer.w_q.matmul_batch(&xns, batch, &mut qs);
            layer.w_k.matmul_batch(&xns, batch, &mut ks);
            layer.w_v.matmul_batch(&xns, batch, &mut vs);

            for t in 0..batch {
                let pos_t = base_pos + t;
                let qt = &mut qs[t * qd..(t + 1) * qd];
                let kt = &mut ks[t * kvd..(t + 1) * kvd];
                let vt = &mut vs[t * kvd..(t + 1) * kvd];

                if let Some(bq) = &layer.b_q {
                    for i in 0..qd {
                        qt[i] += bq[i];
                    }
                }
                if let Some(bk) = &layer.b_k {
                    for i in 0..kvd {
                        kt[i] += bk[i];
                    }
                }
                if let Some(bv) = &layer.b_v {
                    for i in 0..kvd {
                        vt[i] += bv[i];
                    }
                }
                if let Some(qn) = &layer.q_norm {
                    apply_head_rms_norm(qt, arch.n_heads, head_dim, qn, arch.rms_norm_eps);
                }
                if let Some(kn) = &layer.k_norm {
                    apply_head_rms_norm(kt, arch.n_kv_heads, head_dim, kn, arch.rms_norm_eps);
                }
                apply_rope(
                    qt,
                    arch.n_heads,
                    head_dim,
                    pos_t,
                    arch.rope_theta,
                    arch.rope_half_split,
                );
                apply_rope(
                    kt,
                    arch.n_kv_heads,
                    head_dim,
                    pos_t,
                    arch.rope_theta,
                    arch.rope_half_split,
                );

                // 3. Store K, V into cache at `pos_t`
                let cache_off = pos_t * kvd;
                k_cache[l][cache_off..cache_off + kvd].copy_from_slice(kt);
                v_cache[l][cache_off..cache_off + kvd].copy_from_slice(vt);
            }

            // 4. Causal Grouped-Query Self-Attention for each token `t in 0..batch`
            attn_outs.fill(0.0);
            for t in 0..batch {
                let pos_t = base_pos + t;
                let qt = &qs[t * qd..(t + 1) * qd];
                let ao = &mut attn_outs[t * qd..(t + 1) * qd];
                for h in 0..arch.n_heads {
                    let q_head = &qt[h * head_dim..(h + 1) * head_dim];
                    let kv_h = h / kv_mul;
                    for s in 0..=pos_t {
                        let k_off = s * kvd + kv_h * head_dim;
                        let k_head = &k_cache[l][k_off..k_off + head_dim];
                        let mut dot = 0.0_f32;
                        for i in 0..head_dim {
                            dot += q_head[i] * k_head[i];
                        }
                        att_scores[s] = dot * scale;
                    }
                    softmax_inplace(&mut att_scores[..=pos_t]);
                    let out_head = &mut ao[h * head_dim..(h + 1) * head_dim];
                    for s in 0..=pos_t {
                        let w = att_scores[s];
                        let v_off = s * kvd + kv_h * head_dim;
                        let v_head = &v_cache[l][v_off..v_off + head_dim];
                        for i in 0..head_dim {
                            out_head[i] += w * v_head[i];
                        }
                    }
                }
            }

            // 5. Batched Output projection + residual
            layer.w_o.matmul_batch(&attn_outs, batch, &mut projs);
            for i in 0..batch * d {
                xs[i] += projs[i];
            }

            // 6. Batched SwiGLU FFN + residual
            for t in 0..batch {
                rms_norm(
                    &xs[t * d..(t + 1) * d],
                    &layer.ffn_norm,
                    arch.rms_norm_eps,
                    &mut xns[t * d..(t + 1) * d],
                );
            }
            layer.w_gate.matmul_batch(&xns, batch, &mut gates);
            layer.w_up.matmul_batch(&xns, batch, &mut ups);
            for i in 0..batch * hd {
                gates[i] = silu(gates[i]) * ups[i];
            }
            layer.w_down.matmul_batch(&gates, batch, &mut projs);
            for i in 0..batch * d {
                xs[i] += projs[i];
            }
        }

        self.pos += batch;
        if !compute_last_logits {
            return Ok(Vec::new());
        }
        let last_x = &xs[(batch - 1) * d..batch * d];
        let mut last_xn = vec![0.0_f32; d];
        rms_norm(last_x, &cpu.final_norm, arch.rms_norm_eps, &mut last_xn);
        let mut logits = vec![0.0_f32; arch.vocab_size];
        match &cpu.lm_head {
            Some(head) => head.matvec(&last_xn, &mut logits),
            None => cpu.token_emb.matvec(&last_xn, &mut logits),
        }
        Ok(logits)
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.initialized_system = false;
        self.needs_turn_close = false;
        self.pending_prefix.clear();
        if let SessionBackend::Cpu { k_cache, v_cache } = &mut self.state {
            for buf in k_cache {
                buf.fill(0.0);
            }
            for buf in v_cache {
                buf.fill(0.0);
            }
        }
    }

    /// Feeds a tool execution result back into the session context for the next turn.
    pub fn append_tool_result(&mut self, call_id: &str, result_json: &str) {
        let payload = serde_json::json!({
            "id": call_id,
            "result": result_json,
        });
        self.pending_prefix.push_str("<|tool_result|>");
        self.pending_prefix.push_str(&payload.to_string());
        self.pending_prefix.push_str("<|end|>\n");
    }

    /// Runs a single transformer forward step for `token` at `self.pos`, advancing the KV cache
    /// and returning vocabulary logits.
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>> {
        self.forward_token_internal(token, true)
    }

    /// Runs a single prefill forward step for `token` at `self.pos`, updating the KV cache
    /// WITHOUT computing the expensive LM head vocabulary projection (~30% faster prefill).
    pub fn forward_token_prefill(&mut self, token: u32) -> Result<()> {
        let _ = self.forward_token_internal(token, false)?;
        Ok(())
    }

    fn forward_token_internal(&mut self, token: u32, compute_logits: bool) -> Result<Vec<f32>> {
        #[cfg(feature = "wgpu")]
        if let SessionBackend::Gpu(gpu) = &self.state {
            let out = gpu.forward_token(self.pos, token, compute_logits)?;
            self.pos += 1;
            return Ok(out);
        }

        let ModelBackend::Cpu(cpu) = &self.model.backend else {
            bail!("mismatched PinotModel/PinotSession backend");
        };
        let SessionBackend::Cpu { k_cache, v_cache } = &mut self.state else {
            bail!("mismatched PinotModel/PinotSession backend");
        };
        let arch = &self.model.arch;
        if self.pos >= arch.max_seq_len {
            bail!(
                "Pinot session context length exceeded ({} >= {})",
                self.pos,
                arch.max_seq_len
            );
        }
        let d = arch.dim;
        let qd = arch.q_dim();
        let hd = arch.hidden_dim;
        let kvd = arch.kv_dim();
        let head_dim = arch.head_dim();
        let kv_mul = arch.n_heads / arch.n_kv_heads;
        let pos = self.pos;

        let mut x = vec![0.0_f32; d];
        cpu.token_emb.lookup_row(token as usize, &mut x);

        let mut xn = vec![0.0_f32; d];
        let mut q = vec![0.0_f32; qd];
        let mut k = vec![0.0_f32; kvd];
        let mut v = vec![0.0_f32; kvd];
        let mut attn_out = vec![0.0_f32; qd];
        let mut proj = vec![0.0_f32; d];
        let mut gate = vec![0.0_f32; hd];
        let mut up = vec![0.0_f32; hd];
        let mut att_scores = vec![0.0_f32; pos + 1];

        for (l, layer) in cpu.layers.iter().enumerate() {
            // 1. Attention Pre-Norm
            rms_norm(&x, &layer.attn_norm, arch.rms_norm_eps, &mut xn);

            // 2. Q, K, V projections + optional biases / QK-Norm + RoPE
            layer.w_q.matvec(&xn, &mut q);
            if let Some(bq) = &layer.b_q {
                for i in 0..qd {
                    q[i] += bq[i];
                }
            }
            layer.w_k.matvec(&xn, &mut k);
            if let Some(bk) = &layer.b_k {
                for i in 0..kvd {
                    k[i] += bk[i];
                }
            }
            layer.w_v.matvec(&xn, &mut v);
            if let Some(bv) = &layer.b_v {
                for i in 0..kvd {
                    v[i] += bv[i];
                }
            }
            if let Some(qn) = &layer.q_norm {
                apply_head_rms_norm(&mut q, arch.n_heads, head_dim, qn, arch.rms_norm_eps);
            }
            if let Some(kn) = &layer.k_norm {
                apply_head_rms_norm(&mut k, arch.n_kv_heads, head_dim, kn, arch.rms_norm_eps);
            }

            apply_rope(
                &mut q,
                arch.n_heads,
                head_dim,
                pos,
                arch.rope_theta,
                arch.rope_half_split,
            );
            apply_rope(
                &mut k,
                arch.n_kv_heads,
                head_dim,
                pos,
                arch.rope_theta,
                arch.rope_half_split,
            );

            // 3. Write K, V to cache
            let cache_off = pos * kvd;
            k_cache[l][cache_off..cache_off + kvd].copy_from_slice(&k);
            v_cache[l][cache_off..cache_off + kvd].copy_from_slice(&v);

            // 4. Grouped-Query Causal Self-Attention
            let scale = 1.0 / (head_dim as f32).sqrt();
            attn_out.fill(0.0);
            for h in 0..arch.n_heads {
                let q_head = &q[h * head_dim..(h + 1) * head_dim];
                let kv_h = h / kv_mul;
                for t in 0..=pos {
                    let k_off = t * kvd + kv_h * head_dim;
                    let k_head = &k_cache[l][k_off..k_off + head_dim];
                    let mut dot = 0.0_f32;
                    for i in 0..head_dim {
                        dot += q_head[i] * k_head[i];
                    }
                    att_scores[t] = dot * scale;
                }
                softmax_inplace(&mut att_scores[..=pos]);
                let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                for t in 0..=pos {
                    let w = att_scores[t];
                    let v_off = t * kvd + kv_h * head_dim;
                    let v_head = &v_cache[l][v_off..v_off + head_dim];
                    for i in 0..head_dim {
                        out_head[i] += w * v_head[i];
                    }
                }
            }

            // 5. Output projection + residual
            layer.w_o.matvec(&attn_out, &mut proj);
            for i in 0..d {
                x[i] += proj[i];
            }

            // 6. SwiGLU FFN + residual
            rms_norm(&x, &layer.ffn_norm, arch.rms_norm_eps, &mut xn);
            layer.w_gate.matvec(&xn, &mut gate);
            layer.w_up.matvec(&xn, &mut up);
            for i in 0..hd {
                gate[i] = silu(gate[i]) * up[i];
            }
            layer.w_down.matvec(&gate, &mut proj);
            for i in 0..d {
                x[i] += proj[i];
            }
        }

        // Final RMSNorm + LM head (skipped during non-final prefill tokens!)
        self.pos += 1;
        if !compute_logits {
            return Ok(Vec::new());
        }
        rms_norm(&x, &cpu.final_norm, arch.rms_norm_eps, &mut xn);
        let mut logits = vec![0.0_f32; arch.vocab_size];
        match &cpu.lm_head {
            Some(head) => head.matvec(&xn, &mut logits),
            None => cpu.token_emb.matvec(&xn, &mut logits),
        }
        Ok(logits)
    }

    /// Runs a full prompt prefill + autoregressive decoding turn, calling `charge_token`
    /// for fuel accounting before each forward step.
    pub fn generate<F>(
        &mut self,
        prompt: &str,
        config: &GenerationConfig,
        mut charge_token: F,
    ) -> Result<GenerationOutput, GenerateError>
    where
        F: FnMut(u32) -> Result<(), ()>,
    {
        let is_chatml = self.model.tokenizer.chat_format() == "chatml";
        let mut full_turn = String::new();
        if !self.initialized_system {
            if is_chatml {
                let sys_text = self
                    .system_prompt
                    .as_deref()
                    .unwrap_or("You are Pinot, a concise and helpful local AI assistant for Solid, code, and user tasks.");
                full_turn.push_str("<|im_start|>system\n");
                full_turn.push_str(sys_text);
                if !self.allowed_tools.is_empty() && !sys_text.contains("<tools>") {
                    full_turn.push_str("\nAvailable tools: ");
                    if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                        full_turn.push_str(&json);
                    }
                }
                full_turn.push_str("<|im_end|>\n");
            } else {
                full_turn.push_str("<|bos|>");
                if let Some(sys) = &self.system_prompt {
                    full_turn.push_str("<|system|>");
                    full_turn.push_str(sys);
                    if !self.allowed_tools.is_empty() {
                        full_turn.push_str("\nTools: ");
                        if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                            full_turn.push_str(&json);
                        }
                    }
                    full_turn.push_str("<|end|>\n");
                }
            }
            self.initialized_system = true;
        }
        if self.needs_turn_close {
            if is_chatml {
                full_turn.push_str("<|im_end|>\n");
            } else {
                full_turn.push_str("<|end|>\n");
            }
            self.needs_turn_close = false;
        }
        if !self.pending_prefix.is_empty() {
            full_turn.push_str(&std::mem::take(&mut self.pending_prefix));
        }
        if is_chatml {
            full_turn.push_str("<|im_start|>user\n");
            full_turn.push_str(prompt);
            full_turn.push_str("<|im_end|>\n<|im_start|>assistant\n");
        } else {
            full_turn.push_str("<|user|>");
            full_turn.push_str(prompt);
            full_turn.push_str("<|end|>\n<|assistant|>");
        }

        let prompt_tokens = self.model.tokenizer.encode(&full_turn);
        let prompt_count = prompt_tokens.len() as u32;
        if charge_token(prompt_count.max(1)).is_err() {
            return Err(GenerateError::OutOfFuel);
        }

        let mut last_logits = Vec::new();
        let n_prompt = prompt_tokens.len();
        if n_prompt > 0 {
            if self.pos + n_prompt > self.max_seq_len() {
                return Err(GenerateError::Runtime(
                    "context length reached during prompt prefill".into(),
                ));
            }
            const PREFILL_CHUNK: usize = 32;
            let mut idx = 0usize;
            while idx < n_prompt {
                let end = (idx + PREFILL_CHUNK).min(n_prompt);
                let is_last_chunk = end == n_prompt;
                let res = self
                    .forward_tokens_prefill_batch(&prompt_tokens[idx..end], is_last_chunk)
                    .map_err(|e| GenerateError::Runtime(e.to_string()))?;
                if is_last_chunk {
                    last_logits = res;
                }
                idx = end;
            }
        }
        if last_logits.is_empty() {
            last_logits = self
                .forward_token(self.model.tokenizer.bos_id().unwrap_or(TOK_BOS))
                .map_err(|e| GenerateError::Runtime(e.to_string()))?;
        }

        let mut rng = SampleRng(config.seed.unwrap_or(0x5049_4E4F_2026_u64));
        let mut generated_ids: Vec<u32> = Vec::new();
        let mut generated_text = String::new();
        let mut finish_reason = "length".to_string();

        for _ in 0..config.max_tokens {
            if self.pos >= self.max_seq_len() {
                finish_reason = "context_limit".to_string();
                break;
            }
            if charge_token(1).is_err() {
                return Err(GenerateError::OutOfFuel);
            }
            let next_tok = sample_logits_with_penalty(&last_logits, config, &mut rng, &generated_ids);
            if self.model.tokenizer.is_eos(next_tok) {
                finish_reason = "stop".to_string();
                break;
            }
            generated_ids.push(next_tok);
            generated_text = self.model.tokenizer.decode(&generated_ids, true);

            let mut hit_stop = false;
            for stop in &config.stop_sequences {
                if !stop.is_empty() && generated_text.ends_with(stop) {
                    let new_len = generated_text.len() - stop.len();
                    generated_text.truncate(new_len);
                    finish_reason = "stop".to_string();
                    hit_stop = true;
                    break;
                }
            }
            if hit_stop {
                break;
            }

            last_logits = self
                .forward_token(next_tok)
                .map_err(|e| GenerateError::Runtime(e.to_string()))?;
        }

        self.needs_turn_close = true;

        let (clean_text, tool_calls) =
            parse_and_filter_tool_calls(&generated_text, &self.allowed_tool_names);
        if !tool_calls.is_empty() {
            finish_reason = "tool_calls".to_string();
        }

        Ok(GenerationOutput {
            text: clean_text,
            tokens_generated: generated_ids.len() as u32,
            prompt_tokens: prompt_count,
            finish_reason,
            tool_calls,
        })
    }

    /// Starts a token-by-token streaming generation turn (prefills the prompt into the KV cache).
    pub fn begin_stream(
        &mut self,
        prompt: &str,
        config: GenerationConfig,
    ) -> Result<PinotStreamState, GenerateError> {
        self.begin_stream_with_history(&[], prompt, config)
    }

    /// Starts a streaming turn with optional prior `(role, content)` conversation history
    /// formatted in the bottle's native chat template (ChatML or Pinot), reusing any
    /// prefilled system-prompt KV prefix already cached in `self`.
    pub fn begin_stream_with_history(
        &mut self,
        history: &[(String, String)],
        prompt: &str,
        config: GenerationConfig,
    ) -> Result<PinotStreamState, GenerateError> {
        let is_chatml = self.model.tokenizer.chat_format() == "chatml";
        let mut full_turn = String::new();
        if !self.initialized_system {
            if is_chatml {
                let sys_text = self
                    .system_prompt
                    .as_deref()
                    .unwrap_or("You are Pinot, a concise and helpful local AI assistant for Solid, code, and user tasks.");
                full_turn.push_str("<|im_start|>system\n");
                full_turn.push_str(sys_text);
                if !self.allowed_tools.is_empty() && !sys_text.contains("<tools>") {
                    full_turn.push_str("\nAvailable tools: ");
                    if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                        full_turn.push_str(&json);
                    }
                }
                full_turn.push_str("<|im_end|>\n");
            } else {
                full_turn.push_str("<|bos|>");
                if let Some(sys) = &self.system_prompt {
                    full_turn.push_str("<|system|>");
                    full_turn.push_str(sys);
                    if !self.allowed_tools.is_empty() {
                        full_turn.push_str("\nTools: ");
                        if let Ok(json) = serde_json::to_string(&self.allowed_tools) {
                            full_turn.push_str(&json);
                        }
                    }
                    full_turn.push_str("<|end|>\n");
                }
            }
            self.initialized_system = true;
        }
        if self.needs_turn_close {
            if is_chatml {
                full_turn.push_str("<|im_end|>\n");
            } else {
                full_turn.push_str("<|end|>\n");
            }
            self.needs_turn_close = false;
        }
        if !self.pending_prefix.is_empty() {
            full_turn.push_str(&std::mem::take(&mut self.pending_prefix));
        }
        for (role, content) in history {
            if content.trim().is_empty() {
                continue;
            }
            let norm_role = match role.as_str() {
                "assistant" => "assistant",
                "tool" => "tool",
                _ => "user",
            };
            if is_chatml {
                full_turn.push_str("<|im_start|>");
                full_turn.push_str(norm_role);
                full_turn.push('\n');
                full_turn.push_str(content);
                full_turn.push_str("<|im_end|>\n");
            } else {
                let tag = if norm_role == "assistant" {
                    "<|assistant|>"
                } else {
                    "<|user|>"
                };
                full_turn.push_str(tag);
                full_turn.push_str(content);
                full_turn.push_str("<|end|>\n");
            }
        }
        if is_chatml {
            full_turn.push_str("<|im_start|>user\n");
            full_turn.push_str(prompt);
            full_turn.push_str("<|im_end|>\n<|im_start|>assistant\n");
        } else {
            full_turn.push_str("<|user|>");
            full_turn.push_str(prompt);
            full_turn.push_str("<|end|>\n<|assistant|>");
        }

        let mut prompt_tokens = self.model.tokenizer.encode(&full_turn);
        if prompt_tokens.is_empty() {
            prompt_tokens.push(self.model.tokenizer.bos_id().unwrap_or(TOK_BOS));
        }
        let prompt_count = prompt_tokens.len() as u32;

        // Non-blocking stream initialization: prefill advances 1 token per `next_stream_token()`
        // call so browser Web Workers can emit live prefill progress and handle Stop immediately.
        Ok(PinotStreamState {
            rng_state: config.seed.unwrap_or(0x5049_4E4F_2026_u64),
            config,
            pending_prefill: prompt_tokens,
            prefill_idx: 0,
            last_logits: Vec::new(),
            generated_ids: Vec::new(),
            prompt_tokens: prompt_count,
            emitted_len: 0,
            finished: false,
            finish_reason: "length".to_string(),
        })
    }

    /// Advances either 1 prompt prefill token (skipping LM head until the final prompt token)
    /// or generates 1 incremental decoded token from an active `PinotStreamState`.
    pub fn next_stream_token(
        &mut self,
        st: &mut PinotStreamState,
    ) -> Result<StreamStep, GenerateError> {
        // Phase 1: Incremental non-blocking prompt prefill.
        // On native targets, process batched chunks of up to 32 tokens per step for ~25x faster
        // prefill while keeping browser `wasm32` at 1 token per step for instant Stop responsiveness.
        if st.prefill_idx < st.pending_prefill.len() {
            #[cfg(target_arch = "wasm32")]
            let chunk_cap = 1usize;
            #[cfg(not(target_arch = "wasm32"))]
            let chunk_cap = 32usize;

            let rem = st.pending_prefill.len() - st.prefill_idx;
            let take = rem.min(chunk_cap);
            if self.pos + take > self.max_seq_len() {
                st.finished = true;
                st.finish_reason = "context_limit".to_string();
                return Err(GenerateError::Runtime(
                    "context length reached during prompt prefill".into(),
                ));
            }
            let end = st.prefill_idx + take;
            let is_last = end == st.pending_prefill.len();
            let slice = &st.pending_prefill[st.prefill_idx..end];
            if is_last {
                st.last_logits = self
                    .forward_tokens_prefill_batch(slice, true)
                    .map_err(|e| GenerateError::Runtime(e.to_string()))?;
                self.needs_turn_close = true;
            } else {
                let _ = self
                    .forward_tokens_prefill_batch(slice, false)
                    .map_err(|e| GenerateError::Runtime(e.to_string()))?;
            }
            st.prefill_idx = end;
            return Ok(StreamStep {
                piece: String::new(),
                text: String::new(),
                done: false,
                tokens_generated: 0,
                prompt_tokens: st.prompt_tokens,
                prefilling: true,
                prefill_done: st.prefill_idx as u32,
                prefill_total: st.prompt_tokens,
                finish_reason: String::new(),
                tool_calls: Vec::new(),
            });
        }

        if st.finished {
            let full = self.model.tokenizer.decode(&st.generated_ids, true);
            let (clean, tool_calls) = parse_and_filter_tool_calls(&full, &self.allowed_tool_names);
            return Ok(StreamStep {
                piece: String::new(),
                text: clean,
                done: true,
                tokens_generated: st.generated_ids.len() as u32,
                prompt_tokens: st.prompt_tokens,
                prefilling: false,
                prefill_done: st.prompt_tokens,
                prefill_total: st.prompt_tokens,
                finish_reason: st.finish_reason.clone(),
                tool_calls,
            });
        }
        if st.generated_ids.len() as u32 >= st.config.max_tokens {
            st.finished = true;
            st.finish_reason = "length".to_string();
            let full = self.model.tokenizer.decode(&st.generated_ids, true);
            let (clean, tool_calls) = parse_and_filter_tool_calls(&full, &self.allowed_tool_names);
            return Ok(StreamStep {
                piece: String::new(),
                text: clean,
                done: true,
                tokens_generated: st.generated_ids.len() as u32,
                prompt_tokens: st.prompt_tokens,
                prefilling: false,
                prefill_done: st.prompt_tokens,
                prefill_total: st.prompt_tokens,
                finish_reason: st.finish_reason.clone(),
                tool_calls,
            });
        }
        if self.pos >= self.max_seq_len() {
            st.finished = true;
            st.finish_reason = "context_limit".to_string();
            let full = self.model.tokenizer.decode(&st.generated_ids, true);
            let (clean, tool_calls) = parse_and_filter_tool_calls(&full, &self.allowed_tool_names);
            return Ok(StreamStep {
                piece: String::new(),
                text: clean,
                done: true,
                tokens_generated: st.generated_ids.len() as u32,
                prompt_tokens: st.prompt_tokens,
                prefilling: false,
                prefill_done: st.prompt_tokens,
                prefill_total: st.prompt_tokens,
                finish_reason: st.finish_reason.clone(),
                tool_calls,
            });
        }

        let mut rng = SampleRng(st.rng_state);
        let next_tok =
            sample_logits_with_penalty(&st.last_logits, &st.config, &mut rng, &st.generated_ids);
        st.rng_state = rng.0;

        if self.model.tokenizer.is_eos(next_tok) {
            st.finished = true;
            st.finish_reason = "stop".to_string();
            let full = self.model.tokenizer.decode(&st.generated_ids, true);
            let (clean, tool_calls) = parse_and_filter_tool_calls(&full, &self.allowed_tool_names);
            return Ok(StreamStep {
                piece: String::new(),
                text: clean,
                done: true,
                tokens_generated: st.generated_ids.len() as u32,
                prompt_tokens: st.prompt_tokens,
                prefilling: false,
                prefill_done: st.prompt_tokens,
                prefill_total: st.prompt_tokens,
                finish_reason: st.finish_reason.clone(),
                tool_calls,
            });
        }

        st.generated_ids.push(next_tok);
        let mut decoded = self.model.tokenizer.decode(&st.generated_ids, true);

        let mut hit_stop = false;
        for stop in &st.config.stop_sequences {
            if !stop.is_empty() && decoded.ends_with(stop) {
                let new_len = decoded.len() - stop.len();
                decoded.truncate(new_len);
                st.finish_reason = "stop".to_string();
                st.finished = true;
                hit_stop = true;
                break;
            }
        }

        if !hit_stop && (st.generated_ids.len() as u32) < st.config.max_tokens {
            st.last_logits = self
                .forward_token(next_tok)
                .map_err(|e| GenerateError::Runtime(e.to_string()))?;
        } else if !hit_stop {
            st.finished = true;
            st.finish_reason = "length".to_string();
        }

        let safe_view = if !st.finished && decoded.ends_with('\u{FFFD}') {
            decoded.trim_end_matches('\u{FFFD}')
        } else {
            decoded.as_str()
        };
        let piece = if safe_view.len() > st.emitted_len && safe_view.is_char_boundary(st.emitted_len) {
            let p = safe_view[st.emitted_len..].to_string();
            st.emitted_len = safe_view.len();
            p
        } else {
            String::new()
        };

        let (text, tool_calls) = if st.finished {
            parse_and_filter_tool_calls(&decoded, &self.allowed_tool_names)
        } else {
            (safe_view.to_string(), Vec::new())
        };

        Ok(StreamStep {
            piece,
            text,
            done: st.finished,
            tokens_generated: st.generated_ids.len() as u32,
            prompt_tokens: st.prompt_tokens,
            prefilling: false,
            prefill_done: st.prompt_tokens,
            prefill_total: st.prompt_tokens,
            finish_reason: st.finish_reason.clone(),
            tool_calls,
        })
    }
}

/// Active state for incremental token-by-token streaming (used by browser Web Workers).
pub struct PinotStreamState {
    config: GenerationConfig,
    rng_state: u64,
    pending_prefill: Vec<u32>,
    prefill_idx: usize,
    last_logits: Vec<f32>,
    generated_ids: Vec<u32>,
    prompt_tokens: u32,
    emitted_len: usize,
    finished: bool,
    finish_reason: String,
}

impl PinotStreamState {
    pub fn prompt_tokens(&self) -> u32 {
        self.prompt_tokens
    }

    pub fn is_prefilling(&self) -> bool {
        self.prefill_idx < self.pending_prefill.len()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StreamStep {
    pub piece: String,
    pub text: String,
    pub done: bool,
    pub tokens_generated: u32,
    pub prompt_tokens: u32,
    pub prefilling: bool,
    pub prefill_done: u32,
    pub prefill_total: u32,
    pub finish_reason: String,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Debug, Clone)]
pub enum GenerateError {
    OutOfFuel,
    Runtime(String),
}

pub(crate) struct SampleRng(pub(crate) u64);
impl SampleRng {
    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Public helper to sample the next token from raw vocabulary logits with repetition penalty.
pub fn sample_next_token(
    logits: &[f32],
    cfg: &GenerationConfig,
    rng_state: &mut u64,
    recent_ids: &[u32],
) -> u32 {
    let mut rng = SampleRng(*rng_state);
    let tok = sample_logits_with_penalty(logits, cfg, &mut rng, recent_ids);
    *rng_state = rng.0;
    tok
}

pub(crate) fn sample_logits_with_penalty(
    logits: &[f32],
    cfg: &GenerationConfig,
    rng: &mut SampleRng,
    recent_ids: &[u32],
) -> u32 {
    if recent_ids.is_empty() || logits.is_empty() {
        return sample_logits(logits, cfg, rng);
    }
    // Mild repetition penalty (1.08 over the last 64 generated tokens) prevents verbatim repeat loops
    // without distorting normal code identifiers or formatting.
    const REP_PENALTY: f32 = 1.08;
    const WINDOW: usize = 64;
    let start = recent_ids.len().saturating_sub(WINDOW);
    let mut adj = logits.to_vec();
    let mut seen = [false; WINDOW];
    let slice = &recent_ids[start..];
    for (idx, &tok) in slice.iter().enumerate() {
        if seen[idx] {
            continue;
        }
        // Mark any duplicates in the window so each unique recent token is penalized once
        for j in (idx + 1)..slice.len() {
            if slice[j] == tok {
                seen[j] = true;
            }
        }
        if let Some(v) = adj.get_mut(tok as usize) {
            if *v > 0.0 {
                *v /= REP_PENALTY;
            } else {
                *v *= REP_PENALTY;
            }
        }
    }
    sample_logits(&adj, cfg, rng)
}

pub(crate) fn sample_logits(logits: &[f32], cfg: &GenerationConfig, rng: &mut SampleRng) -> u32 {
    if logits.is_empty() {
        return TOK_EOS;
    }
    if cfg.temperature <= 1e-6 || cfg.top_k == 1 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let inv_temp = 1.0 / cfg.temperature;
    let k = if cfg.top_k == 0 {
        logits.len()
    } else {
        (cfg.top_k as usize).min(logits.len())
    };
    let pairs: Vec<(usize, f32)> = if k <= 128 && k < logits.len() {
        // Fast O(V) top-K scan: avoids allocating and sorting 151,936 tuples per token (~80x faster!)
        let mut top: Vec<(usize, f32)> = Vec::with_capacity(k);
        let mut min_pos = 0usize;
        let mut min_val = f32::INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if top.len() < k {
                top.push((i, v));
                if v < min_val {
                    min_val = v;
                    min_pos = top.len() - 1;
                }
            } else if v > min_val {
                top[min_pos] = (i, v);
                min_pos = 0;
                min_val = top[0].1;
                for (j, &(_, tv)) in top.iter().enumerate().skip(1) {
                    if tv < min_val {
                        min_val = tv;
                        min_pos = j;
                    }
                }
            }
        }
        for (_, v) in &mut top {
            *v *= inv_temp;
        }
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top
    } else {
        let mut all: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v * inv_temp))
            .collect();
        if k < all.len() {
            all.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            all.truncate(k);
        }
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all
    };

    let max_l = pairs[0].1;
    let mut probs: Vec<(usize, f32)> = pairs
        .into_iter()
        .map(|(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if sum > 0.0 {
        for (_, p) in &mut probs {
            *p /= sum;
        }
    }

    // Nucleus (top-p) truncation.
    let top_p = cfg.top_p.clamp(0.01, 1.0);
    let mut cumulative = 0.0_f32;
    let mut keep = 0usize;
    for (_, p) in &probs {
        cumulative += *p;
        keep += 1;
        if cumulative >= top_p {
            break;
        }
    }
    probs.truncate(keep.max(1));

    let norm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut draw = rng.next_f32() * norm;
    for (idx, p) in &probs {
        draw -= *p;
        if draw <= 0.0 {
            return *idx as u32;
        }
    }
    probs[0].0 as u32
}

/// Parses `<|tool_call|>{...}<|end|>` blocks from model output and enforces the session's
/// capability allow-list (`allowed_tools`). Undeclared tool calls are strictly dropped!
fn try_parse_tool_json(raw: &str) -> Option<serde_json::Value> {
    let mut s = raw.trim();
    if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
        return Some(v);
    }
    // Tolerate a stray trailing brace/quote from compact 4-bit models
    for _ in 0..3 {
        if let Some(trimmed) = s.strip_suffix('}').or_else(|| s.strip_suffix('"')) {
            s = trimmed.trim();
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(s) {
                return Some(v);
            }
        }
    }
    None
}

pub fn parse_and_filter_tool_calls(
    text: &str,
    allowed_tools: &HashSet<String>,
) -> (String, Vec<ToolCall>) {
    let mut clean = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    let mut call_seq = 1u64;

    loop {
        let p1 = rest.find("<|tool_call|>");
        let p2 = rest.find("<tool_call>");
        let next_tag = match (p1, p2) {
            (Some(a), Some(b)) => {
                if a <= b {
                    Some((a, "<|tool_call|>", &["<|/tool_call|>", "<|end|>"][..]))
                } else {
                    Some((b, "<tool_call>", &["</tool_call>", "<|end|>"][..]))
                }
            }
            (Some(a), None) => Some((a, "<|tool_call|>", &["<|/tool_call|>", "<|end|>"][..])),
            (None, Some(b)) => Some((b, "<tool_call>", &["</tool_call>", "<|end|>"][..])),
            (None, None) => None,
        };
        let Some((s_pos, start_tag, end_tags)) = next_tag else {
            break;
        };
        clean.push_str(&rest[..s_pos]);
        let after_start = &rest[s_pos + start_tag.len()..];
        let mut best_end: Option<(usize, usize)> = None;
        for et in end_tags {
            if let Some(ep) = after_start.find(et) {
                if best_end.map_or(true, |(cur, _)| ep < cur) {
                    best_end = Some((ep, et.len()));
                }
            }
        }
        let (json_str, next_rest) = match best_end {
            Some((e_pos, e_len)) => (&after_start[..e_pos], &after_start[e_pos + e_len..]),
            None => (after_start, ""),
        };
        if let Some(val) = try_parse_tool_json(json_str) {
            if let Some(name) = val.get("name").and_then(|v| v.as_str()) {
                if allowed_tools.contains(name) {
                    let args_val = val
                        .get("arguments")
                        .or_else(|| val.get("args"))
                        .cloned()
                        .unwrap_or_else(|| serde_json::json!({}));
                    calls.push(ToolCall {
                        id: format!("call_{call_seq}"),
                        name: name.to_string(),
                        arguments_json: args_val.to_string(),
                    });
                    call_seq += 1;
                }
            }
        }
        rest = next_rest;
    }
    clean.push_str(rest);
    (clean, calls)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cellar::{build_prototype_bottle, BottleSpec};

    #[test]
    fn q4_0_transformer_runs_deterministic_generation() {
        let spec = BottleSpec::parse("moscato:2026-q4").unwrap();
        let bottle = build_prototype_bottle(&spec).unwrap();
        let model = Arc::new(PinotModel::from_bottle(&bottle).unwrap());

        let cfg = GenerationConfig {
            max_tokens: 12,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            seed: Some(7),
            stop_sequences: Vec::new(),
        };

        let mut s1 = PinotSession::new(model.clone(), Some("You are Pinot.".into()), Vec::new());
        let out1 = s1.generate("hello solid", &cfg, |_| Ok(())).unwrap();
        assert!(out1.prompt_tokens > 0);
        assert!(out1.tokens_generated > 0);

        // Greedy decoding on the same bottle & prompt must be bit-for-bit reproducible.
        let mut s2 = PinotSession::new(model, Some("You are Pinot.".into()), Vec::new());
        let out2 = s2.generate("hello solid", &cfg, |_| Ok(())).unwrap();
        assert_eq!(out1.text, out2.text);
        assert_eq!(out1.tokens_generated, out2.tokens_generated);
    }

    #[test]
    fn capability_controlled_tool_calling_filters_undeclared_tools() {
        let mut allowed = HashSet::new();
        allowed.insert("solid_kv_get".to_string());

        let raw = concat!(
            "Checking store. ",
            "<|tool_call|>{\"name\":\"solid_kv_get\",\"arguments\":{\"key\":\"wine\"}}<|end|>",
            "<|tool_call|>{\"name\":\"shell_exec\",\"arguments\":{\"cmd\":\"rm -rf /\"}}<|end|>"
        );
        let (clean, calls) = parse_and_filter_tool_calls(raw, &allowed);
        assert_eq!(clean, "Checking store. ");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "solid_kv_get");
        assert_eq!(calls[0].arguments_json, r#"{"key":"wine"}"#);
    }

    #[test]
    fn batched_prefill_matches_single_token_logits() {
        let spec = BottleSpec::parse("moscato:2026-q4").unwrap();
        let bottle = build_prototype_bottle(&spec).unwrap();
        let model = Arc::new(PinotModel::from_bottle(&bottle).unwrap());
        let toks = model.tokenizer.encode("<|bos|>hello batched prefill parity test!");
        assert!(toks.len() >= 6);

        let mut s_seq = PinotSession::new(model.clone(), None, Vec::new());
        let mut logits_seq = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            if i + 1 < toks.len() {
                s_seq.forward_token_prefill(t).unwrap();
            } else {
                logits_seq = s_seq.forward_token(t).unwrap();
            }
        }

        let mut s_batch = PinotSession::new(model, None, Vec::new());
        let logits_batch = s_batch.forward_tokens_prefill_batch(&toks, true).unwrap();

        assert_eq!(s_seq.pos(), s_batch.pos());
        assert_eq!(logits_seq.len(), logits_batch.len());
        let max_diff = logits_seq
            .iter()
            .zip(logits_batch.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "batched prefill logits diverged from sequential: max_diff={max_diff}"
        );
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn gpu_metal_matches_cpu_decode_batched_prefill_and_prefix_clone() {
        let spec = BottleSpec::parse("moscato:2026-q4").unwrap();
        let bottle = build_prototype_bottle(&spec).unwrap();
        let cpu_model = Arc::new(PinotModel::from_bottle_cpu(&bottle).unwrap());
        let gpu_model = Arc::new(PinotModel::from_bottle(&bottle).unwrap());
        if !gpu_model.is_gpu() {
            eprintln!("skipping GPU parity test: no hardware GPU adapter detected");
            return;
        }
        eprintln!("GPU parity test running on: {}", gpu_model.backend_name());

        let toks = cpu_model.tokenizer.encode("<|bos|>hello metal gpu parity test across many tokens!");
        assert!(toks.len() >= 10);

        // 1. Single-token decode parity
        let mut s_cpu = PinotSession::new(cpu_model.clone(), None, Vec::new());
        let mut s_gpu = PinotSession::new(gpu_model.clone(), None, Vec::new());
        let mut l_cpu = Vec::new();
        let mut l_gpu = Vec::new();
        for (i, &t) in toks.iter().enumerate() {
            if i + 1 < toks.len() {
                s_cpu.forward_token_prefill(t).unwrap();
                s_gpu.forward_token_prefill(t).unwrap();
            } else {
                l_cpu = s_cpu.forward_token(t).unwrap();
                l_gpu = s_gpu.forward_token(t).unwrap();
            }
        }
        let max_decode_diff = l_cpu
            .iter()
            .zip(l_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_decode_diff < 1e-3,
            "GPU decode logits diverged from CPU: max_diff={max_decode_diff}"
        );

        // 2. Batched prefill (8-token register-tiled Q4_0 matmul) parity
        let mut sb_gpu = PinotSession::new(gpu_model.clone(), None, Vec::new());
        let lb_gpu = sb_gpu.forward_tokens_prefill_batch(&toks, true).unwrap();
        let max_batch_diff = l_cpu
            .iter()
            .zip(lb_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_batch_diff < 1e-3,
            "GPU batched prefill logits diverged from CPU: max_diff={max_batch_diff}"
        );

        // 3. GPU KV prefix clone + follow-up token parity
        let mut sc_cpu = s_cpu.clone_prefix();
        let mut sc_gpu = sb_gpu.clone_prefix();
        let next_tok = toks[1];
        let lc_cpu = sc_cpu.forward_token(next_tok).unwrap();
        let lc_gpu = sc_gpu.forward_token(next_tok).unwrap();
        let max_clone_diff = lc_cpu
            .iter()
            .zip(lc_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_clone_diff < 1e-3,
            "GPU prefix-cloned follow-up logits diverged from CPU: max_diff={max_clone_diff}"
        );
    }

    #[cfg(feature = "wgpu")]
    #[test]
    #[ignore]
    fn bench_local_merlot_metal_vs_cpu() {
        use std::time::Instant;
        let cellar = crate::cellar::LocalCellar::open_default();
        let bottle = cellar.load_bottle("merlot").expect("merlot bottle installed");
        let sys = "You are Pinot, a concise local coding assistant. Available tools: web_lookup, memory_search, run_solid. ".repeat(14);

        for (label, use_cpu) in [("Apple M2 Metal", false), ("CPU NEON", true)] {
            let t_load = Instant::now();
            let model = Arc::new(if use_cpu {
                PinotModel::from_bottle_cpu(&bottle).unwrap()
            } else {
                PinotModel::from_bottle(&bottle).unwrap()
            });
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let mut s = PinotSession::new(model.clone(), Some(sys.clone()), Vec::new());
            let t_pre = Instant::now();
            let n_pre = s.prefill_system_prompt().unwrap();
            let pre_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let t_clone = Instant::now();
            let mut s2 = s.clone_prefix();
            let clone_ms = t_clone.elapsed().as_secs_f64() * 1000.0;

            let q_toks = model.tokenizer.encode("<|im_start|>user\nWrite a Rust is_prime function.<|im_end|>\n<|im_start|>assistant\n");
            let t_turn = Instant::now();
            let mut logits = s2.forward_tokens_prefill_batch(&q_toks, true).unwrap();
            let turn_ms = t_turn.elapsed().as_secs_f64() * 1000.0;

            // Measure 40 decode tokens WITH LM head
            let cfg = GenerationConfig { max_tokens: 40, temperature: 0.0, top_p: 1.0, top_k: 1, seed: Some(1), stop_sequences: vec![] };
            let mut rng = SampleRng(1);
            let mut ids = Vec::new();
            let t_dec = Instant::now();
            for _ in 0..40 {
                let tok = sample_logits(&logits, &cfg, &mut rng);
                ids.push(tok);
                logits = s2.forward_token(tok).unwrap();
            }
            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

            // Measure 20 tokens WITHOUT LM head (layers-only cost!)
            let t_nolm = Instant::now();
            for &tok in ids.iter().take(20) {
                s2.forward_token_prefill(tok).unwrap();
            }
            // Force sync via one final logits call
            let _ = s2.forward_token(ids[0]).unwrap();
            let nolm_ms = (t_nolm.elapsed().as_secs_f64() * 1000.0 - (dec_ms / 40.0)).max(0.1);

            eprintln!(
                "[{label} ({})] load={load_ms:.0}ms | cold_prefill={n_pre} tok in {pre_ms:.0}ms ({:.1} tok/s) | clone_prefix={clone_ms:.2}ms | warm_turn={} tok in {turn_ms:.0}ms | decode=40 tok in {dec_ms:.0}ms ({:.1} tok/s, {:.2} ms/tok) | layers_only={:.2} ms/tok | lm_head~={:.2} ms/tok",
                model.backend_name(),
                n_pre as f64 / (pre_ms / 1000.0),
                q_toks.len(),
                40.0 / (dec_ms / 1000.0),
                dec_ms / 40.0,
                nolm_ms / 20.0,
                (dec_ms / 40.0) - (nolm_ms / 20.0),
            );
        }
    }
}
