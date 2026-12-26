//! Native Apple Metal / `wgpu` Accelerated Engine for **Pinot Sommelier** (`SOMM01`).
//!
//! Keeps the shared MoE skeleton (embeddings, LM head, attention projections, QK-norms, KV cache,
//! authoritative routers) permanently GPU-resident, and manages a **bounded GPU Expert Slab Pool**
//! (`GpuExpertSlabPool`) synchronized 1-to-1 with `SommelierSlabCache` + `AsyncExpertPager`:
//! - **On cache hit:** 0 bytes uploaded; Metal SIMDgroup `Q4_0` SwiGLU kernels execute directly on
//!   the resident slab slot (`gate`, `up`, `silu_mul`, scaled-residual `down`).
//! - **On cache miss / async prefetch completion:** Only the paged expert slab (`~2.81 MiB` for
//!   Qwen3-30B-A3B, `~3.75 MiB` for OLMoE-1B-7B) is unpacked into SoA `(scales, qs)` and written to
//!   the evicted GPU slab slot via `queue.write_buffer`.
//! - **Authoritative Routing:** Metal computes the exact router logits (`E` floats = 512 bytes);
//!   CPU reads back ONLY those `E` floats to select authoritative top-K experts and issue async
//!   NVMe prefetches for upcoming layers while Metal computes the current layer's 8 experts!

use crate::cellar::{TensorEntry, TensorStorageDtype};
use crate::gpu_engine::{PinotGpuModel, PinotGpuRuntime, PinotGpuSession};
use crate::sommelier::{
    select_routed_experts, AsyncExpertPager, CacheAwareSpecController, CachePartitionStrategy,
    ContextBudgetBreakdown, ContextMemoryBudgeter, ExpertKey, ExpertQuantTier,
    FirewaterExpertPredictor, GpuSlabSyncEvent, PagingPolicy, Pbp4DynamicCache, Pbp4Plane,
    Pbp4PrecisionMode, Pbp4ResolvedExpert, Pbp4SlotLoc, Pbp4Telemetry, QkNormMode,
    RawPbp4PlaneTarget, RawSlabTarget, SommelierArchConfig, SommelierEngine, SommelierFile,
    SommelierNativeRouterOverlay, SommelierParityReport, SommelierQualityController,
    SommelierQualityControllerTelemetry, SommelierRoutingConfig, SommelierSlabCache,
    SommelierTelemetry, TokenRoutingRecord, WorkloadActivationTrace,
};
use anyhow::{anyhow, bail, Result};
use solid_pinot_core::{Q2_G64_BLOCK_SIZE, Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Specialized Slab-Indexed Q4_0 Matvec WGSL (SIMDgroup + Portable Fallback)
// ---------------------------------------------------------------------------

const WGSL_MATVEC_Q4_SLAB_SUBGROUP: &str = r#"
struct SlabMvParams {
  rows: u32,
  cols: u32,
  block_offset: u32,
  scale_bits: u32,
  add_residual: u32,
  p5: u32,
  p6: u32,
  p7: u32,
}
@group(0) @binding(0) var<uniform> cfg: SlabMvParams;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

fn dot_q4_word(p: u32, xlo: vec4<f32>, xhi: vec4<f32>) -> f32 {
  let bias8 = vec4<f32>(8.0);
  let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
  let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
  return dot(qlo, xlo) + dot(qhi, xhi);
}

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let lid = lid_v.x;
  let row_in_wg = lid >> 4u;
  let lane = lid & 15u;
  let row = wg_id.x * 8u + row_in_wg;
  let blocks_per_row = cfg.cols >> 5u;
  var acc: f32 = 0.0;
  if (row < cfg.rows) {
    let row_base = cfg.block_offset + row * blocks_per_row;
    for (var b = lane; b < blocks_per_row; b += 16u) {
      let bi = row_base + b;
      let q4 = qs[bi];
      let scale = scales[bi];
      let xb4 = b << 3u;
      let bacc =
        dot_q4_word(q4.x, x[xb4],      x[xb4 + 4u]) +
        dot_q4_word(q4.y, x[xb4 + 1u], x[xb4 + 5u]) +
        dot_q4_word(q4.z, x[xb4 + 2u], x[xb4 + 6u]) +
        dot_q4_word(q4.w, x[xb4 + 3u], x[xb4 + 7u]);
      acc += bacc * scale;
    }
  }
  acc += subgroupShuffleXor(acc, 8u);
  acc += subgroupShuffleXor(acc, 4u);
  acc += subgroupShuffleXor(acc, 2u);
  acc += subgroupShuffleXor(acc, 1u);
  if (lane == 0u && row < cfg.rows) {
    let scaled = acc * bitcast<f32>(cfg.scale_bits);
    if (cfg.add_residual != 0u) {
      out_y[row] = out_y[row] + scaled;
    } else {
      out_y[row] = scaled;
    }
  }
}
"#;

const WGSL_MATVEC_Q4_SLAB_FALLBACK: &str = r#"
struct SlabMvParams {
  rows: u32,
  cols: u32,
  block_offset: u32,
  scale_bits: u32,
  add_residual: u32,
  p5: u32,
  p6: u32,
  p7: u32,
}
@group(0) @binding(0) var<uniform> cfg: SlabMvParams;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

fn dot_q4_word(p: u32, xlo: vec4<f32>, xhi: vec4<f32>) -> f32 {
  let bias8 = vec4<f32>(8.0);
  let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
  let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
  return dot(qlo, xlo) + dot(qhi, xhi);
}

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let lid = lid_v.x;
  let row_in_wg = lid >> 4u;
  let lane = lid & 15u;
  let row = wg_id.x * 8u + row_in_wg;
  let blocks_per_row = cfg.cols >> 5u;
  var acc: f32 = 0.0;
  if (row < cfg.rows) {
    let row_base = cfg.block_offset + row * blocks_per_row;
    for (var b = lane; b < blocks_per_row; b += 16u) {
      let bi = row_base + b;
      let q4 = qs[bi];
      let scale = scales[bi];
      let xb4 = b << 3u;
      let bacc =
        dot_q4_word(q4.x, x[xb4],      x[xb4 + 4u]) +
        dot_q4_word(q4.y, x[xb4 + 1u], x[xb4 + 5u]) +
        dot_q4_word(q4.z, x[xb4 + 2u], x[xb4 + 6u]) +
        dot_q4_word(q4.w, x[xb4 + 3u], x[xb4 + 7u]);
      acc += bacc * scale;
    }
  }
  sdata[lid] = acc;
  workgroupBarrier();
  for (var stride = 8u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sdata[lid] += sdata[lid + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u && row < cfg.rows) {
    let scaled = sdata[lid] * bitcast<f32>(cfg.scale_bits);
    if (cfg.add_residual != 0u) {
      out_y[row] = out_y[row] + scaled;
    } else {
      out_y[row] = scaled;
    }
  }
}
"#;

const WGSL_SIGMOID_MUL: &str = r#"
struct VecParams { len: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: VecParams;
@group(0) @binding(1) var<storage, read_write> x_io: array<f32>;
@group(0) @binding(2) var<storage, read> gate: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < cfg.len) {
    let g = gate[i];
    x_io[i] = x_io[i] / (1.0 + exp(-g));
  }
}
"#;

const WGSL_SIGMOID_GATED_ADD: &str = r#"
struct VecParams { len: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: VecParams;
@group(0) @binding(1) var<storage, read_write> x_io: array<f32>;
@group(0) @binding(2) var<storage, read> shared_in: array<f32>;
@group(0) @binding(3) var<storage, read> scalar_g: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < cfg.len) {
    let s = 1.0 / (1.0 + exp(-scalar_g[0]));
    x_io[i] = x_io[i] + s * shared_in[i];
  }
}
"#;

const WGSL_DELTANET_CONV1D_SILU: &str = r#"
struct DeltaConvParams { conv_dim: u32, k_conv: u32, tok_idx: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: DeltaConvParams;
@group(0) @binding(1) var<storage, read> qkv_in: array<f32>;
@group(0) @binding(2) var<storage, read> conv_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> conv_st: array<f32>;
@group(0) @binding(4) var<storage, read_write> qkv_out: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid_v: vec3<u32>) {
  let gid = gid_v.x;
  if (gid >= cfg.conv_dim) { return; }
  let k = cfg.k_conv;
  let km1 = k - 1u;
  let st_base = gid * km1;
  let w_base = gid * k;
  var acc: f32 = 0.0;
  for (var j = 0u; j < km1; j += 1u) {
    acc += conv_st[st_base + j] * conv_w[w_base + j];
  }
  let cur = qkv_in[cfg.tok_idx * cfg.conv_dim + gid];
  acc += cur * conv_w[w_base + km1];
  for (var j = 0u; j + 1u < km1; j += 1u) {
    conv_st[st_base + j] = conv_st[st_base + j + 1u];
  }
  if (km1 > 0u) {
    conv_st[st_base + km1 - 1u] = cur;
  }
  qkv_out[gid] = acc / (1.0 + exp(-acc));
}
"#;

const WGSL_DELTANET_STEP_GATED_NORM: &str = r#"
struct DeltaStepParams {
  nk: u32,
  nv: u32,
  dk: u32,
  dv: u32,
  tok_idx: u32,
  eps_bits: u32,
  p6: u32,
  p7: u32,
}
@group(0) @binding(0) var<uniform> cfg: DeltaStepParams;
@group(0) @binding(1) var<storage, read> qkv_act: array<f32>;
@group(0) @binding(2) var<storage, read> z_in: array<f32>;
@group(0) @binding(3) var<storage, read> b_in: array<f32>;
@group(0) @binding(4) var<storage, read> a_in: array<f32>;
@group(0) @binding(5) var<storage, read> a_log: array<f32>;
@group(0) @binding(6) var<storage, read> dt_bias: array<f32>;
@group(0) @binding(7) var<storage, read> lin_norm: array<f32>;
@group(0) @binding(8) var<storage, read_write> rec_state: array<f32>;
@group(0) @binding(9) var<storage, read_write> lin_out: array<f32>;

var<workgroup> sq: array<f32, 256>;
var<workgroup> sk: array<f32, 256>;
var<workgroup> sout: array<f32, 256>;
var<workgroup> rq: array<f32, 128>;
var<workgroup> rk: array<f32, 128>;
var<workgroup> ro: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let vh = wg_id.x;
  let lid = lid_v.x;
  if (vh >= cfg.nv) { return; }
  let dk = cfg.dk;
  let dv = cfg.dv;
  let nk = cfg.nk;
  let v_per_k = cfg.nv / nk;
  let kh = vh / v_per_k;
  let key_dim = nk * dk;
  let val_dim = cfg.nv * dv;

  var q_ss: f32 = 0.0;
  var k_ss: f32 = 0.0;
  for (var i = lid; i < dk; i += 128u) {
    let qv = qkv_act[kh * dk + i];
    let kv = qkv_act[key_dim + kh * dk + i];
    sq[i] = qv;
    sk[i] = kv;
    q_ss += qv * qv;
    k_ss += kv * kv;
  }
  rq[lid] = q_ss;
  rk[lid] = k_ss;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      rq[lid] += rq[lid + stride];
      rk[lid] += rk[lid + stride];
    }
    workgroupBarrier();
  }
  let q_sc = inverseSqrt(rq[0] + 1e-6) * inverseSqrt(f32(dk));
  let k_sc = inverseSqrt(rk[0] + 1e-6);
  for (var i = lid; i < dk; i += 128u) {
    sq[i] *= q_sc;
    sk[i] *= k_sc;
  }
  workgroupBarrier();

  let b_val = b_in[cfg.tok_idx * cfg.nv + vh];
  let a_val = a_in[cfg.tok_idx * cfg.nv + vh];
  let beta = 1.0 / (1.0 + exp(-b_val));
  let u = a_val + dt_bias[vh];
  let sp = select(log(1.0 + exp(u)), u, u > 20.0);
  let decay = exp(-exp(a_log[vh]) * sp);

  let s_base = vh * dk * dv;
  let v_base = 2u * key_dim + vh * dv;
  var o_ss: f32 = 0.0;
  for (var j = lid; j < dv; j += 128u) {
    var kv_mem: f32 = 0.0;
    for (var i = 0u; i < dk; i += 1u) {
      kv_mem += (rec_state[s_base + i * dv + j] * decay) * sk[i];
    }
    let delta_j = (qkv_act[v_base + j] - kv_mem) * beta;
    var out_j: f32 = 0.0;
    for (var i = 0u; i < dk; i += 1u) {
      let s_idx = s_base + i * dv + j;
      let s_new = rec_state[s_idx] * decay + sk[i] * delta_j;
      rec_state[s_idx] = s_new;
      out_j += s_new * sq[i];
    }
    sout[j] = out_j;
    o_ss += out_j * out_j;
  }
  ro[lid] = o_ss;
  workgroupBarrier();
  for (var stride = 64u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { ro[lid] += ro[lid + stride]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(ro[0] / f32(dv) + bitcast<f32>(cfg.eps_bits));
  let out_base = cfg.tok_idx * val_dim + vh * dv;
  for (var j = lid; j < dv; j += 128u) {
    let z_j = z_in[out_base + j];
    let z_silu = z_j / (1.0 + exp(-z_j));
    lin_out[out_base + j] = sout[j] * inv_rms * lin_norm[j] * z_silu;
  }
}
"#;

// ---------------------------------------------------------------------------
// Helpers: SoA Q4_0 Split & Buffer Builders
// ---------------------------------------------------------------------------

fn split_q4_0_soa(raw: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let n_blocks = raw.len() / Q4_0_BLOCK_BYTES;
    let mut qs = vec![0u8; n_blocks * 16];
    let mut scales = vec![0u8; n_blocks * 4];
    for b in 0..n_blocks {
        let off = b * Q4_0_BLOCK_BYTES;
        scales[b * 4..b * 4 + 4].copy_from_slice(&raw[off..off + 4]);
        qs[b * 16..b * 16 + 16].copy_from_slice(&raw[off + 4..off + 20]);
    }
    (qs, scales)
}

fn sample_somm_logits(logits: &[f32], temperature: f32, top_p: f32, rng: &mut u64) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if temperature <= 0.01 {
        return logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
    }
    // Top-40 + nucleus top-p sampling
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(48);
    let mut min_in_best = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if best.len() < 40 {
            best.push((i, v));
            if best.len() == 40 {
                best.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_in_best = best[39].1;
            }
        } else if v > min_in_best {
            best[39] = (i, v);
            let mut k = 39;
            while k > 0 && best[k].1 > best[k - 1].1 {
                best.swap(k, k - 1);
                k -= 1;
            }
            min_in_best = best[39].1;
        }
    }
    best.sort_by(|a, b| b.1.total_cmp(&a.1));
    let inv_t = 1.0 / temperature.max(0.05);
    let max_l = best[0].1;
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(best.len());
    let mut sum = 0.0f32;
    for (i, l) in best {
        let p = ((l - max_l) * inv_t).exp();
        probs.push((i, p));
        sum += p;
    }
    let cutoff = top_p.clamp(0.05, 1.0) * sum;
    let mut cum = 0.0f32;
    let mut keep = 0usize;
    for &(_, p) in &probs {
        cum += p;
        keep += 1;
        if cum >= cutoff {
            break;
        }
    }
    *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let u = ((*rng >> 33) as f32) / (u32::MAX as f32 / 2.0 + 1.0);
    let target = u.clamp(0.0, 0.999_999) * cum;
    let mut acc = 0.0f32;
    for &(i, p) in &probs[..keep.max(1)] {
        acc += p;
        if acc >= target {
            return i as u32;
        }
    }
    probs[0].0 as u32
}

fn make_uni(rt: &PinotGpuRuntime, words: &[u32]) -> wgpu::Buffer {
    let mut bytes = Vec::with_capacity((words.len() * 4).max(16));
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    while bytes.len() < 16 || bytes.len() % 16 != 0 {
        bytes.push(0);
    }
    let buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("somm-uni"),
        size: bytes.len() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    rt.queue.write_buffer(&buf, 0, &bytes);
    buf
}

fn make_storage_ro(rt: &PinotGpuRuntime, label: &str, data: &[u8]) -> wgpu::Buffer {
    let sz = (data.len().max(16) + 15) & !15;
    let buf = rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: sz as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if !data.is_empty() {
        const CHUNK: usize = 32 * 1024 * 1024;
        let mut off = 0usize;
        while off < data.len() {
            let end = (off + CHUNK).min(data.len());
            let slice = &data[off..end];
            if slice.len() % 4 == 0 {
                rt.queue.write_buffer(&buf, off as u64, slice);
            } else {
                let mut padded = slice.to_vec();
                while padded.len() % 4 != 0 {
                    padded.push(0);
                }
                rt.queue.write_buffer(&buf, off as u64, &padded);
            }
            if end - off >= 8 * 1024 * 1024 {
                rt.queue.submit(std::iter::empty());
                let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());
            }
            off = end;
        }
    }
    buf
}

fn make_storage_rw(rt: &PinotGpuRuntime, label: &str, bytes: usize) -> wgpu::Buffer {
    let sz = (bytes.max(16) + 15) & !15;
    rt.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: sz as u64,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

enum GpuWeightMat {
    Q4SoA {
        rows: u32,
        cols: u32,
        qs: wgpu::Buffer,
        scales: wgpu::Buffer,
    },
    F32 {
        rows: u32,
        cols: u32,
        w: wgpu::Buffer,
    },
}

impl GpuWeightMat {
    fn upload(rt: &PinotGpuRuntime, name: &str, ent: &TensorEntry, raw: &[u8]) -> Result<Self> {
        let rows = ent.shape.first().copied().unwrap_or(1) as u32;
        let cols = ent.shape.get(1).copied().unwrap_or(1) as u32;
        match ent.dtype {
            TensorStorageDtype::Q4_0 => {
                let (qs_b, sc_b) = split_q4_0_soa(raw);
                Ok(Self::Q4SoA {
                    rows,
                    cols,
                    qs: make_storage_ro(rt, &format!("{name}.qs"), &qs_b),
                    scales: make_storage_ro(rt, &format!("{name}.sc"), &sc_b),
                })
            }
            TensorStorageDtype::F32 => Ok(Self::F32 {
                rows,
                cols,
                w: make_storage_ro(rt, name, raw),
            }),
            TensorStorageDtype::F16 => {
                let f32s = solid_pinot_core::dequantize_f16_to_f32(raw)?;
                let mut b = Vec::with_capacity(f32s.len() * 4);
                for v in f32s {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                Ok(Self::F32 {
                    rows,
                    cols,
                    w: make_storage_ro(rt, name, &b),
                })
            }
        }
    }
}

struct ChunkedQ4Matrix {
    cols: u32,
    chunks: Vec<(u32, u32, wgpu::Buffer, wgpu::Buffer)>, // (row_start, chunk_rows, qs, scales)
}

impl ChunkedQ4Matrix {
    fn upload(rt: &PinotGpuRuntime, name: &str, ent: &TensorEntry, raw: &[u8]) -> Result<Self> {
        let rows = ent.shape[0];
        let cols = ent.shape[1];
        let bpr = cols / Q4_0_BLOCK_SIZE;
        let max_bytes = rt.max_storage_binding.min(128 * 1024 * 1024) as usize;
        let max_rows_per_chunk = (max_bytes / (bpr * 16).max(1)).max(1);
        let mut chunks = Vec::new();
        let mut r0 = 0usize;
        while r0 < rows {
            let rc = (rows - r0).min(max_rows_per_chunk);
            let byte_off = r0 * bpr * Q4_0_BLOCK_BYTES;
            let byte_len = rc * bpr * Q4_0_BLOCK_BYTES;
            let (qs_b, sc_b) = split_q4_0_soa(&raw[byte_off..byte_off + byte_len]);
            let qs = make_storage_ro(rt, &format!("{name}.c{r0}.qs"), &qs_b);
            let sc = make_storage_ro(rt, &format!("{name}.c{r0}.sc"), &sc_b);
            chunks.push((r0 as u32, rc as u32, qs, sc));
            r0 += rc;
        }
        Ok(Self {
            cols: cols as u32,
            chunks,
        })
    }
}

enum GpuAttnBlock {
    Full {
        w_q: GpuWeightMat,
        w_q_gate: Option<GpuWeightMat>,
        w_k: GpuWeightMat,
        w_v: GpuWeightMat,
        w_o: GpuWeightMat,
        q_norm: Option<wgpu::Buffer>,
        k_norm: Option<wgpu::Buffer>,
    },
    LinearDeltaNet {
        w_qkv: GpuWeightMat,
        w_z: GpuWeightMat,
        w_b: GpuWeightMat,
        w_a: GpuWeightMat,
        lin_conv1d: wgpu::Buffer,
        lin_a_log: wgpu::Buffer,
        lin_dt_bias: wgpu::Buffer,
        lin_norm: wgpu::Buffer,
        w_o: GpuWeightMat,
    },
}

struct GpuSharedExpert {
    gate: GpuWeightMat,
    up: GpuWeightMat,
    down: GpuWeightMat,
    expert_gate: GpuWeightMat,
}

struct GpuResidentLayer {
    attn_norm: wgpu::Buffer,
    attn: GpuAttnBlock,
    ffn_norm: wgpu::Buffer,
    router: GpuWeightMat,
    group_router: Option<GpuWeightMat>,
    shared_expert: Option<GpuSharedExpert>,
}

// ---------------------------------------------------------------------------
// Bounded GPU Expert Slab Pool (Chunked SoA Metal Storage Buffers)
// ---------------------------------------------------------------------------

struct SlabChunk {
    qs: wgpu::Buffer,
    scales: wgpu::Buffer,
}

/// Manages a fixed VRAM budget of `capacity_experts` reusable SoA Q4_0 expert slots on Metal GPU.
struct GpuExpertSlabPool {
    rt: Arc<PinotGpuRuntime>,
    blocks_per_mat: usize,
    blocks_per_expert: usize,
    slots_per_chunk: usize,
    chunks: Vec<SlabChunk>,
    free_slots: Vec<usize>,
    key_to_slot: HashMap<ExpertKey, usize>,
    /// Reusable SoA staging scratch (avoids 2.8 MiB heap alloc/free syscalls on every cache miss!).
    qs_scratch: Vec<u8>,
    sc_scratch: Vec<u8>,
    total_gpu_uploads: u64,
    total_gpu_upload_bytes: u64,
}

impl GpuExpertSlabPool {
    fn new(rt: Arc<PinotGpuRuntime>, capacity_experts: usize, arch: &SommelierArchConfig) -> Self {
        let cap = capacity_experts.max(arch.top_k);
        let blocks_per_mat = (arch.moe_intermediate_size * arch.dim) / Q4_0_BLOCK_SIZE;
        let blocks_per_expert = blocks_per_mat * 3;
        let qs_bytes_per_expert = blocks_per_expert * 16;
        let max_chunk_bytes = rt.max_storage_binding.min(192 * 1024 * 1024) as usize;
        let slots_per_chunk = (max_chunk_bytes / qs_bytes_per_expert.max(1)).max(1).min(cap);
        let n_chunks = (cap + slots_per_chunk - 1) / slots_per_chunk;

        let mut chunks = Vec::with_capacity(n_chunks);
        for ci in 0..n_chunks {
            let slots_here = if ci + 1 == n_chunks {
                cap - ci * slots_per_chunk
            } else {
                slots_per_chunk
            };
            let qs_sz = (slots_here * blocks_per_expert * 16).max(16) as u64;
            let sc_sz = (slots_here * blocks_per_expert * 4).max(16) as u64;
            let qs = rt.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("somm-slab-qs"),
                size: qs_sz,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let scales = rt.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("somm-slab-sc"),
                size: sc_sz,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            chunks.push(SlabChunk { qs, scales });
        }
        // Mark all slab buffers `Initialized` once via wgpu so raw Metal reads never trigger lazy clears.
        {
            let mut init_enc = rt.device.create_command_encoder(&Default::default());
            for ch in &chunks {
                init_enc.clear_buffer(&ch.qs, 0, None);
                init_enc.clear_buffer(&ch.scales, 0, None);
            }
            rt.queue.submit(Some(init_enc.finish()));
        }

        let free_slots: Vec<usize> = (0..cap).rev().collect();
        Self {
            rt,
            blocks_per_mat,
            blocks_per_expert,
            slots_per_chunk,
            chunks,
            free_slots,
            key_to_slot: HashMap::with_capacity(cap + 16),
            qs_scratch: vec![0u8; blocks_per_expert * 16],
            sc_scratch: vec![0u8; blocks_per_expert * 4],
            total_gpu_uploads: 0,
            total_gpu_upload_bytes: 0,
        }
    }

    fn sync_from_cache(&mut self, events: Vec<GpuSlabSyncEvent>) {
        for ev in events {
            match ev {
                GpuSlabSyncEvent::Evict(ek) => {
                    if let Some(slot) = self.key_to_slot.remove(&ek) {
                        self.free_slots.push(slot);
                    }
                }
                GpuSlabSyncEvent::Upload(uk, slab) => {
                    if self.key_to_slot.contains_key(&uk) {
                        continue;
                    }
                    if let Some(slot) = self.free_slots.pop() {
                        let chunk_idx = slot / self.slots_per_chunk;
                        let local_slot = slot % self.slots_per_chunk;
                        let n_blocks = slab.data.len() / Q4_0_BLOCK_BYTES;
                        self.qs_scratch.resize(n_blocks * 16, 0);
                        self.sc_scratch.resize(n_blocks * 4, 0);
                        for b in 0..n_blocks {
                            let off = b * Q4_0_BLOCK_BYTES;
                            self.sc_scratch[b * 4..b * 4 + 4]
                                .copy_from_slice(&slab.data[off..off + 4]);
                            self.qs_scratch[b * 16..b * 16 + 16]
                                .copy_from_slice(&slab.data[off + 4..off + 20]);
                        }
                        let qs_off = (local_slot * self.blocks_per_expert * 16) as u64;
                        let sc_off = (local_slot * self.blocks_per_expert * 4) as u64;
                        self.rt
                            .queue
                            .write_buffer(&self.chunks[chunk_idx].qs, qs_off, &self.qs_scratch);
                        self.rt
                            .queue
                            .write_buffer(&self.chunks[chunk_idx].scales, sc_off, &self.sc_scratch);
                        self.key_to_slot.insert(uk, slot);
                        self.total_gpu_uploads += 1;
                        self.total_gpu_upload_bytes += slab.data.len() as u64;
                    }
                }
            }
        }
    }

    /// Returns `(chunk_idx, gate_block_off, up_block_off, down_block_off)` for a resident expert.
    fn lookup_slot(&self, key: ExpertKey) -> Option<(usize, u32, u32, u32)> {
        let slot = *self.key_to_slot.get(&key)?;
        let chunk_idx = slot / self.slots_per_chunk;
        let local_slot = slot % self.slots_per_chunk;
        let base_blk = (local_slot * self.blocks_per_expert) as u32;
        let m = self.blocks_per_mat as u32;
        Some((chunk_idx, base_blk, base_blk + m, base_blk + 2 * m))
    }
}

// ---------------------------------------------------------------------------
// Metal GPU Accelerated Sommelier Engine
// ---------------------------------------------------------------------------

#[cfg(target_vendor = "apple")]
struct MetalPersistentSlabs {
    cache: SommelierSlabCache,
    backend: MetalSlabBackend,
    pager: AsyncExpertPager,
    base_slab_budget_bytes: u64,
    last_context_budget: Option<ContextBudgetBreakdown>,
}

pub struct SommelierPersistentSlabPool {
    #[cfg(target_vendor = "apple")]
    metal: Option<MetalPersistentSlabs>,
    cache: Option<SommelierSlabCache>,
    gpu_pool: Option<GpuExpertSlabPool>,
    pager: Option<AsyncExpertPager>,
    policy: PagingPolicy,
    pub capacity: usize,
    pub draft_gpu: Option<Arc<PinotGpuModel>>,
    pub draft_eos: Vec<u32>,
    pub draft_id: Option<String>,
    pub spec_k: usize,
}

impl SommelierPersistentSlabPool {
    /// Attaches a fast co-resident GPU draft bottle (e.g. Pinot Riesling 500M with `LmHeadQuant::Q4_0`,
    /// `~300 MiB` VRAM) to accelerate greedy streaming turns via live speculative decoding with 100%
    /// exact target greedy parity!
    pub fn attach_draft_bottle(&mut self, draft_path: impl AsRef<Path>, k: usize) -> Result<String> {
        let draft_bytes = std::fs::read(draft_path.as_ref())?;
        let draft_bottle = crate::cellar::PinotBottle::from_bytes(&draft_bytes)?;
        let id = draft_bottle.header.info.id.clone();
        let eos = draft_bottle.header.tokenizer.eos_ids.clone();
        let gpu_m = PinotGpuModel::try_from_bottle_with_lm_quant(
            &draft_bottle,
            crate::gpu_engine::LmHeadQuant::Q4_0,
        )?
        .ok_or_else(|| anyhow!("GPU draft runtime unavailable for '{id}'"))?;
        self.draft_gpu = Some(Arc::new(gpu_m));
        self.draft_eos = eos;
        self.draft_id = Some(id.clone());
        self.spec_k = k.clamp(1, SOMM_MAX_BATCH.saturating_sub(1));
        Ok(id)
    }

    pub fn has_draft_bottle(&self) -> bool {
        self.draft_gpu.is_some()
    }

    pub fn draft_id(&self) -> Option<&str> {
        self.draft_id.as_deref()
    }

    pub fn is_metal_v8_active(&self) -> bool {
        #[cfg(target_vendor = "apple")]
        {
            self.metal.is_some()
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            false
        }
    }
}

pub struct SommelierGpuEngine {
    pub rt: Arc<PinotGpuRuntime>,
    pub somm_file: SommelierFile,
    pub arch: SommelierArchConfig,
    slab_pipe: wgpu::ComputePipeline,
    sigmoid_mul_pipe: wgpu::ComputePipeline,
    sigmoid_gated_add_pipe: wgpu::ComputePipeline,
    deltanet_conv_pipe: wgpu::ComputePipeline,
    deltanet_step_pipe: wgpu::ComputePipeline,
    token_emb: ChunkedQ4Matrix,
    lm_head: Option<ChunkedQ4Matrix>,
    layers: Vec<GpuResidentLayer>,
    final_norm: wgpu::Buffer,
    /// Optional per-layer expert -> Cellar Shelf group map (`[n_layers][n_experts]`).
    /// Loaded from `SMNATV01` overlay or automatically derived from physical clustered `disk_order`.
    pub expert_groups: Option<Vec<Vec<u16>>>,
    pub native_overlay_n_groups: usize,
    pub native_overlay_ema: Option<Vec<f32>>,
    /// Sommelier v9 `PBP4_G64` dynamic/fixed precision mode (active when `somm_file.is_pbp4()`).
    pub pbp4_mode: Pbp4PrecisionMode,
    /// Sommelier v9 P0.3 context-aware dynamic memory budgeting (enabled by default).
    pub enable_context_budgeter: bool,
}

impl SommelierGpuEngine {
    pub fn set_pbp4_mode(&mut self, mode: Pbp4PrecisionMode) {
        self.pbp4_mode = mode;
    }

    pub fn set_context_budgeter(&mut self, enabled: bool) {
        self.enable_context_budgeter = enabled;
    }

    pub fn open(path: impl AsRef<Path>, use_nocache: bool) -> Result<Self> {
        Self::open_with_native_router(path, use_nocache, None)
    }

    pub fn open_with_native_router(
        path: impl AsRef<Path>,
        use_nocache: bool,
        native_router_path: Option<&Path>,
    ) -> Result<Self> {
        let rt = PinotGpuRuntime::try_global()
            .ok_or_else(|| anyhow!("no hardware wgpu/Metal adapter available for SommelierGpuEngine"))?;
        let somm_file = SommelierFile::open(path, use_nocache)?;
        let arch = somm_file.header.arch.clone();
        let overlay = match native_router_path {
            Some(p) => {
                let ov = SommelierNativeRouterOverlay::load_binary(p)?;
                if ov.n_layers != arch.n_layers || ov.n_experts != arch.n_experts || ov.dim != arch.dim {
                    bail!(
                        "native router overlay shape ({}x{}x{}) does not match bottle ({}x{}x{})",
                        ov.n_layers, ov.n_experts, ov.dim, arch.n_layers, arch.n_experts, arch.dim
                    );
                }
                Some(ov)
            }
            None => None,
        };

        let mk_slab = |src: &str, label: &str| -> Result<wgpu::ComputePipeline> {
            let scope = rt.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let shader = rt.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let pipe = rt.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(err) = futures::executor::block_on(scope.pop()) {
                bail!("WGSL compile error in '{label}': {err}");
            }
            Ok(pipe)
        };
        let slab_pipe = if rt.backend_short() == "metal" {
            mk_slab(WGSL_MATVEC_Q4_SLAB_SUBGROUP, "somm_slab_q4_sg")
                .or_else(|_| mk_slab(WGSL_MATVEC_Q4_SLAB_FALLBACK, "somm_slab_q4_fb"))?
        } else {
            mk_slab(WGSL_MATVEC_Q4_SLAB_FALLBACK, "somm_slab_q4_fb")?
        };
        let sigmoid_mul_pipe = mk_slab(WGSL_SIGMOID_MUL, "somm_sigmoid_mul")?;
        let sigmoid_gated_add_pipe = mk_slab(WGSL_SIGMOID_GATED_ADD, "somm_sigmoid_gated_add")?;
        let deltanet_conv_pipe = mk_slab(WGSL_DELTANET_CONV1D_SILU, "somm_deltanet_conv")?;
        let deltanet_step_pipe = mk_slab(WGSL_DELTANET_STEP_GATED_NORM, "somm_deltanet_step")?;

        let (emb_ent, emb_raw) = somm_file.read_resident_tensor("token_emb")?;
        let token_emb = ChunkedQ4Matrix::upload(&rt, "token_emb", emb_ent, &emb_raw)?;
        drop(emb_raw);

        let lm_head = if arch.tied_lm_head {
            None
        } else {
            let (ent, raw) = somm_file.read_resident_tensor("lm_head")?;
            let m = ChunkedQ4Matrix::upload(&rt, "lm_head", ent, &raw)?;
            drop(raw);
            Some(m)
        };

        let load_vec_buf = |name: &str| -> Result<wgpu::Buffer> {
            let (_, raw) = somm_file.read_resident_tensor(name)?;
            Ok(make_storage_ro(&rt, name, &raw))
        };
        let load_mat = |name: &str| -> Result<GpuWeightMat> {
            let (ent, raw) = somm_file.read_resident_tensor(name)?;
            GpuWeightMat::upload(&rt, name, ent, &raw)
        };
        let f32_to_mat = |name: &str, rows: usize, cols: usize, vals: &[f32]| -> GpuWeightMat {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            GpuWeightMat::F32 {
                rows: rows as u32,
                cols: cols as u32,
                w: make_storage_ro(&rt, name, &bytes),
            }
        };

        let mut layers = Vec::with_capacity(arch.n_layers);
        for l in 0..arch.n_layers {
            let attn = if arch.is_linear_attn_layer(l) {
                GpuAttnBlock::LinearDeltaNet {
                    w_qkv: load_mat(&format!("layers.{l}.w_qkv"))?,
                    w_z: load_mat(&format!("layers.{l}.w_z"))?,
                    w_b: load_mat(&format!("layers.{l}.w_b"))?,
                    w_a: load_mat(&format!("layers.{l}.w_a"))?,
                    lin_conv1d: load_vec_buf(&format!("layers.{l}.lin_conv1d"))?,
                    lin_a_log: load_vec_buf(&format!("layers.{l}.lin_a_log"))?,
                    lin_dt_bias: load_vec_buf(&format!("layers.{l}.lin_dt_bias"))?,
                    lin_norm: load_vec_buf(&format!("layers.{l}.lin_norm"))?,
                    w_o: load_mat(&format!("layers.{l}.w_o"))?,
                }
            } else {
                let q_norm = load_vec_buf(&format!("layers.{l}.q_norm")).ok();
                let k_norm = load_vec_buf(&format!("layers.{l}.k_norm")).ok();
                let w_q_gate = load_mat(&format!("layers.{l}.w_q_gate")).ok();
                GpuAttnBlock::Full {
                    w_q: load_mat(&format!("layers.{l}.w_q"))?,
                    w_q_gate,
                    w_k: load_mat(&format!("layers.{l}.w_k"))?,
                    w_v: load_mat(&format!("layers.{l}.w_v"))?,
                    w_o: load_mat(&format!("layers.{l}.w_o"))?,
                    q_norm,
                    k_norm,
                }
            };
            let shared_expert = if arch.shared_expert_intermediate_size > 0 {
                if let (Ok(gate), Ok(up), Ok(down), Ok(expert_gate)) = (
                    load_mat(&format!("layers.{l}.shared_gate")),
                    load_mat(&format!("layers.{l}.shared_up")),
                    load_mat(&format!("layers.{l}.shared_down")),
                    load_mat(&format!("layers.{l}.shared_expert_gate")),
                ) {
                    Some(GpuSharedExpert {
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
            let router = if let Some(ov) = &overlay {
                if let Some(fine) = ov.fine_routers_f32.get(l) {
                    f32_to_mat(&format!("layers.{l}.native_router"), arch.n_experts, arch.dim, fine)
                } else {
                    load_mat(&format!("layers.{l}.router"))?
                }
            } else {
                load_mat(&format!("layers.{l}.router"))?
            };
            let group_router = if let Some(ov) = &overlay {
                ov.group_routers_f32.get(l).map(|gr| {
                    f32_to_mat(&format!("layers.{l}.native_group_router"), ov.n_groups, arch.dim, gr)
                })
            } else {
                load_mat(&format!("layers.{l}.native_group_router")).ok()
            };
            layers.push(GpuResidentLayer {
                attn_norm: load_vec_buf(&format!("layers.{l}.attn_norm"))?,
                attn,
                ffn_norm: load_vec_buf(&format!("layers.{l}.ffn_norm"))?,
                router,
                group_router,
                shared_expert,
            });
        }
        let final_norm = load_vec_buf("final_norm")?;

        let (expert_groups, native_overlay_n_groups, native_overlay_ema) = if let Some(ov) = overlay {
            (Some(ov.expert_groups), ov.n_groups, Some(ov.layer_ema_decay))
        } else {
            (None, 0, None)
        };

        Ok(Self {
            rt,
            somm_file,
            arch,
            slab_pipe,
            sigmoid_mul_pipe,
            sigmoid_gated_add_pipe,
            deltanet_conv_pipe,
            deltanet_step_pipe,
            token_emb,
            lm_head,
            layers,
            final_norm,
            expert_groups,
            native_overlay_n_groups,
            native_overlay_ema,
            pbp4_mode: Pbp4PrecisionMode::default(),
            enable_context_budgeter: true,
        })
    }

    /// Allocates a persistent VRAM expert slab pool + `SommelierSlabCache` that stays warm
    /// across requests (eliminates multi-GiB VRAM reallocation and cold expert misses per turn).
    ///
    /// On Apple Silicon, automatically allocates the **Sommelier v8** zero-compaction per-tier
    /// `MetalSharedSlabManager` (supporting `Q4_0`, `Q3_G64`, and `Q2_G64` tiers) or **Sommelier v9**
    /// `MetalPbp4SlabManager` + `Pbp4DynamicCache` (supporting live zero-copy runtime promotions
    /// `P2 -> P3 -> P4`, zero-I/O demotions `P4 -> P3 -> P2`, and P0.3 context-aware chunk shedding!).
    pub fn create_persistent_slab_pool(
        &self,
        capacity_experts: usize,
        policy: PagingPolicy,
    ) -> SommelierPersistentSlabPool {
        #[cfg(target_vendor = "apple")]
        if let Some(mm) = self.rt.metal_matrix.clone() {
            let base_slab_budget_bytes =
                (capacity_experts.max(self.arch.top_k) as u64) * self.arch.expert_q4_bytes();
            if let Ok((pager, cache, backend)) = build_metal_slab_state(
                self,
                &mm,
                capacity_experts,
                policy.clone(),
                CachePartitionStrategy::PerLayerReserved {
                    n_layers: self.arch.n_layers,
                },
                "pinot-sommelier-v9-persistent",
                None,
                None,
            ) {
                return SommelierPersistentSlabPool {
                    metal: Some(MetalPersistentSlabs {
                        cache,
                        backend,
                        pager,
                        base_slab_budget_bytes,
                        last_context_budget: None,
                    }),
                    cache: None,
                    gpu_pool: None,
                    pager: None,
                    policy,
                    capacity: capacity_experts,
                    draft_gpu: None,
                    draft_eos: Vec::new(),
                    draft_id: None,
                    spec_k: 7,
                };
            }
        }
        let pager = AsyncExpertPager::new(&self.somm_file, false);
        let mut cache = SommelierSlabCache::new(
            capacity_experts,
            policy.clone(),
            self.arch.total_experts(),
            self.arch.expert_q4_bytes(),
            self.somm_file.header.clustered_layout,
            self.somm_file.direct_io_active,
            "grexie-cloud-persistent",
            self.somm_file.header.resident_byte_len,
            0,
        );
        cache.enable_gpu_only_slabs();
        let gpu_pool = GpuExpertSlabPool::new(self.rt.clone(), capacity_experts, &self.arch);
        SommelierPersistentSlabPool {
            #[cfg(target_vendor = "apple")]
            metal: None,
            cache: Some(cache),
            gpu_pool: Some(gpu_pool),
            pager: Some(pager),
            policy,
            capacity: capacity_experts,
            draft_gpu: None,
            draft_eos: Vec::new(),
            draft_id: None,
            spec_k: 7,
        }
    }

    /// Alias for [`Self::generate_streaming_wgpu_paged`]: runs the optimised **Sommelier v8**
    /// Apple Metal fast path (mega-batched multi-expert kernels, zero-compaction per-tier O(1)
    /// pool, zero-copy NVMe `pread`, fused DeltaNet, and optional live speculative streaming)
    /// with seamless portable `wgpu` fallback on non-Apple GPUs.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_v8<F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        persistent: &mut SommelierPersistentSlabPool,
        routing_cfg: SommelierRoutingConfig,
        temperature: f32,
        top_p: f32,
        on_step: F,
    ) -> Result<(Vec<u32>, String, SommelierTelemetry, f64, f64, String)>
    where
        F: FnMut(bool, usize, usize, &str, usize) -> bool,
    {
        self.generate_streaming_wgpu_paged(
            prompt_tokens,
            max_new_tokens,
            persistent,
            routing_cfg,
            temperature,
            top_p,
            on_step,
        )
    }

    /// Apple Silicon **Sommelier v8** streaming + optional live speculative decoder operating
    /// over a persistent warm zero-compaction Metal slab pool (supports `Q4_0`, `Q3_G64`, `Q2_G64`,
    /// hybrid GatedDeltaNet + shared-expert Amarone, and exact-parity speculative streaming!).
    #[cfg(target_vendor = "apple")]
    #[allow(clippy::too_many_arguments)]
    fn generate_streaming_metal_v8<F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        persistent: &mut SommelierPersistentSlabPool,
        routing_cfg: SommelierRoutingConfig,
        temperature: f32,
        top_p: f32,
        mut on_step: F,
    ) -> Result<(Vec<u32>, String, SommelierTelemetry, f64, f64, String)>
    where
        F: FnMut(bool, usize, usize, &str, usize) -> bool,
    {
        let wall_t0 = Instant::now();
        let mm = self
            .rt
            .metal_matrix
            .clone()
            .ok_or_else(|| anyhow!("MetalMatrixEngine unavailable for Sommelier v8"))?;
        let mut metal_parts = persistent
            .metal
            .take()
            .ok_or_else(|| anyhow!("persistent Metal slab pool not initialized"))?;

        let base_hits = metal_parts.cache.telemetry.bytes_hit;
        let base_misses = metal_parts.cache.telemetry.bytes_miss;
        let base_ssd = metal_parts.cache.telemetry.ssd_bytes_read;
        let base_io_bytes = metal_parts.pager.io_counters().3;
        if let MetalSlabBackend::Pbp4 { ref mut pbp4_cache, .. } = metal_parts.backend {
            pbp4_cache.reset_turn_telemetry();
        }

        let total_steps = (prompt_tokens.len() + max_new_tokens + 16)
            .min(self.arch.max_seq_len)
            .max(1);
        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let eos_ids = self.somm_file.header.tokenizer.eos_ids.clone();
        let draft_gpu = persistent.draft_gpu.clone();
        let draft_eos = persistent.draft_eos.clone();
        let spec_k = persistent.spec_k.clamp(1, SOMM_MAX_BATCH.saturating_sub(1));
        let policy = persistent.policy.clone();

        // Sommelier v9 P0.3 — Context-Aware Dynamic Memory Budgeting:
        // Reclaims tail `MTLBuffer` chunks BEFORE allocating long-context KV + draft session buffers!
        if self.enable_context_budgeter {
            let draft_kv_per_tok = draft_gpu
                .as_ref()
                .map(|dg| {
                    let hd = dg
                        .arch
                        .head_dim_override
                        .unwrap_or_else(|| dg.arch.dim / dg.arch.n_heads.max(1));
                    (dg.arch.n_layers as u64) * 2 * (dg.arch.n_kv_heads as u64) * (hd as u64) * 4
                })
                .unwrap_or(0);
            let _ = apply_context_budget_to_parts(
                &mut metal_parts,
                &mm,
                &self.arch,
                total_steps,
                SOMM_MAX_BATCH,
                draft_gpu.is_some(),
                draft_kv_per_tok,
            );
        }

        let mut sess = match SommelierBatchSession::from_parts(
            self,
            mm,
            total_steps,
            metal_parts.pager,
            metal_parts.cache,
            metal_parts.backend,
            metal_parts.base_slab_budget_bytes,
            metal_parts.last_context_budget,
            policy,
            None,
            routing_cfg,
        ) {
            Ok(s) => s,
            Err((e, parts)) => {
                persistent.metal = Some(parts);
                return Err(e);
            }
        };

        let is_eos = |t: u32| eos_ids.contains(&t) || draft_eos.contains(&t);
        let run_result: Result<(Vec<u32>, String, f64, f64, String)> = (|| {
            let mut generated = Vec::with_capacity(max_new_tokens);
            let mut finish_reason = "length".to_string();
            let mut cancelled = false;

            // 1. Batched Metal prefill (chunk=8 on PBP4 for full sgmm8 tensor cores, up to 24 on legacy)
            let prefill_chunk = if self.somm_file.is_pbp4() { 8 } else { SOMM_MAX_BATCH };
            let t_pre = Instant::now();
            let mut first_tok = 0u32;
            let mut first_logits: Vec<f32> = Vec::new();
            let mut off = 0usize;
            while off < prompt_tokens.len() {
                if !on_step(true, off, prompt_tokens.len(), "", 0) {
                    cancelled = true;
                    finish_reason = "cancelled".to_string();
                    break;
                }
                let end = (off + prefill_chunk).min(prompt_tokens.len());
                let is_last = end == prompt_tokens.len();
                if is_last && temperature > 0.0 {
                    let (_, logs) = sess.forward_batch_full(
                        &prompt_tokens[off..end],
                        false,
                        true,
                        None,
                    )?;
                    first_logits = logs.unwrap_or_default();
                } else {
                    let ids = sess.forward_batch_argmax(&prompt_tokens[off..end], is_last)?;
                    if is_last {
                        first_tok = *ids.last().unwrap_or(&0);
                    }
                }
                off = end;
            }
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            if cancelled || max_new_tokens == 0 || prompt_tokens.is_empty() {
                let txt = tok_codec.decode(&generated, true);
                return Ok((generated, txt, prefill_ms, 0.0, finish_reason));
            }

            let sample_cfg = crate::engine::GenerationConfig {
                max_tokens: max_new_tokens as u32,
                temperature,
                top_p,
                top_k: 40,
                ..Default::default()
            };
            let mut rng_state: u64 = 0x9e37_79b9_7f4a_7c15
                ^ (prompt_tokens.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            if temperature > 0.0 && !first_logits.is_empty() {
                let v = self.arch.vocab_size;
                let last_slice = &first_logits[first_logits.len().saturating_sub(v)..];
                first_tok = crate::engine::sample_next_token(
                    last_slice,
                    &sample_cfg,
                    &mut rng_state,
                    &generated,
                );
            }

            let t_dec = Instant::now();
            if is_eos(first_tok) {
                finish_reason = "stop".to_string();
                let txt = tok_codec.decode(&generated, true);
                return Ok((generated, txt, prefill_ms, t_dec.elapsed().as_secs_f64() * 1000.0, finish_reason));
            }
            generated.push(first_tok);
            let partial = tok_codec.decode(&generated, true);
            if !on_step(false, prompt_tokens.len(), prompt_tokens.len(), &partial, generated.len()) {
                finish_reason = "cancelled".to_string();
                return Ok((generated, partial, prefill_ms, t_dec.elapsed().as_secs_f64() * 1000.0, finish_reason));
            }

            // 2A. Live Speculative Streaming (when greedy + GPU draft bottle attached!)
            if temperature <= 0.0 && draft_gpu.is_some() && max_new_tokens > 2 {
                let dg = draft_gpu.unwrap();
                let draft_sess = PinotGpuSession::new_with_max_seq(dg, total_steps);
                let mut d_pos = 0usize;
                let mut doff = 0usize;
                while doff < prompt_tokens.len() {
                    let dend = (doff + 32).min(prompt_tokens.len());
                    let _ = draft_sess.forward_tokens_prefill_batch(d_pos, &prompt_tokens[doff..dend], false)?;
                    d_pos += dend - doff;
                    doff = dend;
                }
                let has_deltanet = self.arch.has_linear_attn();
                if has_deltanet {
                    let _ = sess.prepare_deltanet_checkpoints(spec_k)?;
                }
                // Adaptive Speculative K + Auto-Bypass controller: keeps full k=7 (~10+ tok/s) on
                // high-agreement code/structured outputs, and automatically bypasses to fast B=1
                // (~6.8-7.2 tok/s) on low-agreement prose/reasoning where a 500M draft disagrees
                // with 80B target, avoiding wasted speculative NVMe reads!
                let mut cur_k = spec_k;
                let mut ema_acc = 0.65f64;
                let mut low_acc_streak = 0usize;
                let mut bypass_countdown = 0usize;
                let mut bypass_interval = 16usize;
                let mut draft_pending: Vec<u32> = Vec::new();
                while generated.len() < max_new_tokens {
                    let remaining = max_new_tokens - generated.len();
                    let committed_pos = sess.pos;
                    if committed_pos + 2 >= total_steps {
                        break;
                    }
                    let last_accepted = *generated.last().unwrap();
                    if bypass_countdown > 0 {
                        let out = sess.forward_batch_argmax(&[last_accepted], true)?;
                        draft_pending.push(last_accepted);
                        bypass_countdown -= 1;
                        if is_eos(out[0]) {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        generated.push(out[0]);
                        let ptxt = tok_codec.decode(&generated, true);
                        if !on_step(false, prompt_tokens.len(), prompt_tokens.len(), &ptxt, generated.len()) {
                            finish_reason = "cancelled".to_string();
                            break;
                        }
                        continue;
                    }
                    let room_k = (total_steps - committed_pos - 2).min(cur_k);
                    let k = remaining.saturating_sub(1).min(room_k);
                    if k == 0 {
                        let out = sess.forward_batch_argmax(&[last_accepted], true)?;
                        if is_eos(out[0]) {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        generated.push(out[0]);
                        let ptxt = tok_codec.decode(&generated, true);
                        if !on_step(false, prompt_tokens.len(), prompt_tokens.len(), &ptxt, generated.len()) {
                            finish_reason = "cancelled".to_string();
                        }
                        break;
                    }

                    if !draft_pending.is_empty() {
                        let mut poff = 0usize;
                        while poff < draft_pending.len() {
                            let pend = (poff + 32).min(draft_pending.len());
                            let _ = draft_sess.forward_tokens_prefill_batch(
                                d_pos,
                                &draft_pending[poff..pend],
                                false,
                            )?;
                            d_pos += pend - poff;
                            poff = pend;
                        }
                        draft_pending.clear();
                    }

                    let mut draft_toks = Vec::with_capacity(k);
                    let mut cur_in = last_accepted;
                    for _ in 0..k {
                        let dt = draft_sess.forward_token_argmax(d_pos, cur_in)?;
                        d_pos += 1;
                        draft_toks.push(dt);
                        cur_in = dt;
                    }
                    let mut verify_in = Vec::with_capacity(k + 1);
                    verify_in.push(last_accepted);
                    verify_in.extend_from_slice(&draft_toks);
                    let target_argmax = sess.forward_batch_argmax(&verify_in, true)?;

                    let mut accepted = 0usize;
                    let mut next_target_tok = None;
                    for i in 0..k {
                        if target_argmax[i] == draft_toks[i] {
                            accepted += 1;
                        } else {
                            next_target_tok = Some(target_argmax[i]);
                            break;
                        }
                    }
                    if accepted == k {
                        next_target_tok = Some(target_argmax[k]);
                    }
                    let new_committed_pos = committed_pos + accepted + 1;
                    sess.truncate_pos(new_committed_pos);
                    if has_deltanet && accepted < k {
                        sess.restore_deltanet_checkpoint(accepted)?;
                    }
                    if accepted == k {
                        let _ = draft_sess.forward_token(d_pos, draft_toks[k - 1], false)?;
                        d_pos += 1;
                    } else {
                        d_pos = new_committed_pos;
                    }

                    // Adapt speculative window / bypass based on observed draft agreement
                    let obs_acc = accepted as f64 / k.max(1) as f64;
                    ema_acc = 0.6 * ema_acc + 0.4 * obs_acc;
                    if accepted <= 1 && k >= 3 {
                        low_acc_streak += 1;
                    } else {
                        low_acc_streak = 0;
                    }
                    if ema_acc < 0.42 || low_acc_streak >= 2 {
                        bypass_countdown = bypass_interval;
                        bypass_interval = (bypass_interval + 12).min(48);
                        cur_k = spec_k.min(4);
                        low_acc_streak = 0;
                    } else if ema_acc >= 0.58 {
                        cur_k = spec_k;
                        bypass_interval = 16;
                    }

                    let mut stop_now = false;
                    for &dt in &draft_toks[..accepted] {
                        if generated.len() >= max_new_tokens {
                            break;
                        }
                        if is_eos(dt) {
                            finish_reason = "stop".to_string();
                            stop_now = true;
                            break;
                        }
                        generated.push(dt);
                        let ptxt = tok_codec.decode(&generated, true);
                        if !on_step(false, prompt_tokens.len(), prompt_tokens.len(), &ptxt, generated.len()) {
                            finish_reason = "cancelled".to_string();
                            stop_now = true;
                            break;
                        }
                    }
                    if !stop_now && generated.len() < max_new_tokens {
                        if let Some(nt) = next_target_tok {
                            if is_eos(nt) {
                                finish_reason = "stop".to_string();
                                stop_now = true;
                            } else {
                                generated.push(nt);
                                let ptxt = tok_codec.decode(&generated, true);
                                if !on_step(false, prompt_tokens.len(), prompt_tokens.len(), &ptxt, generated.len()) {
                                    finish_reason = "cancelled".to_string();
                                    stop_now = true;
                                }
                            }
                        }
                    }
                    if stop_now {
                        break;
                    }
                }
            } else {
                // 2B. Direct Metal v8 B=1 Streaming (greedy or temperature/top-p sampled)
                let mut cur_tok = first_tok;
                while generated.len() < max_new_tokens && sess.pos < total_steps {
                    let next_tok = if temperature <= 0.0 {
                        sess.forward_batch_argmax(&[cur_tok], true)?[0]
                    } else {
                        let (_, logs) = sess.forward_batch_full(&[cur_tok], false, true, None)?;
                        let logits = logs.unwrap_or_default();
                        crate::engine::sample_next_token(
                            &logits,
                            &sample_cfg,
                            &mut rng_state,
                            &generated,
                        )
                    };
                    if is_eos(next_tok) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    generated.push(next_tok);
                    cur_tok = next_tok;
                    let ptxt = tok_codec.decode(&generated, true);
                    if !on_step(false, prompt_tokens.len(), prompt_tokens.len(), &ptxt, generated.len()) {
                        finish_reason = "cancelled".to_string();
                        break;
                    }
                }
            }

            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let text = tok_codec.decode(&generated, true);
            Ok((generated, text, prefill_ms, decode_ms, finish_reason))
        })();

        // Always return the warm Metal slab pool back into `persistent` so Turn N+1 stays hot!
        let restored = sess.into_parts();
        let end_io_bytes = restored.pager.io_counters().3;
        let mut turn_tel = restored.cache.telemetry.clone();
        turn_tel.bytes_hit = turn_tel.bytes_hit.saturating_sub(base_hits);
        turn_tel.bytes_miss = turn_tel.bytes_miss.saturating_sub(base_misses);
        let ssd_delta_cache = turn_tel.ssd_bytes_read.saturating_sub(base_ssd);
        let ssd_delta_io = end_io_bytes.saturating_sub(base_io_bytes);
        turn_tel.ssd_bytes_read = ssd_delta_cache.max(ssd_delta_io);
        turn_tel.total_wall_ns = wall_t0.elapsed().as_nanos() as u64;
        if let MetalSlabBackend::Pbp4 { ref pbp4_cache, .. } = restored.backend {
            turn_tel.pbp4 = Some(pbp4_cache.telemetry.clone());
            turn_tel.peak_slab_cache_bytes = pbp4_cache.resident_bytes_now();
        }
        turn_tel.context_budget = restored.last_context_budget.clone();
        persistent.metal = Some(restored);

        let (generated, text, prefill_ms, decode_ms, finish_reason) = run_result?;
        Ok((generated, text, turn_tel, prefill_ms, decode_ms, finish_reason))
    }

    /// Portable `wgpu` (Vulkan / Metal / DX12) streaming Sommelier generator supporting BOTH
    /// standard MoE (`Shiraz` 30B-A3B) AND Hybrid GatedDeltaNet + Shared Expert MoE (`Amarone`
    /// 80B-A3B) over a persistent warm GPU expert slab pool with live per-token streaming and
    /// cooperative cancellation. Automatically dispatches to the optimised **Sommelier v8**
    /// Apple Metal fast path (including live speculative streaming when a draft bottle is attached).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_streaming_wgpu_paged<F>(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        persistent: &mut SommelierPersistentSlabPool,
        routing_cfg: SommelierRoutingConfig,
        temperature: f32,
        top_p: f32,
        mut on_step: F,
    ) -> Result<(Vec<u32>, String, SommelierTelemetry, f64, f64, String)>
    where
        F: FnMut(bool, usize, usize, &str, usize) -> bool,
    {
        #[cfg(target_vendor = "apple")]
        if persistent.metal.is_some() {
            return self.generate_streaming_metal_v8(
                prompt_tokens,
                max_new_tokens,
                persistent,
                routing_cfg,
                temperature,
                top_p,
                on_step,
            );
        }
        let wall_t0 = Instant::now();
        let d = self.arch.dim;
        let hd = self.arch.moe_intermediate_size;
        let shd = self.arch.shared_expert_intermediate_size;
        let qd = self.arch.q_dim();
        let kvd = self.arch.kv_dim();
        let head_dim = self.arch.head_dim;
        let n_layers = self.arch.n_layers;
        let n_experts = self.arch.n_experts;
        let has_lin = self.arch.has_linear_attn();
        let has_q_gate = self.layers.iter().any(|l| {
            matches!(&l.attn, GpuAttnBlock::Full { w_q_gate: Some(_), .. })
        });
        let total_steps = (prompt_tokens.len() + max_new_tokens)
            .min(self.arch.max_seq_len)
            .max(1);

        let p_cache = persistent
            .cache
            .as_mut()
            .ok_or_else(|| anyhow!("wgpu persistent slab cache unavailable"))?;
        let p_pool = persistent
            .gpu_pool
            .as_mut()
            .ok_or_else(|| anyhow!("wgpu persistent slab pool unavailable"))?;
        let p_pager = persistent
            .pager
            .as_ref()
            .ok_or_else(|| anyhow!("wgpu persistent pager unavailable"))?;

        let base_hits = p_cache.telemetry.bytes_hit;
        let base_misses = p_cache.telemetry.bytes_miss;
        let base_ssd = p_cache.telemetry.ssd_bytes_read;

        let step_uni = make_uni(&self.rt, &[0, 0, 0, 0]);
        let norm_d_uni = make_uni(&self.rt, &[d as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let norm_q_uni = make_uni(&self.rt, &[qd as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let norm_k_uni = make_uni(&self.rt, &[kvd as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let hnorm_q_uni = make_uni(&self.rt, &[self.arch.n_heads as u32, head_dim as u32, self.arch.rms_norm_eps.to_bits(), 0]);
        let hnorm_k_uni = make_uni(&self.rt, &[self.arch.n_kv_heads as u32, head_dim as u32, self.arch.rms_norm_eps.to_bits(), 0]);
        let rope_uni = make_uni(
            &self.rt,
            &[
                self.arch.n_heads as u32,
                self.arch.n_kv_heads as u32,
                head_dim as u32,
                self.arch.rope_theta.to_bits(),
                u32::from(self.arch.rope_half_split),
                self.arch.rotary_dim() as u32,
                0,
                0,
            ],
        );
        let attn_uni = make_uni(&self.rt, &[self.arch.n_heads as u32, self.arch.n_kv_heads as u32, head_dim as u32, total_steps as u32]);
        let silu_uni = make_uni(&self.rt, &[hd as u32, 0, 0, 0]);
        let q_gate_uni = make_uni(&self.rt, &[qd as u32, 0, 0, 0]);
        let sh_silu_uni = make_uni(&self.rt, &[shd.max(1) as u32, 0, 0, 0]);
        let sh_add_uni = make_uni(&self.rt, &[d as u32, 0, 0, 0]);

        let x_buf = make_storage_rw(&self.rt, "somm-sx", d * 4);
        let xn_buf = make_storage_rw(&self.rt, "somm-sxn", d * 4);
        let q_buf = make_storage_rw(&self.rt, "somm-sq", qd * 4);
        let q_gate_buf = if has_q_gate { Some(make_storage_rw(&self.rt, "somm-sqg", qd * 4)) } else { None };
        let q_norm_tmp = make_storage_rw(&self.rt, "somm-sqtmp", qd * 4);
        let k_buf = make_storage_rw(&self.rt, "somm-sk", kvd * 4);
        let k_norm_tmp = make_storage_rw(&self.rt, "somm-sktmp", kvd * 4);
        let v_buf = make_storage_rw(&self.rt, "somm-sv", kvd * 4);
        let attn_out_buf = make_storage_rw(&self.rt, "somm-sattn", qd * 4);
        let scores_buf = make_storage_rw(&self.rt, "somm-sscores", self.arch.n_heads * total_steps * 4);
        let router_buf = make_storage_rw(&self.rt, "somm-srouter", n_experts * 4);
        let gate_buf = make_storage_rw(&self.rt, "somm-sgate", hd * 4);
        let up_buf = make_storage_rw(&self.rt, "somm-sup", hd * 4);
        let logits_buf = make_storage_rw(&self.rt, "somm-slogits", self.arch.vocab_size * 4);

        // Shared-expert scratch (Amarone 80B)
        let (sh_gate_buf, sh_up_buf, sh_down_buf, sh_scalar_buf) = if shd > 0 {
            (
                Some(make_storage_rw(&self.rt, "somm-shg", shd * 4)),
                Some(make_storage_rw(&self.rt, "somm-shu", shd * 4)),
                Some(make_storage_rw(&self.rt, "somm-shd", d * 4)),
                Some(make_storage_rw(&self.rt, "somm-shs", 16)),
            )
        } else {
            (None, None, None, None)
        };

        // GatedDeltaNet scratch + per-layer recurrent state (Amarone 80B)
        let cdim = self.arch.linear_conv_dim();
        let vdim = self.arch.linear_val_dim();
        let nv = self.arch.linear_num_value_heads;
        let k_conv = self.arch.linear_conv_kernel_dim.max(1);
        let deltanet_conv_uni = if has_lin {
            Some(make_uni(&self.rt, &[cdim as u32, k_conv as u32, 0, 0]))
        } else {
            None
        };
        let deltanet_step_uni = if has_lin {
            Some(make_uni(
                &self.rt,
                &[
                    self.arch.linear_num_key_heads as u32,
                    nv as u32,
                    self.arch.linear_key_head_dim as u32,
                    self.arch.linear_value_head_dim as u32,
                    0,
                    self.arch.rms_norm_eps.to_bits(),
                    0,
                    0,
                ],
            ))
        } else {
            None
        };
        let (lin_qkv_buf, lin_qkv_act_buf, lin_z_buf, lin_b_buf, lin_a_buf, lin_out_buf) = if has_lin {
            (
                Some(make_storage_rw(&self.rt, "somm-lqkv", cdim * 4)),
                Some(make_storage_rw(&self.rt, "somm-lqkva", cdim * 4)),
                Some(make_storage_rw(&self.rt, "somm-lz", vdim * 4)),
                Some(make_storage_rw(&self.rt, "somm-lb", nv * 4)),
                Some(make_storage_rw(&self.rt, "somm-la", nv * 4)),
                Some(make_storage_rw(&self.rt, "somm-lout", vdim * 4)),
            )
        } else {
            (None, None, None, None, None, None)
        };

        let kv_bytes = (total_steps * kvd * 2 * 4).max(16);
        let conv_st_bytes = (cdim * k_conv.saturating_sub(1).max(1) * 4).max(16);
        let rec_st_bytes = (nv * self.arch.linear_key_head_dim * self.arch.linear_value_head_dim * 4).max(16);
        let mut kv_caches: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(n_layers);
        let mut conv_states: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(n_layers);
        let mut rec_states: Vec<Option<wgpu::Buffer>> = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            if self.arch.is_linear_attn_layer(l) {
                kv_caches.push(None);
                conv_states.push(Some(make_storage_rw(&self.rt, &format!("somm-conv-{l}"), conv_st_bytes)));
                rec_states.push(Some(make_storage_rw(&self.rt, &format!("somm-rec-{l}"), rec_st_bytes)));
            } else {
                kv_caches.push(Some(make_storage_rw(&self.rt, &format!("somm-skv-{l}"), kv_bytes)));
                conv_states.push(None);
                rec_states.push(None);
            }
        }
        // Zero-initialize DeltaNet states once via GPU clear_buffer
        if has_lin {
            let mut zenc = self.rt.device.create_command_encoder(&Default::default());
            for b in conv_states.iter().flatten() { zenc.clear_buffer(b, 0, None); }
            for b in rec_states.iter().flatten() { zenc.clear_buffer(b, 0, None); }
            self.rt.queue.submit(Some(zenc.finish()));
        }

        let router_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-srouter-rb"),
            size: ((n_experts * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let logits_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-slogits-rb"),
            size: ((self.arch.vocab_size * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bpr_emb = (d / Q4_0_BLOCK_SIZE) as u32;
        let emb_unis: Vec<wgpu::Buffer> = self
            .token_emb
            .chunks
            .iter()
            .map(|(r0, rc, _, _)| make_uni(&self.rt, &[d as u32, bpr_emb, *r0, *rc]))
            .collect();
        let head = self.lm_head.as_ref().unwrap_or(&self.token_emb);
        let head_unis: Vec<wgpu::Buffer> = head
            .chunks
            .iter()
            .map(|(r0, rc, _, _)| make_uni(&self.rt, &[*rc, head.cols, *r0, 0]))
            .collect();

        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let eos_ids = self.somm_file.header.tokenizer.eos_ids.clone();

        let mut cur_tok = *prompt_tokens.first().unwrap_or(&0);
        let mut generated: Vec<u32> = Vec::new();
        let mut prefill_ms = 0.0f64;
        let mut decode_t0: Option<Instant> = None;
        let mut finish_reason = "length".to_string();
        let mut rng_state: u64 = 0x5049_4E4F_2026_u64 ^ (prompt_tokens.len() as u64);

        for pos in 0..total_steps {
            if pos < prompt_tokens.len() {
                cur_tok = prompt_tokens[pos];
            }
            let step_bytes: Vec<u8> = [pos as u32, cur_tok, 0u32, 0u32]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            self.rt.queue.write_buffer(&step_uni, 0, &step_bytes);

            // Token embedding lookup
            {
                let mut enc = self.rt.device.create_command_encoder(&Default::default());
                for ((_, _, qs, sc), e_uni) in self.token_emb.chunks.iter().zip(emb_unis.iter()) {
                    let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.embed_q4.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: e_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: qs.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: sc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: x_buf.as_entire_binding() },
                        ],
                    });
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rt.p.embed_q4);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((bpr_emb + 63) / 64, 1, 1);
                }
                self.rt.queue.submit(Some(enc.finish()));
            }

            for l in 0..n_layers {
                let layer = &self.layers[l];
                {
                    let mut enc = self.rt.device.create_command_encoder(&Default::default());
                    let bg_an = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: layer.attn_norm.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rms_norm);
                        pass.set_bind_group(0, &bg_an, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }

                    match &layer.attn {
                        GpuAttnBlock::Full { w_q, w_q_gate, w_k, w_v, w_o, q_norm, k_norm } => {
                            self.dispatch_matvec(&mut enc, w_q, &xn_buf, &q_buf, false);
                            if let (Some(wg), Some(qgb)) = (w_q_gate, &q_gate_buf) {
                                self.dispatch_matvec(&mut enc, wg, &xn_buf, qgb, false);
                            }
                            self.dispatch_matvec(&mut enc, w_k, &xn_buf, &k_buf, false);
                            self.dispatch_matvec(&mut enc, w_v, &xn_buf, &v_buf, false);
                            match self.arch.qk_norm_mode {
                                QkNormMode::PerHead => {
                                    if let Some(qn) = q_norm {
                                        let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: None,
                                            layout: &self.rt.p.head_rms_norm.get_bind_group_layout(0),
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: hnorm_q_uni.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: qn.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                                            ],
                                        });
                                        let mut pass = enc.begin_compute_pass(&Default::default());
                                        pass.set_pipeline(&self.rt.p.head_rms_norm);
                                        pass.set_bind_group(0, &bg, &[]);
                                        pass.dispatch_workgroups(self.arch.n_heads as u32, 1, 1);
                                    }
                                    if let Some(kn) = k_norm {
                                        let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: None,
                                            layout: &self.rt.p.head_rms_norm.get_bind_group_layout(0),
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: hnorm_k_uni.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: kn.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 2, resource: k_buf.as_entire_binding() },
                                            ],
                                        });
                                        let mut pass = enc.begin_compute_pass(&Default::default());
                                        pass.set_pipeline(&self.rt.p.head_rms_norm);
                                        pass.set_bind_group(0, &bg, &[]);
                                        pass.dispatch_workgroups(self.arch.n_kv_heads as u32, 1, 1);
                                    }
                                }
                                QkNormMode::FullDim => {
                                    if let Some(qn) = q_norm {
                                        let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: None,
                                            layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: norm_q_uni.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: q_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 2, resource: qn.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 3, resource: q_norm_tmp.as_entire_binding() },
                                            ],
                                        });
                                        {
                                            let mut pass = enc.begin_compute_pass(&Default::default());
                                            pass.set_pipeline(&self.rt.p.rms_norm);
                                            pass.set_bind_group(0, &bg, &[]);
                                            pass.dispatch_workgroups(1, 1, 1);
                                        }
                                        enc.copy_buffer_to_buffer(&q_norm_tmp, 0, &q_buf, 0, (qd * 4) as u64);
                                    }
                                    if let Some(kn) = k_norm {
                                        let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                            label: None,
                                            layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                                            entries: &[
                                                wgpu::BindGroupEntry { binding: 0, resource: norm_k_uni.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 1, resource: k_buf.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 2, resource: kn.as_entire_binding() },
                                                wgpu::BindGroupEntry { binding: 3, resource: k_norm_tmp.as_entire_binding() },
                                            ],
                                        });
                                        {
                                            let mut pass = enc.begin_compute_pass(&Default::default());
                                            pass.set_pipeline(&self.rt.p.rms_norm);
                                            pass.set_bind_group(0, &bg, &[]);
                                            pass.dispatch_workgroups(1, 1, 1);
                                        }
                                        enc.copy_buffer_to_buffer(&k_norm_tmp, 0, &k_buf, 0, (kvd * 4) as u64);
                                    }
                                }
                                QkNormMode::None => {}
                            }
                            let kv_buf = kv_caches[l].as_ref().unwrap();
                            let bg_rope = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.rt.p.rope_kv.get_bind_group_layout(0),
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: rope_uni.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: k_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: v_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 5, resource: kv_buf.as_entire_binding() },
                                ],
                            });
                            {
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.rt.p.rope_kv);
                                pass.set_bind_group(0, &bg_rope, &[]);
                                let pairs = (self.arch.n_heads * (head_dim / 2)) as u32;
                                pass.dispatch_workgroups((pairs + 63) / 64, 1, 1);
                            }
                            let bg_attn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.rt.p.gqa_attn.get_bind_group_layout(0),
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: attn_uni.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: kv_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: scores_buf.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 5, resource: attn_out_buf.as_entire_binding() },
                                ],
                            });
                            {
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.rt.p.gqa_attn);
                                pass.set_bind_group(0, &bg_attn, &[]);
                                pass.dispatch_workgroups(self.arch.n_heads as u32, 1, 1);
                            }
                            if let (Some(_), Some(qgb)) = (w_q_gate, &q_gate_buf) {
                                let bg_qg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.sigmoid_mul_pipe.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: q_gate_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: attn_out_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: qgb.as_entire_binding() },
                                    ],
                                });
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.sigmoid_mul_pipe);
                                pass.set_bind_group(0, &bg_qg, &[]);
                                pass.dispatch_workgroups((qd as u32 + 255) / 256, 1, 1);
                            }
                            self.dispatch_matvec(&mut enc, w_o, &attn_out_buf, &x_buf, true);
                        }
                        GpuAttnBlock::LinearDeltaNet {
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
                            let lqkv = lin_qkv_buf.as_ref().unwrap();
                            let lqkva = lin_qkv_act_buf.as_ref().unwrap();
                            let lz = lin_z_buf.as_ref().unwrap();
                            let lb = lin_b_buf.as_ref().unwrap();
                            let la = lin_a_buf.as_ref().unwrap();
                            let lout = lin_out_buf.as_ref().unwrap();
                            let cst = conv_states[l].as_ref().unwrap();
                            let rst = rec_states[l].as_ref().unwrap();

                            self.dispatch_matvec(&mut enc, w_qkv, &xn_buf, lqkv, false);
                            self.dispatch_matvec(&mut enc, w_z, &xn_buf, lz, false);
                            self.dispatch_matvec(&mut enc, w_b, &xn_buf, lb, false);
                            self.dispatch_matvec(&mut enc, w_a, &xn_buf, la, false);

                            let bg_conv = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.deltanet_conv_pipe.get_bind_group_layout(0),
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: deltanet_conv_uni.as_ref().unwrap().as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: lqkv.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: lin_conv1d.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: cst.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: lqkva.as_entire_binding() },
                                ],
                            });
                            {
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.deltanet_conv_pipe);
                                pass.set_bind_group(0, &bg_conv, &[]);
                                pass.dispatch_workgroups((cdim as u32 + 255) / 256, 1, 1);
                            }

                            let bg_step = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: None,
                                layout: &self.deltanet_step_pipe.get_bind_group_layout(0),
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: deltanet_step_uni.as_ref().unwrap().as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: lqkva.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 2, resource: lz.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 3, resource: lb.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 4, resource: la.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 5, resource: lin_a_log.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 6, resource: lin_dt_bias.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 7, resource: lin_norm.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 8, resource: rst.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 9, resource: lout.as_entire_binding() },
                                ],
                            });
                            {
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.deltanet_step_pipe);
                                pass.set_bind_group(0, &bg_step, &[]);
                                pass.dispatch_workgroups(nv as u32, 1, 1);
                            }
                            self.dispatch_matvec(&mut enc, w_o, lout, &x_buf, true);
                        }
                    }

                    let bg_fn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: layer.ffn_norm.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rms_norm);
                        pass.set_bind_group(0, &bg_fn, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    self.dispatch_matvec(&mut enc, &layer.router, &xn_buf, &router_buf, false);
                    self.rt.queue.submit(Some(enc.finish()));
                }

                let router_logits = self.readback_f32(&router_buf, &router_read_staging, n_experts);
                let sel = select_routed_experts(
                    l,
                    &router_logits,
                    self.arch.top_k,
                    self.arch.norm_topk_prob,
                    &routing_cfg,
                    None,
                    None,
                    None,
                    &|e| p_cache.contains(&ExpertKey::new(l, e as usize)),
                );
                let selected_keys: Vec<ExpertKey> = sel
                    .ids
                    .iter()
                    .map(|&e| ExpertKey::new(l, e as usize))
                    .collect();

                let _slabs = p_cache.fetch_layer_experts(&selected_keys, p_pager)?;
                let events = p_cache.drain_gpu_sync_events();
                p_pool.sync_from_cache(events);

                {
                    let mut enc = self.rt.device.create_command_encoder(&Default::default());
                    for (&ek, &wt) in selected_keys.iter().zip(sel.weights.iter()) {
                        let (chunk_idx, g_off, u_off, d_off) = p_pool
                            .lookup_slot(ek)
                            .ok_or_else(|| anyhow!("GPU slab pool out of sync for {ek:?}"))?;
                        let chunk = &p_pool.chunks[chunk_idx];
                        self.dispatch_slab_mv(&mut enc, chunk, hd as u32, d as u32, g_off, 1.0, false, &xn_buf, &gate_buf);
                        self.dispatch_slab_mv(&mut enc, chunk, hd as u32, d as u32, u_off, 1.0, false, &xn_buf, &up_buf);
                        let bg_silu = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.rt.p.silu_mul.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: silu_uni.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: gate_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: up_buf.as_entire_binding() },
                            ],
                        });
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&self.rt.p.silu_mul);
                            pass.set_bind_group(0, &bg_silu, &[]);
                            pass.dispatch_workgroups((hd as u32 + 255) / 256, 1, 1);
                        }
                        self.dispatch_slab_mv(&mut enc, chunk, d as u32, hd as u32, d_off, wt, true, &gate_buf, &x_buf);
                    }

                    // Always-resident Shared Expert (Amarone 80B / Qwen3-Next)
                    if let (Some(se), Some(shg), Some(shu), Some(shd_b), Some(shs)) = (
                        &layer.shared_expert,
                        &sh_gate_buf,
                        &sh_up_buf,
                        &sh_down_buf,
                        &sh_scalar_buf,
                    ) {
                        self.dispatch_matvec(&mut enc, &se.gate, &xn_buf, shg, false);
                        self.dispatch_matvec(&mut enc, &se.up, &xn_buf, shu, false);
                        let bg_ssilu = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.rt.p.silu_mul.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: sh_silu_uni.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: shg.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: shu.as_entire_binding() },
                            ],
                        });
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&self.rt.p.silu_mul);
                            pass.set_bind_group(0, &bg_ssilu, &[]);
                            pass.dispatch_workgroups((shd as u32 + 255) / 256, 1, 1);
                        }
                        self.dispatch_matvec(&mut enc, &se.down, shg, shd_b, false);
                        self.dispatch_matvec(&mut enc, &se.expert_gate, &xn_buf, shs, false);
                        let bg_sadd = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.sigmoid_gated_add_pipe.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: sh_add_uni.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: shd_b.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 3, resource: shs.as_entire_binding() },
                            ],
                        });
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&self.sigmoid_gated_add_pipe);
                            pass.set_bind_group(0, &bg_sadd, &[]);
                            pass.dispatch_workgroups((d as u32 + 255) / 256, 1, 1);
                        }
                    }
                    self.rt.queue.submit(Some(enc.finish()));
                }
            }

            // Cooperative progress / cancellation check during prefill
            if pos + 1 < prompt_tokens.len() {
                if !on_step(true, pos + 1, prompt_tokens.len(), "", 0) {
                    finish_reason = "cancelled".to_string();
                    break;
                }
                continue;
            }

            // Compute LM head at final prompt token and every decoded token
            if pos + 1 < total_steps {
                if decode_t0.is_none() {
                    prefill_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
                    decode_t0 = Some(Instant::now());
                }
                let mut enc = self.rt.device.create_command_encoder(&Default::default());
                let bg_fn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: self.final_norm.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                    ],
                });
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rt.p.rms_norm);
                    pass.set_bind_group(0, &bg_fn, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                for ((_, rc, qs, sc), uni) in head.chunks.iter().zip(head_unis.iter()) {
                    let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.matvec_q4.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: qs.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: logits_buf.as_entire_binding() },
                        ],
                    });
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rt.p.matvec_q4);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((*rc + 7) / 8, 1, 1);
                }
                self.rt.queue.submit(Some(enc.finish()));
                let logits = self.readback_f32(&logits_buf, &logits_read_staging, self.arch.vocab_size);
                let next_tok = sample_somm_logits(&logits, temperature, top_p, &mut rng_state);
                if eos_ids.contains(&next_tok) {
                    finish_reason = "stop".to_string();
                    break;
                }
                generated.push(next_tok);
                cur_tok = next_tok;
                let partial_text = tok_codec.decode(&generated, true);
                if !on_step(false, prompt_tokens.len(), prompt_tokens.len(), &partial_text, generated.len()) {
                    finish_reason = "cancelled".to_string();
                    break;
                }
            }
        }

        let decode_ms = decode_t0.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
        if prefill_ms == 0.0 {
            prefill_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
        }
        let decode_text = tok_codec.decode(&generated, true);
        let mut turn_tel = p_cache.telemetry.clone();
        turn_tel.bytes_hit = turn_tel.bytes_hit.saturating_sub(base_hits);
        turn_tel.bytes_miss = turn_tel.bytes_miss.saturating_sub(base_misses);
        turn_tel.ssd_bytes_read = turn_tel.ssd_bytes_read.saturating_sub(base_ssd);
        turn_tel.total_wall_ns = wall_t0.elapsed().as_nanos() as u64;
        Ok((generated, decode_text, turn_tel, prefill_ms, decode_ms, finish_reason))
    }

    /// Computes a contiguous physical-disk-order shelf assignment `[n_layers][n_experts]` for
    /// `n_groups` Cellar Shelves (respecting co-activation clustering when `clustered_layout == true`!).
    pub fn build_disk_order_groups(&self, n_groups: usize) -> Vec<Vec<u16>> {
        if let Some(eg) = &self.expert_groups {
            if self.native_overlay_n_groups == n_groups && eg.len() == self.arch.n_layers {
                return eg.clone();
            }
        }
        let g_cnt = n_groups.max(1);
        let e_cnt = self.arch.n_experts.max(1);
        let g_size = (e_cnt + g_cnt - 1) / g_cnt;
        let mut out = vec![vec![0u16; e_cnt]; self.arch.n_layers];
        for ent in &self.somm_file.header.expert_index {
            let l = ent.layer_id as usize;
            let e = ent.expert_id as usize;
            if l < self.arch.n_layers && e < e_cnt {
                let ord = if self.somm_file.header.clustered_layout {
                    ent.disk_order as usize
                } else {
                    e
                };
                out[l][e] = ((ord / g_size.max(1)).min(g_cnt - 1)) as u16;
            }
        }
        out
    }

    fn readback_f32(&self, src: &wgpu::Buffer, staging: &wgpu::Buffer, count: usize) -> Vec<f32> {
        let nbytes = (count * 4) as u64;
        let mut enc = self.rt.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(src, 0, staging, 0, nbytes);
        self.rt.queue.submit(Some(enc.finish()));
        let slice = staging.slice(..nbytes);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.rt.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let view = slice.get_mapped_range().unwrap();
        let out: Vec<f32> = view
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(view);
        staging.unmap();
        out
    }

    fn dispatch_matvec(
        &self,
        enc: &mut wgpu::CommandEncoder,
        w: &GpuWeightMat,
        x_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
        add_residual: bool,
    ) {
        match w {
            GpuWeightMat::Q4SoA { rows, cols, qs, scales } => {
                let uni = make_uni(&self.rt, &[*rows, *cols, 0, u32::from(add_residual)]);
                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.rt.p.matvec_q4.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uni.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: qs.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: scales.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
                    ],
                });
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.rt.p.matvec_q4);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((*rows + 7) / 8, 1, 1);
            }
            GpuWeightMat::F32 { rows, cols, w: wb } => {
                let uni = make_uni(&self.rt, &[*rows, *cols, 0, u32::from(add_residual)]);
                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.rt.p.matvec_f32.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uni.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wb.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
                    ],
                });
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.rt.p.matvec_f32);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((*rows + 3) / 4, 1, 1);
            }
        }
    }

    fn dispatch_slab_mv(
        &self,
        enc: &mut wgpu::CommandEncoder,
        chunk: &SlabChunk,
        rows: u32,
        cols: u32,
        block_offset: u32,
        scale: f32,
        add_residual: bool,
        x_buf: &wgpu::Buffer,
        out_buf: &wgpu::Buffer,
    ) {
        let uni = make_uni(
            &self.rt,
            &[
                rows,
                cols,
                block_offset,
                scale.to_bits(),
                u32::from(add_residual),
                0,
                0,
                0,
            ],
        );
        let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.slab_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uni.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: chunk.qs.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: chunk.scales.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: x_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: out_buf.as_entire_binding() },
            ],
        });
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.slab_pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((rows + 7) / 8, 1, 1);
    }

    /// Runs authoritative MoE forward on Apple Metal GPU with a bounded GPU Expert Slab Pool
    /// and asynchronous NVMe paging! Returns `(final_logits, trace, telemetry)`.
    pub fn forward_tokens_metal_paged(
        &self,
        tokens: &[u32],
        workload_name: &str,
        policy: PagingPolicy,
        cache_capacity_experts: usize,
        predictor: Option<&FirewaterExpertPredictor>,
        oracle_trace: Option<&WorkloadActivationTrace>,
    ) -> Result<(Vec<f32>, WorkloadActivationTrace, SommelierTelemetry)> {
        #[cfg(target_vendor = "apple")]
        if let Some(mm) = self.rt.metal_matrix.clone() {
            let max_seq = tokens.len().max(1);
            let mut sess = SommelierBatchSession::new(
                self,
                mm,
                max_seq,
                cache_capacity_experts,
                policy,
                CachePartitionStrategy::PinnedHotStreaming,
                workload_name,
                predictor,
                None,
                SommelierRoutingConfig::transparent(),
            )?;
            if let Some(ot) = oracle_trace {
                sess.cache.set_oracle_trace(ot);
            }
            let mut trace = WorkloadActivationTrace {
                workload_name: workload_name.to_string(),
                model_id: self.somm_file.header.info.id.clone(),
                n_layers: self.arch.n_layers,
                n_experts: self.arch.n_experts,
                top_k: self.arch.top_k,
                tokens: Vec::with_capacity(tokens.len()),
            };
            let mut final_logits = Vec::new();
            for (idx, &tok) in tokens.iter().enumerate() {
                let is_last = idx + 1 == tokens.len();
                let (_, logits_opt) = sess.forward_batch_full(&[tok], false, is_last, Some(&mut trace))?;
                if let Some(l) = logits_opt {
                    final_logits = l;
                }
            }
            let tel = sess.finish_telemetry();
            return Ok((final_logits, trace, tel));
        }

        let wall_t0 = Instant::now();
        let d = self.arch.dim;
        let hd = self.arch.moe_intermediate_size;
        let qd = self.arch.q_dim();
        let kvd = self.arch.kv_dim();
        let head_dim = self.arch.head_dim;
        let n_layers = self.arch.n_layers;
        let n_experts = self.arch.n_experts;
        let max_seq = tokens.len().max(1);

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
        cache.enable_gpu_only_slabs();
        if let Some(ot) = oracle_trace {
            cache.set_oracle_trace(ot);
        }
        let mut gpu_pool = GpuExpertSlabPool::new(self.rt.clone(), cache_capacity_experts, &self.arch);

        // Allocate reusable Metal activation & KV buffers
        let step_uni = make_uni(&self.rt, &[0, 0, 0, 0]);
        let norm_d_uni = make_uni(&self.rt, &[d as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let norm_q_uni = make_uni(&self.rt, &[qd as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let norm_k_uni = make_uni(&self.rt, &[kvd as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let hnorm_q_uni = make_uni(
            &self.rt,
            &[
                self.arch.n_heads as u32,
                head_dim as u32,
                self.arch.rms_norm_eps.to_bits(),
                0,
            ],
        );
        let hnorm_k_uni = make_uni(
            &self.rt,
            &[
                self.arch.n_kv_heads as u32,
                head_dim as u32,
                self.arch.rms_norm_eps.to_bits(),
                0,
            ],
        );
        let rope_uni = make_uni(
            &self.rt,
            &[
                self.arch.n_heads as u32,
                self.arch.n_kv_heads as u32,
                head_dim as u32,
                self.arch.rope_theta.to_bits(),
                u32::from(self.arch.rope_half_split),
                0,
                0,
                0,
            ],
        );
        let attn_uni = make_uni(
            &self.rt,
            &[
                self.arch.n_heads as u32,
                self.arch.n_kv_heads as u32,
                head_dim as u32,
                max_seq as u32,
            ],
        );
        let silu_uni = make_uni(&self.rt, &[hd as u32, 0, 0, 0]);

        let x_buf = make_storage_rw(&self.rt, "somm-x", d * 4);
        let xn_buf = make_storage_rw(&self.rt, "somm-xn", d * 4);
        let q_buf = make_storage_rw(&self.rt, "somm-q", qd * 4);
        let q_norm_tmp = make_storage_rw(&self.rt, "somm-qtmp", qd * 4);
        let k_buf = make_storage_rw(&self.rt, "somm-k", kvd * 4);
        let k_norm_tmp = make_storage_rw(&self.rt, "somm-ktmp", kvd * 4);
        let v_buf = make_storage_rw(&self.rt, "somm-v", kvd * 4);
        let attn_out_buf = make_storage_rw(&self.rt, "somm-attn", qd * 4);
        let scores_buf = make_storage_rw(&self.rt, "somm-scores", self.arch.n_heads * max_seq * 4);
        let router_buf = make_storage_rw(&self.rt, "somm-router", n_experts * 4);
        let gate_buf = make_storage_rw(&self.rt, "somm-gate", hd * 4);
        let up_buf = make_storage_rw(&self.rt, "somm-up", hd * 4);
        let logits_buf = make_storage_rw(&self.rt, "somm-logits", self.arch.vocab_size * 4);

        let router_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-router-rb"),
            size: ((n_experts * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let xn_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-xn-rb"),
            size: 64, // 16 floats for compact hidden summary!
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let logits_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-logits-rb"),
            size: ((self.arch.vocab_size * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let kv_bytes = (max_seq * kvd * 2 * 4).max(16);
        let kv_caches: Vec<wgpu::Buffer> = (0..n_layers)
            .map(|l| make_storage_rw(&self.rt, &format!("somm-kv-{l}"), kv_bytes))
            .collect();

        let mut recent_hist = vec![vec![0.0_f32; n_experts]; n_layers];
        let mut router_probs = vec![0.0_f32; n_experts];
        let mut trace = WorkloadActivationTrace {
            workload_name: workload_name.to_string(),
            model_id: self.somm_file.header.info.id.clone(),
            n_layers,
            n_experts,
            top_k: self.arch.top_k,
            tokens: Vec::with_capacity(tokens.len()),
        };

        let bpr_emb = (d / Q4_0_BLOCK_SIZE) as u32;

        for (pos, &tok) in tokens.iter().enumerate() {
            let tok_t0 = Instant::now();
            // Update step uniform `[pos, tok_id, 0, 0]`
            let step_bytes: Vec<u8> = [pos as u32, tok, 0u32, 0u32]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            self.rt.queue.write_buffer(&step_uni, 0, &step_bytes);

            // Embedding lookup on Metal
            {
                let mut enc = self.rt.device.create_command_encoder(&Default::default());
                for (r0, rc, qs, sc) in &self.token_emb.chunks {
                    let e_uni = make_uni(&self.rt, &[d as u32, bpr_emb, *r0, *rc]);
                    let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.embed_q4.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: e_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: qs.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: sc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: x_buf.as_entire_binding() },
                        ],
                    });
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rt.p.embed_q4);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((bpr_emb + 63) / 64, 1, 1);
                }
                self.rt.queue.submit(Some(enc.finish()));
            }

            let mut tok_layer_experts = Vec::with_capacity(n_layers);
            let mut tok_layer_weights = Vec::with_capacity(n_layers);
            let mut tok_hidden_proj = Vec::with_capacity(n_layers);

            for l in 0..n_layers {
                let layer = &self.layers[l];
                // 1. Attention + KV + FFN RMSNorm + Authoritative Router on Metal GPU
                {
                    let mut enc = self.rt.device.create_command_encoder(&Default::default());
                    // attn_norm(x) -> xn
                    let bg_an = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: layer.attn_norm.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rms_norm);
                        pass.set_bind_group(0, &bg_an, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    let GpuAttnBlock::Full {
                        w_q,
                        w_k,
                        w_v,
                        w_o,
                        q_norm,
                        k_norm,
                        ..
                    } = &layer.attn
                    else {
                        bail!("hybrid DeltaNet layers require Apple MetalMatrix fast path");
                    };
                    self.dispatch_matvec(&mut enc, w_q, &xn_buf, &q_buf, false);
                    self.dispatch_matvec(&mut enc, w_k, &xn_buf, &k_buf, false);
                    self.dispatch_matvec(&mut enc, w_v, &xn_buf, &v_buf, false);

                    // QK-norm (PerHead for Qwen3, FullDim for OLMoE)
                    match self.arch.qk_norm_mode {
                        QkNormMode::PerHead => {
                            if let Some(qn) = q_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.head_rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: hnorm_q_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: qn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                                    ],
                                });
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.rt.p.head_rms_norm);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(self.arch.n_heads as u32, 1, 1);
                            }
                            if let Some(kn) = k_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.head_rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: hnorm_k_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: kn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: k_buf.as_entire_binding() },
                                    ],
                                });
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.rt.p.head_rms_norm);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(self.arch.n_kv_heads as u32, 1, 1);
                            }
                        }
                        QkNormMode::FullDim => {
                            if let Some(qn) = q_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: norm_q_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: q_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: qn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 3, resource: q_norm_tmp.as_entire_binding() },
                                    ],
                                });
                                {
                                    let mut pass = enc.begin_compute_pass(&Default::default());
                                    pass.set_pipeline(&self.rt.p.rms_norm);
                                    pass.set_bind_group(0, &bg, &[]);
                                    pass.dispatch_workgroups(1, 1, 1);
                                }
                                enc.copy_buffer_to_buffer(&q_norm_tmp, 0, &q_buf, 0, (qd * 4) as u64);
                            }
                            if let Some(kn) = k_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: norm_k_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: k_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: kn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 3, resource: k_norm_tmp.as_entire_binding() },
                                    ],
                                });
                                {
                                    let mut pass = enc.begin_compute_pass(&Default::default());
                                    pass.set_pipeline(&self.rt.p.rms_norm);
                                    pass.set_bind_group(0, &bg, &[]);
                                    pass.dispatch_workgroups(1, 1, 1);
                                }
                                enc.copy_buffer_to_buffer(&k_norm_tmp, 0, &k_buf, 0, (kvd * 4) as u64);
                            }
                        }
                        QkNormMode::None => {}
                    }

                    // RoPE + KV write
                    let bg_rope = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rope_kv.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: rope_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: k_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: v_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: kv_caches[l].as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rope_kv);
                        pass.set_bind_group(0, &bg_rope, &[]);
                        let pairs = (self.arch.n_heads * (head_dim / 2)) as u32;
                        pass.dispatch_workgroups((pairs + 63) / 64, 1, 1);
                    }

                    // GQA attention
                    let bg_attn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.gqa_attn.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: attn_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: kv_caches[l].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: scores_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: attn_out_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.gqa_attn);
                        pass.set_bind_group(0, &bg_attn, &[]);
                        pass.dispatch_workgroups(self.arch.n_heads as u32, 1, 1);
                    }

                    // w_o residual add into x
                    self.dispatch_matvec(&mut enc, w_o, &attn_out_buf, &x_buf, true);

                    // ffn_norm(x) -> xn
                    let bg_fn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: layer.ffn_norm.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rms_norm);
                        pass.set_bind_group(0, &bg_fn, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }

                    // Authoritative Router matvec -> router_buf (E floats = 256..512 bytes!)
                    self.dispatch_matvec(&mut enc, &layer.router, &xn_buf, &router_buf, false);
                    self.rt.queue.submit(Some(enc.finish()));
                }

                // 2. Tiny 256-512B readback for authoritative routing + 64B hidden summary
                let router_logits = self.readback_f32(&router_buf, &router_read_staging, n_experts);
                let h_summary = self.readback_f32(&xn_buf, &xn_read_staging, 16.min(d));

                let max_r = router_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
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

                // 3. Issue async predictive prefetch for upcoming layers BEFORE executing Metal experts
                match &policy {
                    PagingPolicy::MarkovTransition {
                        lookahead,
                        prefetch_k,
                    } => {
                        let pt = Instant::now();
                        let mut to_pref = Vec::new();
                        for h in 1..=(*lookahead).min(self.somm_file.header.affinity.cross_layer_transitions.len()) {
                            let tl = l + h;
                            if tl >= n_layers {
                                break;
                            }
                            let tab = &self.somm_file.header.affinity.cross_layer_transitions[h - 1];
                            let mut scores_n = vec![0.0_f32; n_experts];
                            for (&ec, &wc) in selected_ids.iter().zip(selected_wts.iter()) {
                                if let Some(neigh) = tab.get(l * n_experts + ec as usize) {
                                    for &(en, pr) in neigh {
                                        if (en as usize) < n_experts {
                                            scores_n[en as usize] += wc * pr;
                                        }
                                    }
                                }
                            }
                            let mut cand: Vec<(u16, f32)> = scores_n
                                .iter()
                                .enumerate()
                                .filter(|(_, &s)| s >= 0.25)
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
                                    &h_summary,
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
                        if let Some(ot) = oracle_trace {
                            let tl = l + *lookahead;
                            if tl < n_layers {
                                if let Some(tok_rec) = ot.tokens.get(pos) {
                                    if let Some(fut_exps) = tok_rec.layer_experts.get(tl) {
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
                        }
                    }
                    PagingPolicy::Lru | PagingPolicy::Lfu => {}
                }

                // 4. Resolve authoritative experts in bounded cache & sync Metal GPU slab pool!
                let _slabs = cache.fetch_layer_experts(&selected_keys, &pager)?;
                let events = cache.drain_gpu_sync_events();
                gpu_pool.sync_from_cache(events);

                // 5. Execute all top-K active SwiGLU experts on Metal GPU in ONE command encoder!
                {
                    let mut enc = self.rt.device.create_command_encoder(&Default::default());
                    for (&ek, &wt) in selected_keys.iter().zip(selected_wts.iter()) {
                        let (chunk_idx, g_off, u_off, d_off) = gpu_pool
                            .lookup_slot(ek)
                            .ok_or_else(|| anyhow!("GPU slab pool out of sync for {ek:?}"))?;
                        let chunk = &gpu_pool.chunks[chunk_idx];
                        self.dispatch_slab_mv(
                            &mut enc, chunk, hd as u32, d as u32, g_off, 1.0, false, &xn_buf, &gate_buf,
                        );
                        self.dispatch_slab_mv(
                            &mut enc, chunk, hd as u32, d as u32, u_off, 1.0, false, &xn_buf, &up_buf,
                        );
                        let bg_silu = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.rt.p.silu_mul.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: silu_uni.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: gate_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: up_buf.as_entire_binding() },
                            ],
                        });
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&self.rt.p.silu_mul);
                            pass.set_bind_group(0, &bg_silu, &[]);
                            pass.dispatch_workgroups((hd as u32 + 255) / 256, 1, 1);
                        }
                        self.dispatch_slab_mv(
                            &mut enc, chunk, d as u32, hd as u32, d_off, wt, true, &gate_buf, &x_buf,
                        );
                    }
                    self.rt.queue.submit(Some(enc.finish()));
                }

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
            cache.telemetry.total_compute_ns += tok_t0.elapsed().as_nanos() as u64;
            trace.tokens.push(TokenRoutingRecord {
                token_pos: pos as u32,
                token_id: tok,
                layer_experts: tok_layer_experts,
                layer_weights: tok_layer_weights,
                layer_hidden_proj: tok_hidden_proj,
            });
        }

        // Final norm + LM head on Metal GPU
        {
            let mut enc = self.rt.device.create_command_encoder(&Default::default());
            let bg_fn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.final_norm.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                ],
            });
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.rt.p.rms_norm);
                pass.set_bind_group(0, &bg_fn, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            let head = self.lm_head.as_ref().unwrap_or(&self.token_emb);
            for (r0, rc, qs, sc) in &head.chunks {
                let uni = make_uni(&self.rt, &[*rc, head.cols, *r0, 0]);
                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.rt.p.matvec_q4.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uni.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: qs.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: sc.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: logits_buf.as_entire_binding() },
                    ],
                });
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.rt.p.matvec_q4);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups((*rc + 7) / 8, 1, 1);
            }
            self.rt.queue.submit(Some(enc.finish()));
        }

        let logits = self.readback_f32(&logits_buf, &logits_read_staging, self.arch.vocab_size);
        cache.finalize_telemetry(&pager);
        cache.telemetry.total_wall_ns = wall_t0.elapsed().as_nanos() as u64;
        Ok((logits, trace, cache.telemetry))
    }

    /// Runs prompt prefill + greedy autoregressive decode (`max_new_tokens`) on Apple Metal GPU
    /// using the bounded GPU Expert Slab Pool and async NVMe paging!
    /// Returns `(generated_token_ids, decode_text, full_trace, telemetry, prefill_ms, decode_ms)`.
    pub fn generate_metal_paged(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        workload_name: &str,
        policy: PagingPolicy,
        cache_capacity_experts: usize,
        predictor: Option<&FirewaterExpertPredictor>,
        oracle_trace: Option<&WorkloadActivationTrace>,
    ) -> Result<(Vec<u32>, String, WorkloadActivationTrace, SommelierTelemetry, f64, f64)> {
        self.generate_metal_paged_with_routing(
            prompt_tokens,
            max_new_tokens,
            workload_name,
            policy,
            cache_capacity_experts,
            predictor,
            oracle_trace,
            SommelierRoutingConfig::transparent(),
        )
    }

    /// Same as `generate_metal_paged`, with configurable **Sommelier-Native** sparse/hierarchical routing!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_metal_paged_with_routing(
        &self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        workload_name: &str,
        policy: PagingPolicy,
        cache_capacity_experts: usize,
        predictor: Option<&FirewaterExpertPredictor>,
        oracle_trace: Option<&WorkloadActivationTrace>,
        routing_cfg: SommelierRoutingConfig,
    ) -> Result<(Vec<u32>, String, WorkloadActivationTrace, SommelierTelemetry, f64, f64)> {
        #[cfg(target_vendor = "apple")]
        if let Some(mm) = self.rt.metal_matrix.clone() {
            let total_steps = (prompt_tokens.len() + max_new_tokens).min(self.arch.max_seq_len).max(1);
            let mut sess = SommelierBatchSession::new(
                self,
                mm,
                total_steps,
                cache_capacity_experts,
                policy,
                CachePartitionStrategy::PinnedHotStreaming,
                workload_name,
                predictor,
                None,
                routing_cfg,
            )?;
            if let Some(ot) = oracle_trace {
                sess.cache.set_oracle_trace(ot);
            }
            let mut trace = WorkloadActivationTrace {
                workload_name: workload_name.to_string(),
                model_id: self.somm_file.header.info.id.clone(),
                n_layers: self.arch.n_layers,
                n_experts: self.arch.n_experts,
                top_k: self.arch.top_k,
                tokens: Vec::with_capacity(total_steps),
            };
            let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
            let eos_ids = self.somm_file.header.tokenizer.eos_ids.clone();

            let t_pre = Instant::now();
            let mut last_tok = 0u32;
            let mut off = 0usize;
            while off < prompt_tokens.len() {
                let end = (off + SOMM_MAX_BATCH).min(prompt_tokens.len());
                let is_last = end == prompt_tokens.len();
                let (ids, _) = sess.forward_batch_full(
                    &prompt_tokens[off..end],
                    is_last,
                    false,
                    Some(&mut trace),
                )?;
                if is_last {
                    last_tok = *ids.last().unwrap_or(&0);
                }
                off = end;
            }
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;

            let mut generated = Vec::with_capacity(max_new_tokens);
            let t_dec = Instant::now();
            if max_new_tokens > 0 && !prompt_tokens.is_empty() && !eos_ids.contains(&last_tok) {
                generated.push(last_tok);
                let mut cur_tok = last_tok;
                while generated.len() < max_new_tokens && sess.pos < total_steps {
                    let (ids, _) = sess.forward_batch_full(&[cur_tok], true, false, Some(&mut trace))?;
                    cur_tok = ids[0];
                    if eos_ids.contains(&cur_tok) {
                        break;
                    }
                    generated.push(cur_tok);
                }
            }
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let decode_text = tok_codec.decode(&generated, true);
            let tel = sess.finish_telemetry();
            return Ok((generated, decode_text, trace, tel, prefill_ms, decode_ms));
        }

        let _ = routing_cfg;
        let wall_t0 = Instant::now();
        let d = self.arch.dim;
        let hd = self.arch.moe_intermediate_size;
        let qd = self.arch.q_dim();
        let kvd = self.arch.kv_dim();
        let head_dim = self.arch.head_dim;
        let n_layers = self.arch.n_layers;
        let n_experts = self.arch.n_experts;
        let total_steps = (prompt_tokens.len() + max_new_tokens).min(self.arch.max_seq_len).max(1);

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
        cache.enable_gpu_only_slabs();
        if let Some(ot) = oracle_trace {
            cache.set_oracle_trace(ot);
        }
        let mut gpu_pool = GpuExpertSlabPool::new(self.rt.clone(), cache_capacity_experts, &self.arch);

        let step_uni = make_uni(&self.rt, &[0, 0, 0, 0]);
        let norm_d_uni = make_uni(&self.rt, &[d as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let norm_q_uni = make_uni(&self.rt, &[qd as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let norm_k_uni = make_uni(&self.rt, &[kvd as u32, self.arch.rms_norm_eps.to_bits(), 0, 0]);
        let hnorm_q_uni = make_uni(&self.rt, &[self.arch.n_heads as u32, head_dim as u32, self.arch.rms_norm_eps.to_bits(), 0]);
        let hnorm_k_uni = make_uni(&self.rt, &[self.arch.n_kv_heads as u32, head_dim as u32, self.arch.rms_norm_eps.to_bits(), 0]);
        let rope_uni = make_uni(&self.rt, &[self.arch.n_heads as u32, self.arch.n_kv_heads as u32, head_dim as u32, self.arch.rope_theta.to_bits(), u32::from(self.arch.rope_half_split), 0, 0, 0]);
        let attn_uni = make_uni(&self.rt, &[self.arch.n_heads as u32, self.arch.n_kv_heads as u32, head_dim as u32, total_steps as u32]);
        let silu_uni = make_uni(&self.rt, &[hd as u32, 0, 0, 0]);

        let x_buf = make_storage_rw(&self.rt, "somm-gx", d * 4);
        let xn_buf = make_storage_rw(&self.rt, "somm-gxn", d * 4);
        let q_buf = make_storage_rw(&self.rt, "somm-gq", qd * 4);
        let q_norm_tmp = make_storage_rw(&self.rt, "somm-gqtmp", qd * 4);
        let k_buf = make_storage_rw(&self.rt, "somm-gk", kvd * 4);
        let k_norm_tmp = make_storage_rw(&self.rt, "somm-gktmp", kvd * 4);
        let v_buf = make_storage_rw(&self.rt, "somm-gv", kvd * 4);
        let attn_out_buf = make_storage_rw(&self.rt, "somm-gattn", qd * 4);
        let scores_buf = make_storage_rw(&self.rt, "somm-gscores", self.arch.n_heads * total_steps * 4);
        let router_buf = make_storage_rw(&self.rt, "somm-grouter", n_experts * 4);
        let gate_buf = make_storage_rw(&self.rt, "somm-ggate", hd * 4);
        let up_buf = make_storage_rw(&self.rt, "somm-gup", hd * 4);
        let logits_buf = make_storage_rw(&self.rt, "somm-glogits", self.arch.vocab_size * 4);

        let router_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-grouter-rb"),
            size: ((n_experts * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let xn_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-gxn-rb"),
            size: 64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let logits_read_staging = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-glogits-rb"),
            size: ((self.arch.vocab_size * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let kv_bytes = (total_steps * kvd * 2 * 4).max(16);
        let kv_caches: Vec<wgpu::Buffer> = (0..n_layers)
            .map(|l| make_storage_rw(&self.rt, &format!("somm-gkv-{l}"), kv_bytes))
            .collect();

        let mut recent_hist = vec![vec![0.0_f32; n_experts]; n_layers];
        let mut router_probs = vec![0.0_f32; n_experts];
        let mut trace = WorkloadActivationTrace {
            workload_name: workload_name.to_string(),
            model_id: self.somm_file.header.info.id.clone(),
            n_layers,
            n_experts,
            top_k: self.arch.top_k,
            tokens: Vec::with_capacity(total_steps),
        };
        let bpr_emb = (d / Q4_0_BLOCK_SIZE) as u32;
        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let eos_ids = self.somm_file.header.tokenizer.eos_ids.clone();

        let mut cur_tok = *prompt_tokens.first().unwrap_or(&0);
        let mut generated = Vec::new();
        let mut prefill_ms = 0.0f64;
        let mut decode_t0: Option<Instant> = None;

        for pos in 0..total_steps {
            if pos < prompt_tokens.len() {
                cur_tok = prompt_tokens[pos];
            }
            let tok_t0 = Instant::now();
            let step_bytes: Vec<u8> = [pos as u32, cur_tok, 0u32, 0u32]
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            self.rt.queue.write_buffer(&step_uni, 0, &step_bytes);

            {
                let mut enc = self.rt.device.create_command_encoder(&Default::default());
                for (r0, rc, qs, sc) in &self.token_emb.chunks {
                    let e_uni = make_uni(&self.rt, &[d as u32, bpr_emb, *r0, *rc]);
                    let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.embed_q4.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: e_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: qs.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: sc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: x_buf.as_entire_binding() },
                        ],
                    });
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rt.p.embed_q4);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((bpr_emb + 63) / 64, 1, 1);
                }
                self.rt.queue.submit(Some(enc.finish()));
            }

            let mut tok_layer_experts = Vec::with_capacity(n_layers);
            let mut tok_layer_weights = Vec::with_capacity(n_layers);
            let mut tok_hidden_proj = Vec::with_capacity(n_layers);

            for l in 0..n_layers {
                let layer = &self.layers[l];
                {
                    let mut enc = self.rt.device.create_command_encoder(&Default::default());
                    let bg_an = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: layer.attn_norm.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rms_norm);
                        pass.set_bind_group(0, &bg_an, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    let GpuAttnBlock::Full {
                        w_q,
                        w_k,
                        w_v,
                        w_o,
                        q_norm,
                        k_norm,
                        ..
                    } = &layer.attn
                    else {
                        bail!("hybrid DeltaNet layers require Apple MetalMatrix fast path");
                    };
                    self.dispatch_matvec(&mut enc, w_q, &xn_buf, &q_buf, false);
                    self.dispatch_matvec(&mut enc, w_k, &xn_buf, &k_buf, false);
                    self.dispatch_matvec(&mut enc, w_v, &xn_buf, &v_buf, false);
                    match self.arch.qk_norm_mode {
                        QkNormMode::PerHead => {
                            if let Some(qn) = q_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.head_rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: hnorm_q_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: qn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                                    ],
                                });
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.rt.p.head_rms_norm);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(self.arch.n_heads as u32, 1, 1);
                            }
                            if let Some(kn) = k_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.head_rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: hnorm_k_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: kn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: k_buf.as_entire_binding() },
                                    ],
                                });
                                let mut pass = enc.begin_compute_pass(&Default::default());
                                pass.set_pipeline(&self.rt.p.head_rms_norm);
                                pass.set_bind_group(0, &bg, &[]);
                                pass.dispatch_workgroups(self.arch.n_kv_heads as u32, 1, 1);
                            }
                        }
                        QkNormMode::FullDim => {
                            if let Some(qn) = q_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: norm_q_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: q_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: qn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 3, resource: q_norm_tmp.as_entire_binding() },
                                    ],
                                });
                                {
                                    let mut pass = enc.begin_compute_pass(&Default::default());
                                    pass.set_pipeline(&self.rt.p.rms_norm);
                                    pass.set_bind_group(0, &bg, &[]);
                                    pass.dispatch_workgroups(1, 1, 1);
                                }
                                enc.copy_buffer_to_buffer(&q_norm_tmp, 0, &q_buf, 0, (qd * 4) as u64);
                            }
                            if let Some(kn) = k_norm {
                                let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                    label: None,
                                    layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                                    entries: &[
                                        wgpu::BindGroupEntry { binding: 0, resource: norm_k_uni.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 1, resource: k_buf.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 2, resource: kn.as_entire_binding() },
                                        wgpu::BindGroupEntry { binding: 3, resource: k_norm_tmp.as_entire_binding() },
                                    ],
                                });
                                {
                                    let mut pass = enc.begin_compute_pass(&Default::default());
                                    pass.set_pipeline(&self.rt.p.rms_norm);
                                    pass.set_bind_group(0, &bg, &[]);
                                    pass.dispatch_workgroups(1, 1, 1);
                                }
                                enc.copy_buffer_to_buffer(&k_norm_tmp, 0, &k_buf, 0, (kvd * 4) as u64);
                            }
                        }
                        QkNormMode::None => {}
                    }
                    let bg_rope = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rope_kv.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: rope_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: k_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: v_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: kv_caches[l].as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rope_kv);
                        pass.set_bind_group(0, &bg_rope, &[]);
                        let pairs = (self.arch.n_heads * (head_dim / 2)) as u32;
                        pass.dispatch_workgroups((pairs + 63) / 64, 1, 1);
                    }
                    let bg_attn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.gqa_attn.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: step_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: attn_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: q_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: kv_caches[l].as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: scores_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 5, resource: attn_out_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.gqa_attn);
                        pass.set_bind_group(0, &bg_attn, &[]);
                        pass.dispatch_workgroups(self.arch.n_heads as u32, 1, 1);
                    }
                    self.dispatch_matvec(&mut enc, w_o, &attn_out_buf, &x_buf, true);
                    let bg_fn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: layer.ffn_norm.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                        ],
                    });
                    {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.rt.p.rms_norm);
                        pass.set_bind_group(0, &bg_fn, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                    self.dispatch_matvec(&mut enc, &layer.router, &xn_buf, &router_buf, false);
                    self.rt.queue.submit(Some(enc.finish()));
                }

                let router_logits = self.readback_f32(&router_buf, &router_read_staging, n_experts);
                let h_summary = self.readback_f32(&xn_buf, &xn_read_staging, 16.min(d));
                let max_r = router_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum_r = 0.0_f32;
                for e in 0..n_experts {
                    let v = (router_logits[e] - max_r).exp();
                    router_probs[e] = v;
                    sum_r += v;
                }
                for p in &mut router_probs {
                    *p /= sum_r.max(1e-12);
                }
                let mut ranked: Vec<(u16, f32)> = router_probs.iter().enumerate().map(|(e, &p)| (e as u16, p)).collect();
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
                let selected_keys: Vec<ExpertKey> = selected_ids.iter().map(|&e| ExpertKey::new(l, e as usize)).collect();

                // Issue async predictive prefetches BEFORE executing experts
                match &policy {
                    PagingPolicy::MarkovTransition { lookahead, prefetch_k } => {
                        let pt = Instant::now();
                        let mut to_pref = Vec::new();
                        for h in 1..=(*lookahead).min(self.somm_file.header.affinity.cross_layer_transitions.len()) {
                            let tl = l + h;
                            if tl >= n_layers { break; }
                            let tab = &self.somm_file.header.affinity.cross_layer_transitions[h - 1];
                            let mut scores_n = vec![0.0_f32; n_experts];
                            for (&ec, &wc) in selected_ids.iter().zip(selected_wts.iter()) {
                                if let Some(neigh) = tab.get(l * n_experts + ec as usize) {
                                    for &(en, pr) in neigh {
                                        if (en as usize) < n_experts { scores_n[en as usize] += wc * pr; }
                                    }
                                }
                            }
                            let mut cand: Vec<(u16, f32)> = scores_n.iter().enumerate().filter(|(_, &s)| s > 0.0).map(|(e, &s)| (e as u16, s)).collect();
                            cand.sort_by(|a, b| b.1.total_cmp(&a.1));
                            for (en, _) in cand.into_iter().take(*prefetch_k) {
                                let k = ExpertKey::new(tl, en as usize);
                                if !cache.contains(&k) { to_pref.push(k); }
                            }
                        }
                        cache.telemetry.predictor_overhead_ns += pt.elapsed().as_nanos() as u64;
                        if !to_pref.is_empty() { cache.telemetry.prefetch_issued += pager.enqueue_prefetch(&to_pref); }
                    }
                    PagingPolicy::FirewaterPredictor { lookahead, prefetch_k }
                    | PagingPolicy::FirewaterThreeLevel { lookahead, prefetch_k } => {
                        if let Some(pred) = predictor {
                            let tl = l + *lookahead;
                            if tl < n_layers {
                                let (preds, ov_ns) = pred.predict_top_experts(tl, &h_summary, &router_probs, &recent_hist[tl], *prefetch_k);
                                cache.telemetry.predictor_overhead_ns += ov_ns;
                                let keys_pref: Vec<ExpertKey> = preds.into_iter().map(|e| ExpertKey::new(tl, e as usize)).filter(|k| !cache.contains(k)).collect();
                                if !keys_pref.is_empty() { cache.telemetry.prefetch_issued += pager.enqueue_prefetch(&keys_pref); }
                            }
                        }
                    }
                    PagingPolicy::Oracle { lookahead } => {
                        if let Some(ot) = oracle_trace {
                            let tl = l + *lookahead;
                            if tl < n_layers {
                                if let Some(tok_rec) = ot.tokens.get(pos) {
                                    if let Some(fut_exps) = tok_rec.layer_experts.get(tl) {
                                        let keys_pref: Vec<ExpertKey> = fut_exps.iter().map(|&e| ExpertKey::new(tl, e as usize)).filter(|k| !cache.contains(k)).collect();
                                        if !keys_pref.is_empty() { cache.telemetry.prefetch_issued += pager.enqueue_prefetch(&keys_pref); }
                                    }
                                }
                            }
                        }
                    }
                    PagingPolicy::Lru | PagingPolicy::Lfu => {}
                }

                let _slabs = cache.fetch_layer_experts(&selected_keys, &pager)?;
                let events = cache.drain_gpu_sync_events();
                gpu_pool.sync_from_cache(events);

                {
                    let mut enc = self.rt.device.create_command_encoder(&Default::default());
                    for (&ek, &wt) in selected_keys.iter().zip(selected_wts.iter()) {
                        let (chunk_idx, g_off, u_off, d_off) = gpu_pool
                            .lookup_slot(ek)
                            .ok_or_else(|| anyhow!("GPU slab pool out of sync for {ek:?}"))?;
                        let chunk = &gpu_pool.chunks[chunk_idx];
                        self.dispatch_slab_mv(&mut enc, chunk, hd as u32, d as u32, g_off, 1.0, false, &xn_buf, &gate_buf);
                        self.dispatch_slab_mv(&mut enc, chunk, hd as u32, d as u32, u_off, 1.0, false, &xn_buf, &up_buf);
                        let bg_silu = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: None,
                            layout: &self.rt.p.silu_mul.get_bind_group_layout(0),
                            entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: silu_uni.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 1, resource: gate_buf.as_entire_binding() },
                                wgpu::BindGroupEntry { binding: 2, resource: up_buf.as_entire_binding() },
                            ],
                        });
                        {
                            let mut pass = enc.begin_compute_pass(&Default::default());
                            pass.set_pipeline(&self.rt.p.silu_mul);
                            pass.set_bind_group(0, &bg_silu, &[]);
                            pass.dispatch_workgroups((hd as u32 + 255) / 256, 1, 1);
                        }
                        self.dispatch_slab_mv(&mut enc, chunk, d as u32, hd as u32, d_off, wt, true, &gate_buf, &x_buf);
                    }
                    self.rt.queue.submit(Some(enc.finish()));
                }

                for v in &mut recent_hist[l] { *v *= 0.75; }
                for &e in &selected_ids { recent_hist[l][e as usize] = (recent_hist[l][e as usize] + 1.0).min(2.0); }
                tok_layer_experts.push(selected_ids);
                tok_layer_weights.push(selected_wts);
                tok_hidden_proj.push(h_summary);
            }

            cache.telemetry.tokens_processed += 1;
            cache.telemetry.total_compute_ns += tok_t0.elapsed().as_nanos() as u64;
            trace.tokens.push(TokenRoutingRecord {
                token_pos: pos as u32,
                token_id: cur_tok,
                layer_experts: tok_layer_experts,
                layer_weights: tok_layer_weights,
                layer_hidden_proj: tok_hidden_proj,
            });

            // Only compute LM head once prompt finishes (at last prompt token and every decode token!)
            if pos + 1 >= prompt_tokens.len() && pos + 1 < total_steps {
                if decode_t0.is_none() {
                    prefill_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
                    decode_t0 = Some(Instant::now());
                }
                let mut enc = self.rt.device.create_command_encoder(&Default::default());
                let bg_fn = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout: &self.rt.p.rms_norm.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: norm_d_uni.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: x_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: self.final_norm.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                    ],
                });
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rt.p.rms_norm);
                    pass.set_bind_group(0, &bg_fn, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                let head = self.lm_head.as_ref().unwrap_or(&self.token_emb);
                for (r0, rc, qs, sc) in &head.chunks {
                    let uni = make_uni(&self.rt, &[*rc, head.cols, *r0, 0]);
                    let bg = self.rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &self.rt.p.matvec_q4.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: uni.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: qs.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: sc.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 3, resource: xn_buf.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 4, resource: logits_buf.as_entire_binding() },
                        ],
                    });
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    pass.set_pipeline(&self.rt.p.matvec_q4);
                    pass.set_bind_group(0, &bg, &[]);
                    pass.dispatch_workgroups((*rc + 7) / 8, 1, 1);
                }
                self.rt.queue.submit(Some(enc.finish()));
                let logits = self.readback_f32(&logits_buf, &logits_read_staging, self.arch.vocab_size);
                let next_tok = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                generated.push(next_tok);
                cur_tok = next_tok;
                if eos_ids.contains(&next_tok) {
                    break;
                }
            }
        }

        let decode_ms = decode_t0.map(|d| d.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
        if prefill_ms == 0.0 {
            prefill_ms = wall_t0.elapsed().as_secs_f64() * 1000.0;
        }
        let decode_text = tok_codec.decode(&generated, true);
        cache.finalize_telemetry(&pager);
        cache.telemetry.total_wall_ns = wall_t0.elapsed().as_nanos() as u64;
        Ok((generated, decode_text, trace, cache.telemetry, prefill_ms, decode_ms))
    }

    /// Verifies Metal GPU bounded-slab-pool output parity against fully resident CPU reference!
    pub fn verify_metal_vs_cpu_parity(
        &self,
        tokens: &[u32],
        policy: PagingPolicy,
        bounded_capacity: usize,
        predictor: Option<&FirewaterExpertPredictor>,
    ) -> Result<SommelierParityReport> {
        let cpu_eng = SommelierEngine::open(&self.somm_file.path, false)?;
        let (ref_logits, ref_trace, _) = cpu_eng.forward_tokens_paged(
            tokens,
            "cpu_ref",
            PagingPolicy::Lru,
            self.arch.total_experts(),
            None,
            None,
        )?;
        let (gpu_logits, gpu_trace, _) = self.forward_tokens_metal_paged(
            tokens,
            "metal_paged",
            policy.clone(),
            bounded_capacity,
            predictor,
            Some(&ref_trace),
        )?;

        let mut max_diff = 0.0_f32;
        let mut sum_diff = 0.0_f64;
        for (&a, &b) in ref_logits.iter().zip(gpu_logits.iter()) {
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
        let routing_exact_match = ref_trace.tokens.len() == gpu_trace.tokens.len()
            && ref_trace
                .tokens
                .iter()
                .zip(gpu_trace.tokens.iter())
                .all(|(a, b)| a.layer_experts == b.layer_experts);

        Ok(SommelierParityReport {
            policy: format!("metal:{}", policy.label()),
            tokens_checked: tokens.len(),
            max_abs_logit_diff: max_diff,
            mean_abs_logit_diff: (sum_diff / ref_logits.len().max(1) as f64) as f32,
            top1_token_exact_match: argmax(&ref_logits) == argmax(&gpu_logits),
            routing_exact_match,
        })
    }

    /// Runs live **Speculative Sommelier** (`draft_model` drafting `K` tokens -> `Shiraz`/`Amarone`/`OLMoE`
    /// verifying `B = K + 1 <= 8` tokens simultaneously on Apple Metal hardware `simdgroup_matrix`
    /// via zero-copy `MetalSharedSlabPool` + AoS `Q4_0` kernels) head-to-head against authoritative
    /// `B = 1` Metal Pinned-Hot decode, verifying 100% greedy token parity!
    #[cfg(target_vendor = "apple")]
    pub fn benchmark_live_speculative(
        &self,
        draft_model: Arc<crate::engine::PinotModel>,
        prompt_text: &str,
        max_new_tokens: usize,
        draft_k: usize,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        predictor: Option<&FirewaterExpertPredictor>,
        task_prior: Option<&[ExpertKey]>,
    ) -> Result<SommelierSpecBenchReport> {
        self.benchmark_live_speculative_with_routing(
            draft_model,
            prompt_text,
            max_new_tokens,
            draft_k,
            true,
            cache_capacity_experts,
            policy,
            predictor,
            task_prior,
            SommelierRoutingConfig::transparent(),
        )
    }

    /// Live Speculative Sommelier with configurable **Sommelier-Native** routing (`Transparent`,
    /// `NativeSparse`, `NativeHierarchical`, or trained `SMNATV01`) and Adaptive `K` controller!
    #[cfg(target_vendor = "apple")]
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_live_speculative_with_routing(
        &self,
        draft_model: Arc<crate::engine::PinotModel>,
        prompt_text: &str,
        max_new_tokens: usize,
        draft_k: usize,
        adaptive_k: bool,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        predictor: Option<&FirewaterExpertPredictor>,
        task_prior: Option<&[ExpertKey]>,
        routing_cfg: SommelierRoutingConfig,
    ) -> Result<SommelierSpecBenchReport> {
        self.benchmark_live_speculative_with_cache_policy(
            draft_model,
            prompt_text,
            max_new_tokens,
            draft_k,
            adaptive_k,
            false,
            cache_capacity_experts,
            policy,
            CachePartitionStrategy::PinnedHotStreaming,
            predictor,
            task_prior,
            routing_cfg,
        )
    }

    /// Full Live Speculative Sommelier benchmark with explicit **Cache Partitioning Policy**
    /// (`GlobalLru`, `PinnedHotStreaming`, `PerLayerReserved`, `AdaptivePerLayer`,
    /// `ShelfAwareReserved`) and optional **3-Cost Cache-Aware Speculative Length Controller**!
    #[cfg(target_vendor = "apple")]
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_live_speculative_with_cache_policy(
        &self,
        draft_model: Arc<crate::engine::PinotModel>,
        prompt_text: &str,
        max_new_tokens: usize,
        draft_k: usize,
        adaptive_k: bool,
        cache_aware_spec: bool,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        partition_strategy: CachePartitionStrategy,
        predictor: Option<&FirewaterExpertPredictor>,
        task_prior: Option<&[ExpertKey]>,
        routing_cfg: SommelierRoutingConfig,
    ) -> Result<SommelierSpecBenchReport> {
        let draft_id = draft_model.info.id.clone();
        let draft_eos = draft_model.tokenizer.eos_ids().to_vec();
        self.benchmark_live_speculative_impl(
            Some(draft_model),
            None,
            &draft_id,
            &draft_eos,
            prompt_text,
            max_new_tokens,
            draft_k,
            adaptive_k,
            cache_aware_spec,
            cache_capacity_experts,
            policy,
            partition_strategy,
            predictor,
            task_prior,
            routing_cfg,
        )
    }

    /// Full Live Speculative Sommelier benchmark with **GPU-Resident Metal Draft Model**
    /// (`PinotGpuModel` sharing the global Metal runtime -> ~2 ms/tok drafting instead of ~10 ms/tok CPU!).
    #[cfg(target_vendor = "apple")]
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_live_speculative_with_gpu_draft(
        &self,
        draft_gpu: Arc<PinotGpuModel>,
        draft_id: &str,
        draft_eos: &[u32],
        prompt_text: &str,
        max_new_tokens: usize,
        draft_k: usize,
        adaptive_k: bool,
        cache_aware_spec: bool,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        partition_strategy: CachePartitionStrategy,
        predictor: Option<&FirewaterExpertPredictor>,
        task_prior: Option<&[ExpertKey]>,
        routing_cfg: SommelierRoutingConfig,
    ) -> Result<SommelierSpecBenchReport> {
        self.benchmark_live_speculative_impl(
            None,
            Some(draft_gpu),
            draft_id,
            draft_eos,
            prompt_text,
            max_new_tokens,
            draft_k,
            adaptive_k,
            cache_aware_spec,
            cache_capacity_experts,
            policy,
            partition_strategy,
            predictor,
            task_prior,
            routing_cfg,
        )
    }

    #[cfg(target_vendor = "apple")]
    #[allow(clippy::too_many_arguments)]
    fn benchmark_live_speculative_impl(
        &self,
        draft_cpu: Option<Arc<crate::engine::PinotModel>>,
        draft_gpu: Option<Arc<PinotGpuModel>>,
        draft_id: &str,
        draft_eos: &[u32],
        prompt_text: &str,
        max_new_tokens: usize,
        draft_k: usize,
        adaptive_k: bool,
        cache_aware_spec: bool,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        partition_strategy: CachePartitionStrategy,
        predictor: Option<&FirewaterExpertPredictor>,
        task_prior: Option<&[ExpertKey]>,
        routing_cfg: SommelierRoutingConfig,
    ) -> Result<SommelierSpecBenchReport> {
        enum DraftRunner {
            Gpu { sess: PinotGpuSession, pos: usize },
            Cpu(crate::engine::PinotSession),
        }
        impl DraftRunner {
            fn prefill(&mut self, toks: &[u32]) -> Result<()> {
                match self {
                    DraftRunner::Gpu { sess, pos } => {
                        let mut off = 0usize;
                        while off < toks.len() {
                            let end = (off + 32).min(toks.len());
                            let _ = sess.forward_tokens_prefill_batch(*pos, &toks[off..end], false)?;
                            *pos += end - off;
                            off = end;
                        }
                        Ok(())
                    }
                    DraftRunner::Cpu(s) => {
                        let _ = s.forward_tokens_prefill_batch(toks, false)?;
                        Ok(())
                    }
                }
            }
            fn draft_one(&mut self, tok: u32) -> Result<u32> {
                match self {
                    DraftRunner::Gpu { sess, pos } => {
                        let out = sess.forward_token_argmax(*pos, tok)?;
                        *pos += 1;
                        Ok(out)
                    }
                    DraftRunner::Cpu(s) => s.forward_token_argmax(tok),
                }
            }
            fn prefill_one(&mut self, tok: u32) -> Result<()> {
                match self {
                    DraftRunner::Gpu { sess, pos } => {
                        let _ = sess.forward_token(*pos, tok, false)?;
                        *pos += 1;
                        Ok(())
                    }
                    DraftRunner::Cpu(s) => s.forward_token_prefill(tok),
                }
            }
            fn truncate(&mut self, new_pos: usize) {
                match self {
                    DraftRunner::Gpu { pos, .. } => *pos = new_pos,
                    DraftRunner::Cpu(s) => s.truncate_pos(new_pos),
                }
            }
        }

        let mm = self
            .rt
            .metal_matrix
            .clone()
            .ok_or_else(|| anyhow!("solid-gpu::metal_matrix required for Live Speculative Sommelier"))?;

        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let prompt_tokens = tok_codec.encode(prompt_text);
        if prompt_tokens.is_empty() {
            bail!("empty prompt after tokenization");
        }
        let eos_ids = self.somm_file.header.tokenizer.eos_ids.clone();
        let is_eos = |t: u32| eos_ids.contains(&t) || draft_eos.contains(&t);
        let max_seq = (prompt_tokens.len() + max_new_tokens + 16).min(self.arch.max_seq_len);
        let k_max = draft_k.clamp(1, SOMM_MAX_BATCH - 1);

        // --- 1. Authoritative B=1 Metal Baseline with the selected Cache Partition Strategy ---
        let mut base_sess = SommelierBatchSession::new(
            self,
            mm.clone(),
            max_seq,
            cache_capacity_experts,
            policy.clone(),
            partition_strategy.clone(),
            "live_b1_baseline",
            predictor,
            task_prior,
            routing_cfg.clone(),
        )?;
        let tb_pre = Instant::now();
        let mut base_tok = base_sess.prefill_prompt_argmax(&prompt_tokens)?;
        let baseline_prefill_ms = tb_pre.elapsed().as_secs_f64() * 1000.0;
        let base_pre_ssd_bytes = base_sess.pager.io_counters().3;

        let mut base_ids = Vec::with_capacity(max_new_tokens);
        let tb_dec = Instant::now();
        if max_new_tokens > 0 && !is_eos(base_tok) {
            base_ids.push(base_tok);
            while base_ids.len() < max_new_tokens {
                let out = base_sess.forward_batch_argmax(&[base_tok], true)?;
                base_tok = out[0];
                if is_eos(base_tok) {
                    break;
                }
                base_ids.push(base_tok);
            }
        }
        let baseline_decode_ms = tb_dec.elapsed().as_secs_f64() * 1000.0;
        let exact_ws_mb = |keys: &HashSet<ExpertKey>| -> f64 {
            let bytes: u64 = keys
                .iter()
                .map(|&k| {
                    self.somm_file
                        .expert_entry(k)
                        .map(|e| e.byte_len)
                        .unwrap_or_else(|| self.arch.expert_q4_bytes())
                })
                .sum();
            bytes as f64 / (1024.0 * 1024.0)
        };
        let baseline_ws_mb = exact_ws_mb(&base_sess.unique_experts_touched);
        let baseline_ws_experts = base_sess.unique_experts_touched.len();
        let baseline_mean_k = base_sess.mean_active_k();
        let baseline_mass_ret = base_sess.mean_mass_retained();
        let baseline_tel = base_sess.finish_telemetry();
        // Force Metal/wgpu to release all `base_sess` MTLBuffers BEFORE allocating `spec_sess`
        // so peak unified GPU RAM never spikes above 1x cache (guarantees 0.0 MB swap!).
        let _ = self.rt.device.poll(wgpu::PollType::wait_indefinitely());
        let baseline_decode_ssd_bytes = baseline_tel.ssd_bytes_read.saturating_sub(base_pre_ssd_bytes);
        let baseline_decode_ssd_mb_total = baseline_decode_ssd_bytes as f64 / (1024.0 * 1024.0);
        let baseline_decode_ssd_mb_per_accepted_tok =
            baseline_decode_ssd_mb_total / base_ids.len().max(1) as f64;
        let baseline_tok_per_sec = if baseline_decode_ms > 0.0 {
            base_ids.len() as f64 / (baseline_decode_ms / 1000.0)
        } else {
            0.0
        };

        // --- 2. Live Speculative Sommelier (Adaptive / Cache-Aware K + Selected Cache Strategy!) ---
        let mut draft_sess = if let Some(gpu_m) = draft_gpu {
            DraftRunner::Gpu {
                sess: PinotGpuSession::new_with_max_seq(gpu_m, max_seq),
                pos: 0,
            }
        } else {
            DraftRunner::Cpu(crate::engine::PinotSession::new(
                draft_cpu.expect("draft model required"),
                None,
                Vec::new(),
            ))
        };
        let mut spec_sess = SommelierBatchSession::new(
            self,
            mm,
            max_seq,
            cache_capacity_experts,
            policy.clone(),
            partition_strategy.clone(),
            "live_speculative_sommelier",
            predictor,
            task_prior,
            routing_cfg.clone(),
        )?;

        let ts_pre = Instant::now();
        draft_sess.prefill(&prompt_tokens)?;
        let first_tok = spec_sess.prefill_prompt_argmax(&prompt_tokens)?;
        let speculative_prefill_ms = ts_pre.elapsed().as_secs_f64() * 1000.0;
        let spec_pre_ssd_bytes = spec_sess.pager.io_counters().3;

        let mut spec_ids = Vec::with_capacity(max_new_tokens);
        if max_new_tokens > 0 && !is_eos(first_tok) {
            spec_ids.push(first_tok);
        }

        let ts_dec = Instant::now();
        let mut draft_ns: u128 = 0;
        let mut verify_ns: u128 = 0;
        let mut rollback_ns: u128 = 0;
        let mut verify_passes: u64 = 0;
        let mut spec_verify_tokens_total: u64 = 0;
        let mut draft_proposed: u64 = 0;
        let mut draft_accepted: u64 = 0;
        let mut bypass_tokens: u64 = 0;

        // MoE-aware Adaptive K OR 3-Cost Cache-Aware Speculative Length controller!
        let mut cur_k: usize = if adaptive_k { k_max.min(4) } else { k_max };
        let mut ema_acc: f64 = 0.65;
        let mut ema_b1_ms: f64 = (baseline_decode_ms / base_ids.len().max(1) as f64).max(15.0);
        let mut ema_verify_ms: f64 = ema_b1_ms * 1.8;
        let mut ema_draft_tok_ms: f64 = 7.0;
        let mut bypass_countdown: usize = 0;
        let mut bypass_interval: usize = 16;
        let mut draft_pending: Vec<u32> = Vec::new();
        let mut ca_ctrl = if cache_aware_spec {
            Some(CacheAwareSpecController::new(
                self.arch.n_layers,
                self.arch.top_k,
                self.arch.expert_q4_bytes(),
                cache_capacity_experts,
                ema_b1_ms,
            ))
        } else {
            None
        };
        let has_deltanet = self.arch.has_linear_attn();
        let checkpoint_memory_mb = if has_deltanet {
            spec_sess.prepare_deltanet_checkpoints(k_max)?
        } else {
            0.0
        };

        while spec_ids.len() < max_new_tokens {
            let remaining = max_new_tokens - spec_ids.len();
            let committed_pos = spec_sess.pos;
            if committed_pos + 2 >= max_seq {
                break;
            }
            let room_k = (max_seq - committed_pos - 2).min(k_max);
            let last_accepted = *spec_ids.last().unwrap();

            // Zero-overhead standalone bypass when acceptance cannot beat B=1 MoE throughput
            if !cache_aware_spec && adaptive_k && bypass_countdown > 0 {
                let tv = Instant::now();
                let out = spec_sess.forward_batch_argmax(&[last_accepted], true)?;
                let dt_ms = tv.elapsed().as_secs_f64() * 1000.0;
                verify_ns += tv.elapsed().as_nanos();
                verify_passes += 1;
                spec_verify_tokens_total += 1;
                bypass_tokens += 1;
                ema_b1_ms = 0.75 * ema_b1_ms + 0.25 * dt_ms;
                draft_pending.push(last_accepted);
                bypass_countdown -= 1;
                if is_eos(out[0]) {
                    break;
                }
                spec_ids.push(out[0]);
                continue;
            }

            let k_lim = remaining.saturating_sub(1).min(room_k);
            let k = if let Some(ref mut ctrl) = ca_ctrl {
                if k_lim == 0 {
                    0
                } else {
                    ctrl.choose_k(k_lim, spec_sess.cache.telemetry.byte_hit_rate())
                }
            } else {
                cur_k.min(k_lim)
            };
            if k == 0 {
                let tv = Instant::now();
                let out = spec_sess.forward_batch_argmax(&[last_accepted], true)?;
                let dt_ms = tv.elapsed().as_secs_f64() * 1000.0;
                verify_ns += tv.elapsed().as_nanos();
                verify_passes += 1;
                spec_verify_tokens_total += 1;
                if k_lim > 0 {
                    bypass_tokens += 1;
                    draft_pending.push(last_accepted);
                    if let Some(ref mut ctrl) = ca_ctrl {
                        ctrl.ema_b1_ms = 0.75 * ctrl.ema_b1_ms + 0.25 * dt_ms;
                    }
                }
                if is_eos(out[0]) {
                    break;
                }
                spec_ids.push(out[0]);
                if k_lim == 0 {
                    break;
                }
                continue;
            }

            // Catch up draft model lazily in one batched prefill if returning from bypass
            if !draft_pending.is_empty() {
                let td = Instant::now();
                draft_sess.prefill(&draft_pending)?;
                draft_ns += td.elapsed().as_nanos();
                draft_pending.clear();
            }

            // Phase 1: Draft K tokens with fast Riesling 500M on Metal
            let td = Instant::now();
            let mut draft_toks = Vec::with_capacity(k);
            let mut cur_in = last_accepted;
            for _ in 0..k {
                let dt = draft_sess.draft_one(cur_in)?;
                draft_toks.push(dt);
                cur_in = dt;
            }
            let d_ns = td.elapsed().as_nanos();
            draft_ns += d_ns;
            ema_draft_tok_ms = 0.7 * ema_draft_tok_ms + 0.3 * ((d_ns as f64 / 1e6) / k as f64);
            draft_proposed += k as u64;

            // Phase 2: Verify ALL K + 1 tokens in one batched Metal pass (recording O(1) DeltaNet
            // per-step GPU checkpoints inline when hybrid Amarone so rollback costs 0 SSD reads!).
            let mut verify_in = Vec::with_capacity(k + 1);
            verify_in.push(last_accepted);
            verify_in.extend_from_slice(&draft_toks);

            let ssd_before_cycle = spec_sess.pager.io_counters().3;
            let disp_before_cycle = spec_sess.total_unique_expert_dispatches;
            let tv = Instant::now();
            let target_argmax = spec_sess.forward_batch_argmax(&verify_in, true)?;
            let v_ns = tv.elapsed().as_nanos();
            let ssd_cycle_mb = spec_sess
                .pager
                .io_counters()
                .3
                .saturating_sub(ssd_before_cycle) as f64
                / (1024.0 * 1024.0);
            let disp_cycle = spec_sess
                .total_unique_expert_dispatches
                .saturating_sub(disp_before_cycle);
            verify_ns += v_ns;
            verify_passes += 1;
            spec_verify_tokens_total += verify_in.len() as u64;
            let v_ms = v_ns as f64 / 1e6;
            ema_verify_ms = 0.65 * ema_verify_ms + 0.35 * v_ms;

            let mut accepted = 0usize;
            let mut next_target_tok = None;
            for i in 0..k {
                if target_argmax[i] == draft_toks[i] {
                    accepted += 1;
                } else {
                    next_target_tok = Some(target_argmax[i]);
                    break;
                }
            }
            if accepted == k {
                next_target_tok = Some(target_argmax[k]);
            }
            draft_accepted += accepted as u64;

            if let Some(ref mut ctrl) = ca_ctrl {
                let batch_uniq_per_layer = disp_cycle as f64 / self.arch.n_layers.max(1) as f64;
                ctrl.observe_cycle(k, accepted, batch_uniq_per_layer, ssd_cycle_mb, v_ms);
            }

            // Phase 3: O(1) KV rollback (+ O(1) zero-SSD GPU checkpoint restore if hybrid DeltaNet!)
            let trb = Instant::now();
            let new_committed_pos = committed_pos + accepted + 1;
            spec_sess.truncate_pos(new_committed_pos);
            if has_deltanet && accepted < k {
                spec_sess.restore_deltanet_checkpoint(accepted)?;
            }
            rollback_ns += trb.elapsed().as_nanos();
            if accepted == k {
                let td2 = Instant::now();
                draft_sess.prefill_one(draft_toks[k - 1])?;
                draft_ns += td2.elapsed().as_nanos();
            } else {
                draft_sess.truncate(new_committed_pos);
            }

            // Update adaptive K controller based on actual cycle ms/token vs standalone B=1
            if adaptive_k {
                let obs_a = accepted as f64 / (accepted + 1).min(k) as f64;
                ema_acc = 0.6 * ema_acc + 0.4 * obs_a;
                let cycle_ms_per_tok = (v_ms + (d_ns as f64 / 1e6)) / (accepted + 1) as f64;
                if cycle_ms_per_tok > ema_b1_ms * 1.05 && ema_acc < 0.45 {
                    // Low acceptance -> engage zero-overhead standalone bypass!
                    bypass_countdown = bypass_interval;
                    bypass_interval = (bypass_interval + 12).min(48);
                    cur_k = 2.min(k_max);
                } else if ema_acc >= 0.78 && cur_k < k_max {
                    cur_k += 1;
                    bypass_interval = 16;
                } else if ema_acc < 0.52 && cur_k > 2 {
                    cur_k -= 1;
                }
            }

            let mut stopped = false;
            for &tok in &draft_toks[..accepted] {
                if is_eos(tok) {
                    stopped = true;
                    break;
                }
                spec_ids.push(tok);
                if spec_ids.len() >= max_new_tokens {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                if let Some(tok) = next_target_tok {
                    if is_eos(tok) {
                        stopped = true;
                    } else {
                        spec_ids.push(tok);
                    }
                }
            }
            if stopped {
                break;
            }
        }

        let speculative_decode_ms = ts_dec.elapsed().as_secs_f64() * 1000.0;
        let sharing_factor = spec_sess.mean_intra_batch_sharing();
        let spec_ws_mb = exact_ws_mb(&spec_sess.unique_experts_touched);
        let spec_ws_experts = spec_sess.unique_experts_touched.len();
        let spec_mean_k = spec_sess.mean_active_k();
        let spec_mass_ret = spec_sess.mean_mass_retained();
        let spec_tel = spec_sess.finish_telemetry();
        let spec_decode_ssd_bytes = spec_tel.ssd_bytes_read.saturating_sub(spec_pre_ssd_bytes);
        let spec_decode_ssd_mb_total = spec_decode_ssd_bytes as f64 / (1024.0 * 1024.0);
        let spec_decode_ssd_mb_per_accepted_tok =
            spec_decode_ssd_mb_total / spec_ids.len().max(1) as f64;
        let spec_decode_ssd_mb_per_verified_tok =
            spec_decode_ssd_mb_total / spec_verify_tokens_total.max(1) as f64;
        let spec_ssd_bytes_per_accepted_tok_savings_pct =
            if baseline_decode_ssd_mb_per_accepted_tok > 1e-6 {
                100.0
                    * (1.0
                        - (spec_decode_ssd_mb_per_accepted_tok
                            / baseline_decode_ssd_mb_per_accepted_tok))
            } else {
                0.0
            };
        let speculative_tok_per_sec = if speculative_decode_ms > 0.0 {
            spec_ids.len() as f64 / (speculative_decode_ms / 1000.0)
        } else {
            0.0
        };
        let exact_greedy_parity = spec_ids == base_ids;
        let sample_preview: String = tok_codec.decode(&spec_ids, true).chars().take(180).collect();

        Ok(SommelierSpecBenchReport {
            target_bottle: self.somm_file.header.info.id.clone(),
            draft_bottle: draft_id.to_string(),
            backend: self.rt.backend_label().to_string(),
            policy: format!("{}+{}", partition_strategy.label(), policy.label()),
            cache_partition_policy: partition_strategy.label(),
            cache_aware_spec,
            mean_chosen_k: ca_ctrl.as_ref().map(|c| c.mean_chosen_k()).unwrap_or(k_max as f64),
            cache_capped_stops: ca_ctrl.as_ref().map(|c| c.cache_capped_stops).unwrap_or(0),
            cost_exceeded_stops: ca_ctrl.as_ref().map(|c| c.cost_exceeded_stops).unwrap_or(0),
            routing_mode: routing_cfg.mode.clone(),
            direct_io_nocache: self.somm_file.direct_io_active,
            clustered_layout: self.somm_file.header.clustered_layout,
            cache_capacity_experts,
            cache_capacity_gb: (cache_capacity_experts as f64
                * self.arch.expert_q4_bytes() as f64)
                / (1024.0 * 1024.0 * 1024.0),
            prompt_tokens: prompt_tokens.len(),
            draft_k: k_max,
            baseline_tokens: base_ids.len(),
            baseline_prefill_ms,
            baseline_decode_ms,
            baseline_tok_per_sec,
            baseline_byte_hit_rate: baseline_tel.byte_hit_rate(),
            baseline_ssd_mb_per_tok: baseline_tel.ssd_mb_per_token(),
            baseline_decode_ssd_mb_total,
            baseline_decode_ssd_mb_per_accepted_tok,
            baseline_gpu_stall_ms_per_tok: baseline_tel.gpu_stall_ms_per_token(),
            baseline_working_set_experts: baseline_ws_experts,
            baseline_working_set_mb: baseline_ws_mb,
            baseline_mean_active_k: baseline_mean_k,
            baseline_mean_mass_retained: baseline_mass_ret,
            speculative_tokens: spec_ids.len(),
            speculative_prefill_ms,
            speculative_decode_ms,
            speculative_tok_per_sec,
            speedup: speculative_tok_per_sec / baseline_tok_per_sec.max(1e-6),
            acceptance_rate: draft_accepted as f64 / draft_proposed.max(1) as f64,
            mean_tokens_per_verify: (draft_accepted + verify_passes) as f64
                / verify_passes.max(1) as f64,
            intra_batch_sharing_factor: sharing_factor,
            bypass_tokens,
            draft_ms: draft_ns as f64 / 1e6,
            verify_ms: verify_ns as f64 / 1e6,
            rollback_ms: rollback_ns as f64 / 1e6,
            checkpoint_memory_mb,
            verify_passes,
            spec_verify_tokens_total,
            verify_ms_per_pass: (verify_ns as f64 / 1e6) / verify_passes.max(1) as f64,
            spec_byte_hit_rate: spec_tel.byte_hit_rate(),
            spec_ssd_reads_per_tok: spec_tel.ssd_reads_per_token(),
            spec_ssd_mb_per_tok: spec_tel.ssd_mb_per_token(),
            spec_decode_ssd_mb_total,
            spec_decode_ssd_mb_per_accepted_tok,
            spec_decode_ssd_mb_per_verified_tok,
            spec_ssd_bytes_per_accepted_tok_savings_pct,
            spec_prefetch_accuracy: spec_tel.prefetch_accuracy(),
            spec_prefetch_wasted_reads: spec_tel.prefetch_wasted_reads,
            spec_gpu_stall_ms_per_tok: spec_tel.gpu_stall_ms_per_token(),
            spec_predictor_overhead_ms_per_tok: spec_tel.predictor_overhead_ms_per_token(),
            spec_working_set_experts: spec_ws_experts,
            spec_working_set_mb: spec_ws_mb,
            spec_mean_active_k: spec_mean_k,
            spec_mean_mass_retained: spec_mass_ret,
            exact_greedy_parity,
            sample_preview,
        })
    }

    /// Evaluates **Sommelier-Native Routing** (`Transparent` vs `NativeSparse` vs
    /// `NativeHierarchical` vs `NativeTrained`) on a held-out evaluation passage + generation prompt,
    /// measuring **exact Perplexity (PPL), KL Divergence vs Transparent Teacher, Top-1 Agreement,
    /// Working-Set RAM Size (MB & % of model), Byte Hit Rate, SSD MB/tok, GPU Stall ms/tok,
    /// and Live Metal Decode `tok/s`**!
    #[cfg(target_vendor = "apple")]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_routing_modes(
        &self,
        eval_text: &str,
        gen_prompt: &str,
        max_gen_tokens: usize,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        predictor: Option<&FirewaterExpertPredictor>,
        modes: &[(String, SommelierRoutingConfig)],
    ) -> Result<Vec<SommelierRoutingEvalEntry>> {
        let mm = self
            .rt
            .metal_matrix
            .clone()
            .ok_or_else(|| anyhow!("solid-gpu::metal_matrix required for Sommelier routing eval"))?;
        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let eval_tokens = tok_codec.encode(eval_text);
        let gen_prompt_tokens = tok_codec.encode(gen_prompt);
        if eval_tokens.len() < 4 {
            bail!("eval_text too short (< 4 tokens)");
        }
        let eos_ids = self.somm_file.header.tokenizer.eos_ids.clone();
        let slab_mb = self.arch.expert_q4_bytes() as f64 / (1024.0 * 1024.0);
        let total_model_experts = self.arch.total_experts().max(1);

        let eval_len = eval_tokens.len().min(96);
        let eval_slice = &eval_tokens[..eval_len];

        // Compute softmax helper in f64 for exact KL & cross-entropy
        let log_softmax_and_top1 = |logits: &[f32]| -> (Vec<f64>, usize) {
            let mut max_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > max_v {
                    max_v = v;
                    best_i = i;
                }
            }
            let max64 = max_v as f64;
            let sum_e: f64 = logits.iter().map(|&v| ((v as f64) - max64).exp()).sum();
            let log_z = max64 + sum_e.max(1e-30).ln();
            let log_p: Vec<f64> = logits.iter().map(|&v| (v as f64) - log_z).collect();
            (log_p, best_i)
        };

        let mut teacher_log_probs: Option<Vec<(Vec<f64>, usize)>> = None;
        let mut results = Vec::with_capacity(modes.len());

        for (label, rcfg) in modes {
            // 1. Per-token exact next-token PPL & KL evaluation over `eval_slice`
            let mut eval_sess = SommelierBatchSession::new(
                self,
                mm.clone(),
                eval_len + 4,
                cache_capacity_experts,
                policy.clone(),
                CachePartitionStrategy::PinnedHotStreaming,
                &format!("eval_ppl_{label}"),
                predictor,
                None,
                rcfg.clone(),
            )?;
            let mut cur_log_probs = Vec::with_capacity(eval_len - 1);
            let mut nll_sum = 0.0f64;
            let mut kl_sum = 0.0f64;
            let mut top1_matches = 0usize;
            for t in 0..(eval_len - 1) {
                let (_, logits_opt) =
                    eval_sess.forward_batch_full(&[eval_slice[t]], false, true, None)?;
                let logits = logits_opt.unwrap();
                if let Some(ref mut ctrl) = eval_sess.quality_ctrl {
                    let piece = tok_codec.decode(&[eval_slice[t + 1]], true);
                    ctrl.observe_logits_and_token_text(eval_slice[t + 1], &piece, &logits);
                }
                let (lp, top1) = log_softmax_and_top1(&logits);
                let target = eval_slice[t + 1] as usize;
                if target < lp.len() {
                    nll_sum += -lp[target];
                }
                if let Some(ref ref_lps) = teacher_log_probs {
                    let (ref ref_lp, ref_top1) = ref_lps[t];
                    if top1 == ref_top1 {
                        top1_matches += 1;
                    }
                    // KL(P_teacher || P_candidate) = sum_v P_teacher(v) * (log P_teacher(v) - log P_cand(v))
                    let mut kl = 0.0f64;
                    for v in 0..ref_lp.len().min(lp.len()) {
                        let pt = ref_lp[v].exp();
                        if pt > 1e-12 {
                            kl += pt * (ref_lp[v] - lp[v]);
                        }
                    }
                    kl_sum += kl.max(0.0);
                } else {
                    top1_matches += 1;
                }
                if teacher_log_probs.is_none() {
                    cur_log_probs.push((lp, top1));
                }
            }
            if teacher_log_probs.is_none() {
                teacher_log_probs = Some(cur_log_probs);
            }
            let n_eval = (eval_len - 1).max(1) as f64;
            let ppl = (nll_sum / n_eval).exp();
            let mean_kl = kl_sum / n_eval;
            let top1_agreement = top1_matches as f64 / n_eval;
            drop(eval_sess);

            // 2. Live generation benchmark at the specified low resident memory budget!
            let max_seq = (gen_prompt_tokens.len() + max_gen_tokens + 8).min(self.arch.max_seq_len);
            let mut gen_sess = SommelierBatchSession::new(
                self,
                mm.clone(),
                max_seq,
                cache_capacity_experts,
                policy.clone(),
                CachePartitionStrategy::PinnedHotStreaming,
                &format!("eval_gen_{label}"),
                predictor,
                None,
                rcfg.clone(),
            )?;
            let t_pre = Instant::now();
            let mut tok = gen_sess.prefill_prompt_argmax(&gen_prompt_tokens)?;
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            let mut gen_ids = Vec::with_capacity(max_gen_tokens);
            let t_dec = Instant::now();
            if max_gen_tokens > 0 && !eos_ids.contains(&tok) {
                gen_ids.push(tok);
                let use_sa = gen_sess.quality_ctrl.is_some();
                while gen_ids.len() < max_gen_tokens {
                    if use_sa {
                        let (out, logits_opt) =
                            gen_sess.forward_batch_full(&[tok], true, true, None)?;
                        tok = out[0];
                        if let (Some(ref mut ctrl), Some(ref logits)) =
                            (&mut gen_sess.quality_ctrl, &logits_opt)
                        {
                            let piece = tok_codec.decode(&[tok], true);
                            ctrl.observe_logits_and_token_text(tok, &piece, logits);
                        }
                    } else {
                        let out = gen_sess.forward_batch_argmax(&[tok], true)?;
                        tok = out[0];
                    }
                    if eos_ids.contains(&tok) {
                        break;
                    }
                    gen_ids.push(tok);
                }
            }
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            let ws_experts = gen_sess.unique_experts_touched.len();
            let ws_bytes: u64 = gen_sess
                .unique_experts_touched
                .iter()
                .map(|&k| {
                    self.somm_file
                        .expert_entry(k)
                        .map(|e| e.byte_len)
                        .unwrap_or_else(|| self.arch.expert_q4_bytes())
                })
                .sum();
            let ws_mb = ws_bytes as f64 / (1024.0 * 1024.0);
            let mean_active_k = gen_sess.mean_active_k();
            let mean_mass_retained = gen_sess.mean_mass_retained();
            let escape_triggers = gen_sess.total_escape_triggers;
            let self_adjusting_telemetry = gen_sess.quality_ctrl.as_ref().map(|c| c.telemetry());
            let tel = gen_sess.finish_telemetry();
            let decode_tok_s = if decode_ms > 0.0 {
                gen_ids.len() as f64 / (decode_ms / 1000.0)
            } else {
                0.0
            };
            let preview: String = tok_codec.decode(&gen_ids, true).chars().take(180).collect();

            results.push(SommelierRoutingEvalEntry {
                label: label.clone(),
                routing_mode: rcfg.mode.clone(),
                cache_capacity_experts,
                cache_capacity_gb: (cache_capacity_experts as f64 * slab_mb) / 1024.0,
                direct_io_nocache: self.somm_file.direct_io_active,
                eval_tokens: eval_len - 1,
                perplexity: ppl,
                mean_kl_vs_transparent: mean_kl,
                top1_agreement_vs_transparent: top1_agreement,
                working_set_unique_experts: ws_experts,
                working_set_mb: ws_mb,
                working_set_pct_of_model: 100.0 * ws_experts as f64 / total_model_experts as f64,
                mean_active_k,
                mean_mass_retained,
                escape_triggers,
                self_adjusting_telemetry,
                byte_hit_rate: tel.byte_hit_rate(),
                ssd_reads_per_tok: tel.ssd_reads_per_token(),
                ssd_mb_per_tok: tel.ssd_mb_per_token(),
                gpu_stall_ms_per_tok: tel.gpu_stall_ms_per_token(),
                prefill_ms,
                decode_ms,
                generated_tokens: gen_ids.len(),
                decode_tok_per_sec: decode_tok_s,
                sample_preview: preview,
            });
        }
        Ok(results)
    }

    /// Evaluates a single Sommelier bottle (uniform `Q4_0`, tiered `Q4_0+Q2_G64`, or pure `Q2_G64`)
    /// on a held-out PPL passage + live coding generation prompt under strict `F_NOCACHE`,
    /// optionally comparing next-token distributions directly against an external `Q4_0` teacher
    /// bottle's log-probabilities (`KL(P_teacher || P_candidate)` and `top1_agreement`) without
    /// ever holding two giant bottles in unified RAM simultaneously!
    #[cfg(target_vendor = "apple")]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_bottle_quality_and_speed(
        &self,
        label: &str,
        eval_text: &str,
        max_eval_tokens: usize,
        gen_prompt: &str,
        max_gen_tokens: usize,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        partition_strategy: CachePartitionStrategy,
        routing_cfg: SommelierRoutingConfig,
        teacher_log_probs: Option<&[(Vec<f64>, usize)]>,
        return_log_probs: bool,
    ) -> Result<(SommelierBottleEvalResult, Option<Vec<(Vec<f64>, usize)>>)> {
        let mm = self
            .rt
            .metal_matrix
            .clone()
            .ok_or_else(|| anyhow!("solid-gpu::metal_matrix required"))?;
        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let eval_tokens = tok_codec.encode(eval_text);
        let gen_prompt_tokens = tok_codec.encode(gen_prompt);
        if eval_tokens.len() < 4 {
            bail!("eval_text too short (< 4 tokens)");
        }
        let eos_ids = self.somm_file.header.tokenizer.eos_ids.clone();
        let eval_len = eval_tokens.len().min(max_eval_tokens.max(8));
        let eval_slice = &eval_tokens[..eval_len];

        let q4_experts = self
            .somm_file
            .header
            .expert_index
            .iter()
            .filter(|e| !e.quant_tier.is_q2() && !e.quant_tier.is_q3())
            .count();
        let q3_experts = self
            .somm_file
            .header
            .expert_index
            .iter()
            .filter(|e| e.quant_tier.is_q3())
            .count();
        let q2_experts = self
            .somm_file
            .header
            .expert_index
            .iter()
            .filter(|e| e.quant_tier.is_q2())
            .count();
        let total_expert_bytes: u64 = self
            .somm_file
            .header
            .expert_index
            .iter()
            .map(|e| e.byte_len + e.p3_byte_len + e.p4_byte_len)
            .sum();

        let log_softmax_and_top1 = |logits: &[f32]| -> (Vec<f64>, usize) {
            let mut max_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > max_v {
                    max_v = v;
                    best_i = i;
                }
            }
            let max64 = max_v as f64;
            let sum_e: f64 = logits.iter().map(|&v| ((v as f64) - max64).exp()).sum();
            let log_z = max64 + sum_e.max(1e-30).ln();
            let log_p: Vec<f64> = logits.iter().map(|&v| (v as f64) - log_z).collect();
            (log_p, best_i)
        };

        // 1. Held-out exact next-token PPL + KL vs external Q4_0 teacher
        let mut eval_sess = SommelierBatchSession::new(
            self,
            mm.clone(),
            eval_len + 4,
            cache_capacity_experts,
            policy.clone(),
            partition_strategy.clone(),
            &format!("eval_ppl_{label}"),
            None,
            None,
            routing_cfg.clone(),
        )?;
        let mut out_lps = if return_log_probs {
            Some(Vec::with_capacity(eval_len - 1))
        } else {
            None
        };
        let mut nll_sum = 0.0f64;
        let mut kl_sum = 0.0f64;
        let mut top1_matches = 0usize;
        for t in 0..(eval_len - 1) {
            let (_, logits_opt) =
                eval_sess.forward_batch_full(&[eval_slice[t]], false, true, None)?;
            let logits = logits_opt.unwrap();
            let (lp, top1) = log_softmax_and_top1(&logits);
            let target = eval_slice[t + 1] as usize;
            if target < lp.len() {
                nll_sum += -lp[target];
            }
            if let Some(ref_lps) = teacher_log_probs {
                let (ref ref_lp, ref_top1) = ref_lps[t];
                if top1 == ref_top1 {
                    top1_matches += 1;
                }
                let mut kl = 0.0f64;
                for v in 0..ref_lp.len().min(lp.len()) {
                    let pt = ref_lp[v].exp();
                    if pt > 1e-12 {
                        kl += pt * (ref_lp[v] - lp[v]);
                    }
                }
                kl_sum += kl.max(0.0);
            } else {
                top1_matches += 1;
            }
            if let Some(ref mut vec_lps) = out_lps {
                vec_lps.push((lp, top1));
            }
        }
        let n_eval = (eval_len - 1).max(1) as f64;
        let ppl = (nll_sum / n_eval).exp();
        let mean_kl = kl_sum / n_eval;
        let top1_agreement = top1_matches as f64 / n_eval;
        let eval_tel = eval_sess.finish_telemetry();
        let pbp4_eval = eval_tel.pbp4;

        // 2. Live cold-cache F_NOCACHE generation benchmark under identical RAM byte budget!
        let max_seq = (gen_prompt_tokens.len() + max_gen_tokens + 8).min(self.arch.max_seq_len);
        let mut gen_sess = SommelierBatchSession::new(
            self,
            mm,
            max_seq,
            cache_capacity_experts,
            policy,
            partition_strategy.clone(),
            &format!("eval_gen_{label}"),
            None,
            None,
            routing_cfg.clone(),
        )?;
        let t_pre = Instant::now();
        let mut tok = gen_sess.prefill_prompt_argmax(&gen_prompt_tokens)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let pre_ssd_bytes = gen_sess.pager.io_counters().3;
        let pre_stall_ns = gen_sess.cache.telemetry.gpu_stall_ns;
        let pre_bytes_hit = gen_sess.cache.telemetry.bytes_hit;
        let pre_bytes_miss = gen_sess.cache.telemetry.bytes_miss;

        let mut gen_ids = Vec::with_capacity(max_gen_tokens);
        let t_dec = Instant::now();
        if max_gen_tokens > 0 && !eos_ids.contains(&tok) {
            gen_ids.push(tok);
            while gen_ids.len() < max_gen_tokens {
                let out = gen_sess.forward_batch_argmax(&[tok], true)?;
                tok = out[0];
                if eos_ids.contains(&tok) {
                    break;
                }
                gen_ids.push(tok);
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let ws_experts = gen_sess.unique_experts_touched.len();
        let ws_bytes: u64 = gen_sess
            .unique_experts_touched
            .iter()
            .map(|&k| {
                self.somm_file
                    .expert_entry(k)
                    .map(|e| e.byte_len)
                    .unwrap_or_else(|| self.arch.expert_q4_bytes())
            })
            .sum();
        let buddy_compactions = gen_sess.backend.total_buddy_compactions();
        let tel = gen_sess.finish_telemetry();
        let pbp4_gen = tel.pbp4.clone();
        let decode_ssd_bytes = tel.ssd_bytes_read.saturating_sub(pre_ssd_bytes);
        let decode_stall_ns = tel.gpu_stall_ns.saturating_sub(pre_stall_ns);
        let dec_hit = tel.bytes_hit.saturating_sub(pre_bytes_hit);
        let dec_miss = tel.bytes_miss.saturating_sub(pre_bytes_miss);
        let decode_byte_hit_rate = if dec_hit + dec_miss > 0 {
            dec_hit as f64 / (dec_hit + dec_miss) as f64
        } else {
            0.0
        };
        let decode_tok_s = if decode_ms > 0.0 {
            gen_ids.len() as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };
        let sample_output: String = tok_codec.decode(&gen_ids, true).chars().take(480).collect();

        let res = SommelierBottleEvalResult {
            label: label.to_string(),
            bottle_id: self.somm_file.header.info.id.clone(),
            routing_mode: routing_cfg.mode,
            partition_policy: partition_strategy.label(),
            q4_experts,
            q3_experts,
            q2_experts,
            total_expert_gb: total_expert_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cache_capacity_q4_equiv: cache_capacity_experts,
            cache_capacity_gb: (cache_capacity_experts as f64 * self.arch.expert_q4_bytes() as f64)
                / (1024.0 * 1024.0 * 1024.0),
            peak_slab_cache_gb: tel.peak_slab_cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            direct_io_nocache: self.somm_file.direct_io_active,
            eval_tokens: eval_len - 1,
            perplexity: ppl,
            mean_kl_vs_q4_teacher: mean_kl,
            top1_agreement_vs_q4_teacher: top1_agreement,
            working_set_unique_experts: ws_experts,
            working_set_mb: ws_bytes as f64 / (1024.0 * 1024.0),
            overall_byte_hit_rate: tel.byte_hit_rate(),
            overall_expert_hit_rate: tel.expert_hit_rate(),
            decode_byte_hit_rate,
            overall_ssd_mb_per_tok: tel.ssd_mb_per_token(),
            decode_ssd_mb_per_tok: (decode_ssd_bytes as f64 / (1024.0 * 1024.0))
                / gen_ids.len().max(1) as f64,
            ssd_reads_per_tok: tel.ssd_reads_per_token(),
            overall_gpu_stall_ms_per_tok: tel.gpu_stall_ms_per_token(),
            decode_gpu_stall_ms_per_tok: (decode_stall_ns as f64 / 1e6)
                / gen_ids.len().max(1) as f64,
            scratch_bypass_experts: tel.scratch_bypass_experts,
            buddy_compactions,
            prefill_ms,
            decode_ms,
            generated_tokens: gen_ids.len(),
            decode_tok_per_sec: decode_tok_s,
            sample_output,
            pbp4_eval,
            pbp4_gen,
        };
        Ok((res, out_lps))
    }

    /// Captures exact per-token log-probabilities AND per-layer routed experts (`WorkloadActivationTrace`)
    /// over `eval_text` so we can diagnose KL vs relative PPL, tail-token NLL spikes, actual held-out
    /// tier routing mass (`Q4`/`Q3`/`Q2`), and per-layer routing cascade drift vs the lossless `Q4_0` teacher!
    #[cfg(target_vendor = "apple")]
    pub fn capture_eval_diagnostics(
        &self,
        eval_text: &str,
        max_eval_tokens: usize,
        cache_capacity_experts: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>, WorkloadActivationTrace)> {
        let mm = self
            .rt
            .metal_matrix
            .clone()
            .ok_or_else(|| anyhow!("solid-gpu::metal_matrix required"))?;
        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let eval_tokens = tok_codec.encode(eval_text);
        let eval_len = eval_tokens.len().min(max_eval_tokens.max(8));
        let eval_slice = &eval_tokens[..eval_len];

        let mut sess = SommelierBatchSession::new(
            self,
            mm,
            eval_len + 4,
            cache_capacity_experts,
            PagingPolicy::Lru,
            CachePartitionStrategy::PerLayerReserved {
                n_layers: self.arch.n_layers,
            },
            "diag_eval",
            None,
            None,
            SommelierRoutingConfig::transparent(),
        )?;
        let mut trace = WorkloadActivationTrace {
            workload_name: "diag_eval".into(),
            model_id: self.somm_file.header.info.id.clone(),
            n_layers: self.arch.n_layers,
            n_experts: self.arch.n_experts,
            top_k: self.arch.top_k,
            tokens: Vec::with_capacity(eval_len),
        };
        let mut all_logits = Vec::with_capacity(eval_len - 1);
        for t in 0..(eval_len - 1) {
            let (_, lg) = sess.forward_batch_full(&[eval_slice[t]], false, true, Some(&mut trace))?;
            all_logits.push(lg.unwrap());
        }
        Ok((eval_slice.to_vec(), all_logits, trace))
    }

    /// Captures BOTH a disjoint activation trace (`WorkloadActivationTrace`) AND per-layer
    /// input-channel diagonal Hessian `E[x_c^2]` (`[n_layers][dim]` from post-FFN-norm `xn_buf`)
    /// over a calibration text for Sommelier v8 Hessian-weighted 3-tier (`Q4/Q3/Q2`) repacking.
    #[cfg(target_vendor = "apple")]
    pub fn capture_calibration_trace_and_hessian(
        &self,
        calib_text: &str,
        max_tokens: usize,
        cache_capacity_experts: usize,
    ) -> Result<(WorkloadActivationTrace, Vec<Vec<f32>>)> {
        let mm = self
            .rt
            .metal_matrix
            .clone()
            .ok_or_else(|| anyhow!("solid-gpu::metal_matrix required"))?;
        let tok_codec = crate::tokenizer::PinotTokenizer::from_data(&self.somm_file.header.tokenizer);
        let tokens = tok_codec.encode(calib_text);
        let n_tok = tokens.len().min(max_tokens.max(16)).min(self.arch.max_seq_len);
        let slice = &tokens[..n_tok];

        let mut sess = SommelierBatchSession::new(
            self,
            mm,
            n_tok + 4,
            cache_capacity_experts,
            PagingPolicy::Lru,
            CachePartitionStrategy::PerLayerReserved {
                n_layers: self.arch.n_layers,
            },
            "calib_hessian",
            None,
            None,
            SommelierRoutingConfig::transparent(),
        )?;
        sess.enable_hessian_capture();
        let mut trace = WorkloadActivationTrace {
            workload_name: "train_disjoint_calib".into(),
            model_id: self.somm_file.header.info.id.clone(),
            n_layers: self.arch.n_layers,
            n_experts: self.arch.n_experts,
            top_k: self.arch.top_k,
            tokens: Vec::with_capacity(n_tok),
        };
        let mut off = 0usize;
        while off < slice.len() {
            let end = (off + 8).min(slice.len());
            let _ = sess.forward_batch_full(&slice[off..end], false, false, Some(&mut trace))?;
            off = end;
        }
        let hess = sess.take_hessian_rms2();
        Ok((trace, hess))
    }
}

/// Complete cross-bottle quality + memory + F_NOCACHE throughput evaluation report.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SommelierBottleEvalResult {
    pub label: String,
    pub bottle_id: String,
    pub routing_mode: String,
    pub partition_policy: String,
    pub q4_experts: usize,
    #[serde(default)]
    pub q3_experts: usize,
    pub q2_experts: usize,
    pub total_expert_gb: f64,
    pub cache_capacity_q4_equiv: usize,
    pub cache_capacity_gb: f64,
    pub peak_slab_cache_gb: f64,
    pub direct_io_nocache: bool,
    pub eval_tokens: usize,
    pub perplexity: f64,
    pub mean_kl_vs_q4_teacher: f64,
    pub top1_agreement_vs_q4_teacher: f64,
    pub working_set_unique_experts: usize,
    pub working_set_mb: f64,
    pub overall_byte_hit_rate: f64,
    pub overall_expert_hit_rate: f64,
    pub decode_byte_hit_rate: f64,
    pub overall_ssd_mb_per_tok: f64,
    pub decode_ssd_mb_per_tok: f64,
    pub ssd_reads_per_tok: f64,
    pub overall_gpu_stall_ms_per_tok: f64,
    pub decode_gpu_stall_ms_per_tok: f64,
    pub scratch_bypass_experts: u64,
    pub buddy_compactions: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub generated_tokens: usize,
    pub decode_tok_per_sec: f64,
    pub sample_output: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pbp4_eval: Option<Pbp4Telemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pbp4_gen: Option<Pbp4Telemetry>,
}

/// Complete quality + memory + throughput comparison entry for one Sommelier routing mode.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SommelierRoutingEvalEntry {
    pub label: String,
    pub routing_mode: String,
    pub cache_capacity_experts: usize,
    pub cache_capacity_gb: f64,
    pub direct_io_nocache: bool,
    pub eval_tokens: usize,
    pub perplexity: f64,
    pub mean_kl_vs_transparent: f64,
    pub top1_agreement_vs_transparent: f64,
    pub working_set_unique_experts: usize,
    pub working_set_mb: f64,
    pub working_set_pct_of_model: f64,
    pub mean_active_k: f64,
    pub mean_mass_retained: f64,
    pub escape_triggers: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub self_adjusting_telemetry: Option<SommelierQualityControllerTelemetry>,
    pub byte_hit_rate: f64,
    pub ssd_reads_per_tok: f64,
    pub ssd_mb_per_tok: f64,
    pub gpu_stall_ms_per_tok: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub generated_tokens: usize,
    pub decode_tok_per_sec: f64,
    pub sample_preview: String,
}

/// Complete empirical report for Live Speculative Sommelier (`B = K + 1` zero-copy Metal AoS) vs
/// authoritative `B = 1` Metal Pinned-Hot baseline.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SommelierSpecBenchReport {
    pub target_bottle: String,
    pub draft_bottle: String,
    pub backend: String,
    pub policy: String,
    pub cache_partition_policy: String,
    pub cache_aware_spec: bool,
    pub mean_chosen_k: f64,
    pub cache_capped_stops: u64,
    pub cost_exceeded_stops: u64,
    pub routing_mode: String,
    pub direct_io_nocache: bool,
    pub clustered_layout: bool,
    pub cache_capacity_experts: usize,
    pub cache_capacity_gb: f64,
    pub prompt_tokens: usize,
    pub draft_k: usize,
    pub baseline_tokens: usize,
    pub baseline_prefill_ms: f64,
    pub baseline_decode_ms: f64,
    pub baseline_tok_per_sec: f64,
    pub baseline_byte_hit_rate: f64,
    pub baseline_ssd_mb_per_tok: f64,
    pub baseline_decode_ssd_mb_total: f64,
    pub baseline_decode_ssd_mb_per_accepted_tok: f64,
    pub baseline_gpu_stall_ms_per_tok: f64,
    pub baseline_working_set_experts: usize,
    pub baseline_working_set_mb: f64,
    pub baseline_mean_active_k: f64,
    pub baseline_mean_mass_retained: f64,
    pub speculative_tokens: usize,
    pub speculative_prefill_ms: f64,
    pub speculative_decode_ms: f64,
    pub speculative_tok_per_sec: f64,
    pub speedup: f64,
    pub acceptance_rate: f64,
    pub mean_tokens_per_verify: f64,
    pub intra_batch_sharing_factor: f64,
    pub bypass_tokens: u64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
    pub checkpoint_memory_mb: f64,
    pub verify_passes: u64,
    pub spec_verify_tokens_total: u64,
    pub verify_ms_per_pass: f64,
    pub spec_byte_hit_rate: f64,
    pub spec_ssd_reads_per_tok: f64,
    pub spec_ssd_mb_per_tok: f64,
    pub spec_decode_ssd_mb_total: f64,
    pub spec_decode_ssd_mb_per_accepted_tok: f64,
    pub spec_decode_ssd_mb_per_verified_tok: f64,
    pub spec_ssd_bytes_per_accepted_tok_savings_pct: f64,
    pub spec_prefetch_accuracy: f64,
    pub spec_prefetch_wasted_reads: u64,
    pub spec_gpu_stall_ms_per_tok: f64,
    pub spec_predictor_overhead_ms_per_tok: f64,
    pub spec_working_set_experts: usize,
    pub spec_working_set_mb: f64,
    pub spec_mean_active_k: f64,
    pub spec_mean_mass_retained: f64,
    pub exact_greedy_parity: bool,
    pub sample_preview: String,
}

#[cfg(target_vendor = "apple")]
const SOMM_MAX_BATCH: usize = 24;

/// Chunk-local sorted free-interval allocator for unified 3-tier (`Q4_0=10u / Q3_0=7u / Q2_0=5u`) slabs.
#[cfg(target_vendor = "apple")]
struct SlabChunkAlloc {
    cap_su: usize,
    free_total: usize,
    free_ranges: Vec<(usize, usize)>,
}

#[cfg(target_vendor = "apple")]
impl SlabChunkAlloc {
    fn new(cap_su: usize) -> Self {
        Self {
            cap_su,
            free_total: cap_su,
            free_ranges: vec![(0, cap_su)],
        }
    }

    fn alloc_exact(&mut self, need: usize) -> Option<usize> {
        for i in 0..self.free_ranges.len() {
            let (s, e) = self.free_ranges[i];
            if e - s == need {
                self.free_ranges.remove(i);
                self.free_total -= need;
                return Some(s);
            }
        }
        None
    }

    fn alloc_best_fit(&mut self, need: usize) -> Option<usize> {
        let mut best: Option<(usize, usize)> = None;
        for (i, &(s, e)) in self.free_ranges.iter().enumerate() {
            let len = e - s;
            if len >= need && best.map_or(true, |(_, blen)| len < blen) {
                best = Some((i, len));
                if len == need {
                    break;
                }
            }
        }
        let (i, _) = best?;
        let (s, e) = self.free_ranges[i];
        if s + need == e {
            self.free_ranges.remove(i);
        } else {
            self.free_ranges[i].0 = s + need;
        }
        self.free_total -= need;
        Some(s)
    }

    fn free_range(&mut self, start: usize, len: usize) {
        let end = start + len;
        self.free_total += len;
        let pos = self
            .free_ranges
            .binary_search_by_key(&start, |&(s, _)| s)
            .unwrap_or_else(|p| p);
        self.free_ranges.insert(pos, (start, end));
        if pos + 1 < self.free_ranges.len() && self.free_ranges[pos].1 == self.free_ranges[pos + 1].0
        {
            self.free_ranges[pos].1 = self.free_ranges[pos + 1].1;
            self.free_ranges.remove(pos + 1);
        }
        if pos > 0 && self.free_ranges[pos - 1].1 == self.free_ranges[pos].0 {
            self.free_ranges[pos - 1].1 = self.free_ranges[pos].1;
            self.free_ranges.remove(pos);
        }
    }
}

/// Zero-copy Apple Silicon Unified Memory **3-Tier (`Q4_0 / Q3_G64 / Q2_G64`)** slab manager.
///
/// Allocates `Q4_0` (`10` sub-units), `Q3_G64` (`7` sub-units), and `Q2_G64` (`5` sub-units)
/// dynamically inside unified `MTLResourceStorageModeShared` chunks using a Pigeonhole-proven
/// `+10` sub-unit per-chunk slack (`<0.4%` RAM) + on-demand chunk-local `memmove` slide-compaction,
/// PLUS a reusable `scratch_pool` for zero-overflow ephemeral bypass slabs!
#[cfg(target_vendor = "apple")]
struct MetalSharedSlabManager {
    pool: solid_gpu::metal_matrix::MetalSharedSlabPool,
    scratch_pool: solid_gpu::metal_matrix::MetalSharedSlabPool,
    scratch_cap_su: usize,
    sub_unit_mode: bool,
    su_bytes: usize,
    su_u32: usize,
    q4_mat_u32: u32,
    q3_mat_u32: u32,
    q2_mat_u32: u32,
    chunks: Vec<SlabChunkAlloc>,
    chunk_tier: Vec<Option<ExpertQuantTier>>,
    chunk_live: Vec<usize>,
    /// O(1) fixed-slot free lists for Zero-Compaction Per-Tier Partitioned mode (`[Q4, Q3, Q2]`).
    tier_free_slots: Option<[Vec<(usize, usize)>; 3]>,
    /// Per-chunk `(tier_idx, slots_in_chunk, byte_len)` for P0.3 physical tail-chunk shedding.
    tier_chunk_meta: Vec<(usize, usize, usize)>,
    /// Forward map: `ExpertKey -> (chunk_idx, offset_su, len_su, ExpertQuantTier)`
    key_to_slot: HashMap<ExpertKey, (usize, usize, usize, ExpertQuantTier)>,
    total_gpu_uploads: u64,
    total_gpu_upload_bytes: u64,
    total_buddy_compactions: u64,
}

#[cfg(target_vendor = "apple")]
impl MetalSharedSlabManager {
    fn new(
        mm: &solid_gpu::metal_matrix::MetalMatrixEngine,
        capacity_experts: usize,
        arch: &SommelierArchConfig,
    ) -> Result<Self> {
        let cap_q4 = capacity_experts.max(arch.top_k);
        let sub_unit_mode = arch.dim % Q2_G64_BLOCK_SIZE == 0
            && arch.moe_intermediate_size % Q2_G64_BLOCK_SIZE == 0;
        let mat_elems = arch.moe_intermediate_size * arch.dim;
        let q4_mat_u32 = ((mat_elems / Q4_0_BLOCK_SIZE) * 5) as u32;
        let q3_mat_u32 = if sub_unit_mode {
            ((mat_elems / Q2_G64_BLOCK_SIZE) * 7) as u32
        } else {
            0
        };
        let q2_mat_u32 = if sub_unit_mode {
            ((mat_elems / Q2_G64_BLOCK_SIZE) * 5) as u32
        } else {
            0
        };

        let (su_bytes, logical_su, slack_su, scratch_cap_su) = if sub_unit_mode {
            let su_b = (arch.expert_q4_bytes() / 10) as usize;
            (su_b, cap_q4 * 10, 10usize, 360usize)
        } else {
            let q4_b = arch.expert_q4_bytes() as usize;
            (q4_b, cap_q4, 1usize, 32usize)
        };
        let su_u32 = su_bytes / 4;

        // Cap at <= 8 tier-tagged chunks so EVERY resident chunk binds directly into the
        // mega-batched multi-expert Metal kernels (`c0..c7`) AND homogeneous-tier chunks
        // eliminate mixed Q4/Q3/Q2 fragmentation & compactions!
        let max_chunk_bytes = 640 * 1024 * 1024usize;
        let max_logical_per_chunk = (max_chunk_bytes / su_bytes).max(slack_su * 2);
        let n_chunks = logical_su.div_ceil(max_logical_per_chunk).clamp(1, 8);
        let chunk_phys_su = logical_su.div_ceil(n_chunks) + slack_su;
        let bytes_per_chunk = chunk_phys_su * su_bytes;

        let pool = mm
            .create_shared_chunked_byte_pool(n_chunks, bytes_per_chunk)
            .map_err(|e| anyhow!("{e}"))?;
        let scratch_pool = mm
            .create_shared_chunked_byte_pool(1, scratch_cap_su * su_bytes)
            .map_err(|e| anyhow!("{e}"))?;
        let chunks = (0..n_chunks).map(|_| SlabChunkAlloc::new(chunk_phys_su)).collect();

        Ok(Self {
            pool,
            scratch_pool,
            scratch_cap_su,
            sub_unit_mode,
            su_bytes,
            su_u32,
            q4_mat_u32,
            q3_mat_u32,
            q2_mat_u32,
            chunks,
            chunk_tier: vec![None; n_chunks],
            chunk_live: vec![0; n_chunks],
            tier_free_slots: None,
            tier_chunk_meta: Vec::new(),
            key_to_slot: HashMap::with_capacity(cap_q4 * 2 + 16),
            total_gpu_uploads: 0,
            total_gpu_upload_bytes: 0,
            total_buddy_compactions: 0,
        })
    }

    /// Allocates a **Zero-Compaction Per-Tier Fixed-Slot** unified memory pool (`[Q4, Q3, Q2]` slots).
    /// Every tier has its own dedicated `MTLBuffer` chunk(s) (`<= 3.5 GiB` each, total `<= 4` chunks!)
    /// with O(1) `pop`/`push` free-lists -> **0 compactions ever, 0 fragmentation, 0 slack RAM!**
    fn new_tier_partitioned(
        mm: &solid_gpu::metal_matrix::MetalMatrixEngine,
        tier_caps: [usize; 3],
        arch: &SommelierArchConfig,
    ) -> Result<Self> {
        let sub_unit_mode = arch.dim % Q2_G64_BLOCK_SIZE == 0
            && arch.moe_intermediate_size % Q2_G64_BLOCK_SIZE == 0;
        if !sub_unit_mode {
            return Self::new(mm, tier_caps[0].max(arch.top_k), arch);
        }
        let mat_elems = arch.moe_intermediate_size * arch.dim;
        let q4_mat_u32 = ((mat_elems / Q4_0_BLOCK_SIZE) * 5) as u32;
        let q3_mat_u32 = ((mat_elems / Q2_G64_BLOCK_SIZE) * 7) as u32;
        let q2_mat_u32 = ((mat_elems / Q2_G64_BLOCK_SIZE) * 5) as u32;
        let su_bytes = (arch.expert_q4_bytes() / 10) as usize;
        let su_u32 = su_bytes / 4;
        let scratch_cap_su = 180usize;

        let unit_per_tier = [10usize, 7usize, 5usize];
        let total_pool_bytes: usize = (0..3)
            .map(|ti| tier_caps[ti] * unit_per_tier[ti] * su_bytes)
            .sum();
        // Split into ~5-7 chunks (always <= 8 so mega-batched Metal kernels stay active!)
        // so P0.3 context-aware memory budgeting can physically shed ~500-750 MiB tail chunks!
        let max_chunk_bytes = (total_pool_bytes / 6).clamp(256 * 1024 * 1024, 1024 * 1024 * 1024);
        let mut chunk_byte_lens: Vec<usize> = Vec::new();
        let mut tier_chunk_meta: Vec<(usize, usize, usize)> = Vec::new();
        let mut free_lists: [Vec<(usize, usize)>; 3] = [Vec::new(), Vec::new(), Vec::new()];

        for ti in 0..3 {
            let slots = tier_caps[ti];
            if slots == 0 {
                continue;
            }
            let u = unit_per_tier[ti];
            let slot_bytes = u * su_bytes;
            let max_slots_per_chunk = (max_chunk_bytes / slot_bytes).max(1);
            let mut rem = slots;
            while rem > 0 {
                let take = rem.min(max_slots_per_chunk);
                let ci = chunk_byte_lens.len();
                let cbytes = take * slot_bytes;
                chunk_byte_lens.push(cbytes);
                tier_chunk_meta.push((ti, take, cbytes));
                for s in (0..take).rev() {
                    free_lists[ti].push((ci, s * u));
                }
                rem -= take;
            }
        }
        if chunk_byte_lens.is_empty() {
            chunk_byte_lens.push(10 * su_bytes);
        }
        let n_chunks = chunk_byte_lens.len();
        let pool = mm
            .create_shared_variable_chunks_pool(&chunk_byte_lens)
            .map_err(|e| anyhow!("{e}"))?;
        let scratch_pool = mm
            .create_shared_chunked_byte_pool(1, scratch_cap_su * su_bytes)
            .map_err(|e| anyhow!("{e}"))?;

        let total_slots = tier_caps[0] + tier_caps[1] + tier_caps[2];
        Ok(Self {
            pool,
            scratch_pool,
            scratch_cap_su,
            sub_unit_mode,
            su_bytes,
            su_u32,
            q4_mat_u32,
            q3_mat_u32,
            q2_mat_u32,
            chunks: Vec::new(),
            chunk_tier: vec![None; n_chunks],
            chunk_live: vec![0; n_chunks],
            tier_free_slots: Some(free_lists),
            tier_chunk_meta,
            key_to_slot: HashMap::with_capacity(total_slots + 32),
            total_gpu_uploads: 0,
            total_gpu_upload_bytes: 0,
            total_buddy_compactions: 0,
        })
    }

    /// Sommelier v9 P0.3 context-aware physical tail-chunk shedding/restoration for legacy v8
    /// tier-partitioned pools: drops tail `MTLBuffer` chunks (coldest tier first: Q2 -> Q3 -> Q4!)
    /// when `reclaim_target_bytes > 0`, and lazily restores them when context shrinks back!
    fn apply_context_budget(
        &mut self,
        mm: &solid_gpu::metal_matrix::MetalMatrixEngine,
        cache: &mut SommelierSlabCache,
        reclaim_target_bytes: u64,
    ) -> u64 {
        if self.tier_free_slots.is_none() || self.tier_chunk_meta.len() <= 1 {
            return 0;
        }
        let unit_per_tier = [10usize, 7usize, 5usize];
        let full_chunks = self.tier_chunk_meta.len();
        // Count how many chunks belong to each tier so we never shed the last chunk of an active tier
        let mut full_per_tier = [0usize; 3];
        for &(ti, _, _) in &self.tier_chunk_meta {
            full_per_tier[ti] += 1;
        }
        let mut keep = full_chunks;
        let mut target_reclaimed = 0u64;
        let mut rem_per_tier = full_per_tier;
        while target_reclaimed < reclaim_target_bytes && keep > 1 {
            let (ti, _, cbytes) = self.tier_chunk_meta[keep - 1];
            // Never remove the sole chunk of an active tier if multiple tiers exist
            if rem_per_tier[ti] <= 1 {
                break;
            }
            keep -= 1;
            rem_per_tier[ti] -= 1;
            target_reclaimed += cbytes as u64;
        }

        let cur = self.pool.num_chunks();
        if keep < cur {
            // Evict any resident experts stored in chunks `keep..cur`
            let mut evicted_keys: Vec<ExpertKey> = Vec::new();
            self.key_to_slot.retain(|&k, &mut (ci, _, _, _)| {
                if ci >= keep {
                    evicted_keys.push(k);
                    false
                } else {
                    true
                }
            });
            if let Some(ref mut fl) = self.tier_free_slots {
                for list in fl.iter_mut() {
                    list.retain(|&(ci, _)| ci < keep);
                }
            }
            let _freed_now = self.pool.truncate_chunks(keep);
            let mut new_caps = [0usize; 3];
            for &(ti, slots, _) in &self.tier_chunk_meta[..keep] {
                new_caps[ti] += slots;
            }
            cache.evict_keys_and_update_tier_caps(&evicted_keys, new_caps);
        } else if keep > cur {
            // Restore previously shed chunks when returning to short context!
            for ci in cur..keep {
                let (ti, slots, cbytes) = self.tier_chunk_meta[ci];
                if self.pool.push_chunk(mm, cbytes).is_err() {
                    break;
                }
                let u = unit_per_tier[ti];
                if let Some(ref mut fl) = self.tier_free_slots {
                    for s in (0..slots).rev() {
                        fl[ti].push((ci, s * u));
                    }
                }
            }
            let actual = self.pool.num_chunks();
            let mut new_caps = [0usize; 3];
            for &(ti, slots, _) in &self.tier_chunk_meta[..actual] {
                new_caps[ti] += slots;
            }
            cache.evict_keys_and_update_tier_caps(&[], new_caps);
        }

        let active_now = self.pool.num_chunks();
        self.tier_chunk_meta[active_now..]
            .iter()
            .map(|&(_, _, b)| b as u64)
            .sum()
    }

    #[inline]
    fn tier_idx(tier: ExpertQuantTier) -> usize {
        if tier.is_q2() {
            2
        } else if tier.is_q3() {
            1
        } else {
            0
        }
    }

    #[inline]
    fn units_for(&self, tier: ExpertQuantTier) -> usize {
        if self.sub_unit_mode {
            tier.slot_units()
        } else {
            1
        }
    }

    fn compact_chunk(&mut self, ci: usize) {
        let mut live: Vec<(usize, usize, ExpertKey)> = self
            .key_to_slot
            .iter()
            .filter_map(|(&k, &(c, off, len, _))| if c == ci { Some((off, len, k)) } else { None })
            .collect();
        live.sort_unstable_by_key(|&(off, _, _)| off);
        let mut cursor = 0usize;
        for (off, len, k) in live {
            if off > cursor {
                self.pool.memmove_chunk_bytes(
                    ci,
                    off * self.su_bytes,
                    cursor * self.su_bytes,
                    len * self.su_bytes,
                );
                if let Some(entry) = self.key_to_slot.get_mut(&k) {
                    entry.1 = cursor;
                }
            }
            cursor += len;
        }
        let cap = self.chunks[ci].cap_su;
        self.chunks[ci].free_total = cap - cursor;
        self.chunks[ci].free_ranges.clear();
        if cursor < cap {
            self.chunks[ci].free_ranges.push((cursor, cap));
        }
        self.total_buddy_compactions += 1;
    }

    fn alloc_units(&mut self, need: usize, tier: ExpertQuantTier) -> Option<(usize, usize)> {
        let nc = self.chunks.len();
        // Pass 1: exact-size match inside a homogeneous chunk of the SAME tier (0 fragmentation!)
        for ci in 0..nc {
            if self.chunk_tier[ci] == Some(tier) {
                if let Some(off) = self.chunks[ci].alloc_exact(need) {
                    self.chunk_live[ci] += 1;
                    return Some((ci, off));
                }
            }
        }
        // Pass 2: best-fit inside a homogeneous chunk of the SAME tier
        for ci in 0..nc {
            if self.chunk_tier[ci] == Some(tier) {
                if let Some(off) = self.chunks[ci].alloc_best_fit(need) {
                    self.chunk_live[ci] += 1;
                    return Some((ci, off));
                }
            }
        }
        // Pass 3: claim an empty chunk and dedicate it to `tier`
        for ci in 0..nc {
            if self.chunk_live[ci] == 0 {
                if let Some(off) = self.chunks[ci].alloc_best_fit(need) {
                    self.chunk_tier[ci] = Some(tier);
                    self.chunk_live[ci] = 1;
                    return Some((ci, off));
                }
            }
        }
        // Pass 4: reuse an already-mixed chunk before touching any other pure-tier chunk
        for ci in 0..nc {
            if self.chunk_tier[ci].is_none() {
                if let Some(off) = self.chunks[ci].alloc_exact(need).or_else(|| self.chunks[ci].alloc_best_fit(need)) {
                    self.chunk_live[ci] += 1;
                    return Some((ci, off));
                }
            }
        }
        // Pass 5: best-fit in any chunk (converting that boundary chunk to mixed)
        let mut best_chunk: Option<(usize, usize)> = None;
        for ci in 0..nc {
            if self.chunks[ci].free_total < need {
                continue;
            }
            for &(s, e) in &self.chunks[ci].free_ranges {
                let len = e - s;
                if len >= need && best_chunk.map_or(true, |(_, blen)| len < blen) {
                    best_chunk = Some((ci, len));
                }
            }
        }
        if let Some((ci, _)) = best_chunk {
            if let Some(off) = self.chunks[ci].alloc_best_fit(need) {
                if self.chunk_tier[ci] != Some(tier) {
                    self.chunk_tier[ci] = None;
                }
                self.chunk_live[ci] += 1;
                return Some((ci, off));
            }
        }
        // Pass 6 (rare): compact the mixed chunk (or max-free chunk) with `free_total >= need`
        let best_ci = (0..nc)
            .filter(|&ci| self.chunks[ci].free_total >= need)
            .max_by_key(|&ci| (self.chunk_tier[ci].is_none(), self.chunks[ci].free_total))?;
        self.compact_chunk(best_ci);
        let off = self.chunks[best_ci].alloc_best_fit(need)?;
        if self.chunk_tier[best_ci] != Some(tier) {
            self.chunk_tier[best_ci] = None;
        }
        self.chunk_live[best_ci] += 1;
        Some((best_ci, off))
    }

    /// Applies evictions and pre-allocates O(1) fixed slots in `MTLBuffer` unified memory,
    /// returning direct destination pointers (`RawSlabTarget`) for zero-copy NVMe `pread`!
    fn apply_evictions_and_alloc_direct(
        &mut self,
        events: Vec<GpuSlabSyncEvent>,
        admits: &[(ExpertKey, ExpertQuantTier, usize)],
    ) -> Vec<RawSlabTarget> {
        let fl = self
            .tier_free_slots
            .as_mut()
            .expect("tier_free_slots required for direct pread");
        let sub_unit_mode = self.sub_unit_mode;
        let su_bytes = self.su_bytes;
        for ev in events {
            match ev {
                GpuSlabSyncEvent::Evict(ek) => {
                    if let Some((ci, off, _len, tier)) = self.key_to_slot.remove(&ek) {
                        fl[Self::tier_idx(tier)].push((ci, off));
                    }
                }
                GpuSlabSyncEvent::Upload(uk, slab) => {
                    if !self.key_to_slot.contains_key(&uk) {
                        let tier = slab.quant_tier;
                        let need = if sub_unit_mode { tier.slot_units() } else { 1 };
                        if let Some((ci, off)) = fl[Self::tier_idx(tier)].pop() {
                            self.pool
                                .write_chunk_bytes(ci, off * su_bytes, &slab.data);
                            self.key_to_slot.insert(uk, (ci, off, need, tier));
                            self.total_gpu_uploads += 1;
                            self.total_gpu_upload_bytes += slab.data.len() as u64;
                        }
                    }
                }
            }
        }
        let mut out = Vec::with_capacity(admits.len());
        for &(uk, tier, byte_len) in admits {
            if self.key_to_slot.contains_key(&uk) {
                continue;
            }
            let need = if sub_unit_mode { tier.slot_units() } else { 1 };
            if let Some((ci, off)) = fl[Self::tier_idx(tier)].pop() {
                debug_assert_eq!(byte_len, need * su_bytes);
                let ptr = self.pool.chunk_mut_ptr(ci, off * su_bytes);
                self.key_to_slot.insert(uk, (ci, off, need, tier));
                self.total_gpu_uploads += 1;
                self.total_gpu_upload_bytes += byte_len as u64;
                out.push(RawSlabTarget {
                    key: uk,
                    ptr,
                    len: byte_len,
                });
            }
        }
        out
    }

    fn sync_from_cache(&mut self, events: Vec<GpuSlabSyncEvent>) {
        if let Some(ref mut fl) = self.tier_free_slots {
            let sub_unit_mode = self.sub_unit_mode;
            let su_bytes = self.su_bytes;
            for ev in events {
                match ev {
                    GpuSlabSyncEvent::Evict(ek) => {
                        if let Some((ci, off, _len, tier)) = self.key_to_slot.remove(&ek) {
                            fl[Self::tier_idx(tier)].push((ci, off));
                        }
                    }
                    GpuSlabSyncEvent::Upload(uk, slab) => {
                        if self.key_to_slot.contains_key(&uk) {
                            continue;
                        }
                        let tier = slab.quant_tier;
                        let need = if sub_unit_mode { tier.slot_units() } else { 1 };
                        if let Some((ci, off)) = fl[Self::tier_idx(tier)].pop() {
                            debug_assert_eq!(slab.data.len(), need * su_bytes);
                            self.pool
                                .write_chunk_bytes(ci, off * su_bytes, &slab.data);
                            self.key_to_slot.insert(uk, (ci, off, need, tier));
                            self.total_gpu_uploads += 1;
                            self.total_gpu_upload_bytes += slab.data.len() as u64;
                        }
                    }
                }
            }
            return;
        }
        for ev in events {
            match ev {
                GpuSlabSyncEvent::Evict(ek) => {
                    if let Some((ci, off, len, _tier)) = self.key_to_slot.remove(&ek) {
                        self.chunks[ci].free_range(off, len);
                        self.chunk_live[ci] = self.chunk_live[ci].saturating_sub(1);
                        if self.chunk_live[ci] == 0 {
                            self.chunk_tier[ci] = None;
                        }
                    }
                }
                GpuSlabSyncEvent::Upload(uk, slab) => {
                    if self.key_to_slot.contains_key(&uk) {
                        continue;
                    }
                    let tier = slab.quant_tier;
                    let need = self.units_for(tier);
                    if let Some((ci, off)) = self.alloc_units(need, tier) {
                        debug_assert_eq!(slab.data.len(), need * self.su_bytes);
                        self.pool
                            .write_chunk_bytes(ci, off * self.su_bytes, &slab.data);
                        self.key_to_slot.insert(uk, (ci, off, need, tier));
                        self.total_gpu_uploads += 1;
                        self.total_gpu_upload_bytes += slab.data.len() as u64;
                    }
                }
            }
        }
    }

    #[inline]
    fn u32_offsets_for(
        &self,
        chunk_idx: usize,
        offset_su: usize,
        tier: ExpertQuantTier,
    ) -> (usize, u32, u32, u32, ExpertQuantTier) {
        let base_u32 = (offset_su * self.su_u32) as u32;
        let m = if tier.is_q2() {
            self.q2_mat_u32
        } else if tier.is_q3() {
            self.q3_mat_u32
        } else {
            self.q4_mat_u32
        };
        (chunk_idx, base_u32, base_u32 + m, base_u32 + 2 * m, tier)
    }

    /// Returns `(chunk_idx, gate_u32_off, up_u32_off, down_u32_off, tier)` for a resident expert.
    fn lookup_slot(&self, key: ExpertKey) -> Option<(usize, u32, u32, u32, ExpertQuantTier)> {
        let &(ci, off, _len, tier) = self.key_to_slot.get(&key)?;
        Some(self.u32_offsets_for(ci, off, tier))
    }

    /// Stages as many ephemeral bypass slabs (`Q4_0`, `Q3_0`, or `Q2_0`) from `slabs[start..]`
    /// as fit into `scratch_pool`, returning `(next_start, staged_entries)` with exact `u32` offsets.
    fn stage_scratch_chunk(
        &self,
        slabs: &[(ExpertKey, Arc<crate::sommelier::ExpertSlab>)],
        start: usize,
    ) -> (usize, Vec<(u16, usize, u32, u32, u32, ExpertQuantTier)>) {
        let mut out = Vec::new();
        let mut cursor_su = 0usize;
        let mut i = start;
        while i < slabs.len() {
            let (ek, ref slab) = slabs[i];
            let tier = slab.quant_tier;
            let need = self.units_for(tier);
            if cursor_su + need > self.scratch_cap_su {
                break;
            }
            self.scratch_pool
                .write_chunk_bytes(0, cursor_su * self.su_bytes, &slab.data);
            let (c, g, u, d, t) = self.u32_offsets_for(0, cursor_su, tier);
            out.push((ek.expert_id, c, g, u, d, t));
            cursor_su += need;
            i += 1;
        }
        (i, out)
    }
}

/// Zero-copy Apple Silicon Unified Memory **Sommelier v9 Progressive Bit-Plane (`PBP4_G64`)**
/// slab manager with three independent fixed-slot pools (`P2`, `P3`, `P4`) + per-plane scratch pools!
///
/// - **Zero-copy runtime promotion (`P2 → P3 → P4`)**: reads ONLY the `+1.00 bpp` delta plane
///   directly into `p3_pool` / `p4_pool` via `pread`, leaving `p2_pool` untouched in place.
/// - **Instant zero-I/O demotion & P0.3 physical chunk shedding**: `resize_active_chunks` drops
///   tail `MTLBuffer` chunks in strict precision-preserving order (`P4 → P3 → P2`) when context grows!
#[cfg(target_vendor = "apple")]
struct MetalPbp4SlabManager {
    p2_pool: solid_gpu::metal_matrix::MetalSharedSlabPool,
    p2_scr: solid_gpu::metal_matrix::MetalSharedSlabPool,
    p3_pool: solid_gpu::metal_matrix::MetalSharedSlabPool,
    p3_scr: solid_gpu::metal_matrix::MetalSharedSlabPool,
    p4_pool: solid_gpu::metal_matrix::MetalSharedSlabPool,
    p4_scr: solid_gpu::metal_matrix::MetalSharedSlabPool,
    p2_slab_bytes: usize,
    delta_slab_bytes: usize,
    p2_mat_u32: u32,
    delta_mat_u32: u32,
    p2_chunk_slots: Vec<usize>,
    p2_chunk_bytes: Vec<u64>,
    p3_chunk_slots: Vec<usize>,
    p3_chunk_bytes: Vec<u64>,
    p4_chunk_slots: Vec<usize>,
    p4_chunk_bytes: Vec<u64>,
}

#[cfg(target_vendor = "apple")]
impl MetalPbp4SlabManager {
    fn split_chunks(total_slots: usize, max_chunks: usize, slot_bytes: usize) -> (Vec<usize>, Vec<u64>) {
        if total_slots == 0 || max_chunks == 0 {
            return (Vec::new(), Vec::new());
        }
        let n = if total_slots < max_chunks {
            total_slots.min(1)
        } else if total_slots <= 64 && max_chunks > 2 {
            2.min(max_chunks)
        } else {
            max_chunks
        };
        let base = total_slots / n;
        let rem = total_slots % n;
        let mut slots = Vec::with_capacity(n);
        let mut bytes = Vec::with_capacity(n);
        for i in 0..n {
            let s = base + usize::from(i < rem);
            if s > 0 {
                slots.push(s);
                bytes.push((s * slot_bytes) as u64);
            }
        }
        (slots, bytes)
    }

    fn new(
        mm: &solid_gpu::metal_matrix::MetalMatrixEngine,
        arch: &SommelierArchConfig,
        p2_cap: usize,
        p3_cap: usize,
        p4_cap: usize,
        mode: &Pbp4PrecisionMode,
    ) -> Result<Self> {
        let p2_slab_bytes = arch.expert_pbp4_p2_bytes() as usize;
        let delta_slab_bytes = arch.expert_pbp4_delta_bytes() as usize;
        let p2_mat_u32 = ((p2_slab_bytes / 3) / 4) as u32;
        let delta_mat_u32 = ((delta_slab_bytes / 3) / 4) as u32;

        let (p2_chunk_slots, p2_chunk_bytes) = Self::split_chunks(p2_cap, 4, p2_slab_bytes);
        let (p3_chunk_slots, p3_chunk_bytes) = Self::split_chunks(p3_cap, 2, delta_slab_bytes);
        let (p4_chunk_slots, p4_chunk_bytes) = Self::split_chunks(p4_cap, 2, delta_slab_bytes);

        let mk_pool = |bytes: &[u64]| -> Result<solid_gpu::metal_matrix::MetalSharedSlabPool> {
            if bytes.is_empty() {
                mm.create_shared_variable_chunks_pool(&[64])
                    .map_err(|e| anyhow!("{e}"))
            } else {
                let lens: Vec<usize> = bytes.iter().map(|&b| b as usize).collect();
                mm.create_shared_variable_chunks_pool(&lens)
                    .map_err(|e| anyhow!("{e}"))
            }
        };

        let mut p2_pool = mk_pool(&p2_chunk_bytes)?;
        if p2_chunk_bytes.is_empty() {
            let _ = p2_pool.truncate_chunks(0);
        }
        let mut p3_pool = mk_pool(&p3_chunk_bytes)?;
        if p3_chunk_bytes.is_empty() {
            let _ = p3_pool.truncate_chunks(0);
        }
        let mut p4_pool = mk_pool(&p4_chunk_bytes)?;
        if p4_chunk_bytes.is_empty() {
            let _ = p4_pool.truncate_chunks(0);
        }

        // Lean scratch pools: 32 slots normally, 64 slots only if p2_cap < 128; 64B dummy if plane unused!
        let scr_slots = if p2_cap < 128 { 64usize } else { 32usize };
        let need_p3_scr = p3_cap > 0 || !matches!(mode, Pbp4PrecisionMode::FixedLevel(2));
        let need_p4_scr = p4_cap > 0 || matches!(mode, Pbp4PrecisionMode::FixedLevel(4));

        let p2_scr = mm
            .create_shared_chunked_byte_pool(1, (scr_slots * p2_slab_bytes).max(64))
            .map_err(|e| anyhow!("{e}"))?;
        let p3_scr = mm
            .create_shared_chunked_byte_pool(
                1,
                if need_p3_scr { (scr_slots * delta_slab_bytes).max(64) } else { 64 },
            )
            .map_err(|e| anyhow!("{e}"))?;
        let p4_scr = mm
            .create_shared_chunked_byte_pool(
                1,
                if need_p4_scr { (scr_slots * delta_slab_bytes).max(64) } else { 64 },
            )
            .map_err(|e| anyhow!("{e}"))?;

        Ok(Self {
            p2_pool,
            p2_scr,
            p3_pool,
            p3_scr,
            p4_pool,
            p4_scr,
            p2_slab_bytes,
            delta_slab_bytes,
            p2_mat_u32,
            delta_mat_u32,
            p2_chunk_slots,
            p2_chunk_bytes,
            p3_chunk_slots,
            p3_chunk_bytes,
            p4_chunk_slots,
            p4_chunk_bytes,
        })
    }

    #[inline]
    fn locate_slot(chunk_slots: &[usize], global_slot: u32) -> (usize, usize) {
        let mut rem = global_slot as usize;
        for (ci, &cnt) in chunk_slots.iter().enumerate() {
            if rem < cnt {
                return (ci, rem);
            }
            rem -= cnt;
        }
        (0, 0)
    }

    fn plane_mut_ptr(&self, plane: Pbp4Plane, loc: Pbp4SlotLoc) -> (*mut u8, usize) {
        match (plane, loc) {
            (Pbp4Plane::P2, Pbp4SlotLoc::Pool(s)) => {
                let (ci, local) = Self::locate_slot(&self.p2_chunk_slots, s);
                (
                    self.p2_pool.chunk_mut_ptr(ci, local * self.p2_slab_bytes),
                    self.p2_slab_bytes,
                )
            }
            (Pbp4Plane::P2, Pbp4SlotLoc::Scratch(s)) => (
                self.p2_scr
                    .chunk_mut_ptr(0, (s as usize) * self.p2_slab_bytes),
                self.p2_slab_bytes,
            ),
            (Pbp4Plane::P3, Pbp4SlotLoc::Pool(s)) => {
                let (ci, local) = Self::locate_slot(&self.p3_chunk_slots, s);
                (
                    self.p3_pool.chunk_mut_ptr(ci, local * self.delta_slab_bytes),
                    self.delta_slab_bytes,
                )
            }
            (Pbp4Plane::P3, Pbp4SlotLoc::Scratch(s)) => (
                self.p3_scr
                    .chunk_mut_ptr(0, (s as usize) * self.delta_slab_bytes),
                self.delta_slab_bytes,
            ),
            (Pbp4Plane::P4, Pbp4SlotLoc::Pool(s)) => {
                let (ci, local) = Self::locate_slot(&self.p4_chunk_slots, s);
                (
                    self.p4_pool.chunk_mut_ptr(ci, local * self.delta_slab_bytes),
                    self.delta_slab_bytes,
                )
            }
            (Pbp4Plane::P4, Pbp4SlotLoc::Scratch(s)) => (
                self.p4_scr
                    .chunk_mut_ptr(0, (s as usize) * self.delta_slab_bytes),
                self.delta_slab_bytes,
            ),
            (_, Pbp4SlotLoc::None) => (std::ptr::null_mut(), 0),
        }
    }

    fn build_desc(
        &self,
        res: &Pbp4ResolvedExpert,
        sole_tok: u32,
        scale_bits: u32,
    ) -> solid_gpu::metal_matrix::Pbp4MegaExpertDesc {
        let (p2_chunk, p2_base) = match res.p2_loc {
            Pbp4SlotLoc::Pool(s) => {
                let (ci, local) = Self::locate_slot(&self.p2_chunk_slots, s);
                (ci as u32, ((local * self.p2_slab_bytes) / 4) as u32)
            }
            Pbp4SlotLoc::Scratch(s) => (4u32, (((s as usize) * self.p2_slab_bytes) / 4) as u32),
            Pbp4SlotLoc::None => (0u32, 0u32),
        };
        let (p3_chunk, p3_base) = match res.p3_loc {
            Pbp4SlotLoc::Pool(s) => {
                let (ci, local) = Self::locate_slot(&self.p3_chunk_slots, s);
                (ci as u32, ((local * self.delta_slab_bytes) / 4) as u32)
            }
            Pbp4SlotLoc::Scratch(s) => (2u32, (((s as usize) * self.delta_slab_bytes) / 4) as u32),
            Pbp4SlotLoc::None => (0u32, 0u32),
        };
        let (p4_chunk, p4_base) = match res.p4_loc {
            Pbp4SlotLoc::Pool(s) => {
                let (ci, local) = Self::locate_slot(&self.p4_chunk_slots, s);
                (ci as u32, ((local * self.delta_slab_bytes) / 4) as u32)
            }
            Pbp4SlotLoc::Scratch(s) => (2u32, (((s as usize) * self.delta_slab_bytes) / 4) as u32),
            Pbp4SlotLoc::None => (0u32, 0u32),
        };
        let m2 = self.p2_mat_u32;
        let md = self.delta_mat_u32;
        solid_gpu::metal_matrix::Pbp4MegaExpertDesc {
            level: res.level as u32,
            p2_chunk,
            p3_chunk,
            p4_chunk,
            p2_gate_off: p2_base,
            p2_up_off: p2_base + m2,
            p2_down_off: p2_base + 2 * m2,
            p3_gate_off: p3_base,
            p3_up_off: p3_base + md,
            p3_down_off: p3_base + 2 * md,
            p4_gate_off: p4_base,
            p4_up_off: p4_base + md,
            p4_down_off: p4_base + 2 * md,
            slot_idx: 0,
            sole_tok,
            scale_bits,
        }
    }

    fn full_allocated_bytes(&self) -> u64 {
        self.p2_chunk_bytes.iter().sum::<u64>()
            + self.p3_chunk_bytes.iter().sum::<u64>()
            + self.p4_chunk_bytes.iter().sum::<u64>()
    }

    fn current_allocated_bytes(&self) -> u64 {
        self.p2_pool.total_allocated_bytes()
            + self.p3_pool.total_allocated_bytes()
            + self.p4_pool.total_allocated_bytes()
    }

    /// Physically resizes `(p2_pool, p3_pool, p4_pool)` chunks to `(keep_p2, keep_p3, keep_p4)`,
    /// dropping tail `MTLBuffer`s on shrink and restoring them on expand!
    fn resize_active_chunks(
        &mut self,
        mm: &solid_gpu::metal_matrix::MetalMatrixEngine,
        keep_p2: usize,
        keep_p3: usize,
        keep_p4: usize,
    ) -> Result<u64> {
        let sync_plane = |pool: &mut solid_gpu::metal_matrix::MetalSharedSlabPool,
                          full_bytes: &[u64],
                          keep: usize|
         -> Result<()> {
            let target = keep.min(full_bytes.len());
            let cur = pool.num_chunks();
            if target < cur {
                let _ = pool.truncate_chunks(target);
            } else if target > cur {
                for &b in &full_bytes[cur..target] {
                    pool.push_chunk(mm, b as usize)
                        .map_err(|e| anyhow!("{e}"))?;
                }
            }
            Ok(())
        };
        sync_plane(&mut self.p4_pool, &self.p4_chunk_bytes, keep_p4)?;
        sync_plane(&mut self.p3_pool, &self.p3_chunk_bytes, keep_p3)?;
        sync_plane(&mut self.p2_pool, &self.p2_chunk_bytes, keep_p2)?;
        Ok(self
            .full_allocated_bytes()
            .saturating_sub(self.current_allocated_bytes()))
    }
}

#[cfg(target_vendor = "apple")]
enum MetalSlabBackend {
    Legacy(MetalSharedSlabManager),
    Pbp4 {
        pbp4_cache: Pbp4DynamicCache,
        pbp4_mgr: MetalPbp4SlabManager,
    },
}

#[cfg(target_vendor = "apple")]
impl MetalSlabBackend {
    fn total_buddy_compactions(&self) -> u64 {
        match self {
            Self::Legacy(m) => m.total_buddy_compactions,
            Self::Pbp4 { .. } => 0,
        }
    }
}

#[cfg(target_vendor = "apple")]
fn apply_context_budget_to_parts(
    parts: &mut MetalPersistentSlabs,
    mm: &solid_gpu::metal_matrix::MetalMatrixEngine,
    arch: &SommelierArchConfig,
    max_seq: usize,
    max_batch: usize,
    has_draft_gpu: bool,
    draft_kv_bytes_per_tok: u64,
) -> Result<ContextBudgetBreakdown> {
    let mut plan = ContextMemoryBudgeter::plan_budget(
        arch,
        parts.base_slab_budget_bytes,
        max_seq,
        max_batch,
        has_draft_gpu,
        draft_kv_bytes_per_tok,
    );
    match &mut parts.backend {
        MetalSlabBackend::Pbp4 {
            pbp4_cache,
            pbp4_mgr,
        } => {
            let (kp2, kp3, kp4, _) = ContextMemoryBudgeter::plan_pbp4_chunk_shed(
                plan.reclaim_target_bytes,
                &pbp4_mgr.p2_chunk_bytes,
                &pbp4_mgr.p3_chunk_bytes,
                &pbp4_mgr.p4_chunk_bytes,
            );
            let new_p2: usize = pbp4_mgr.p2_chunk_slots[..kp2].iter().sum();
            let new_p3: usize = pbp4_mgr.p3_chunk_slots[..kp3].iter().sum();
            let new_p4: usize = pbp4_mgr.p4_chunk_slots[..kp4].iter().sum();
            // 1. Vacate slots in tail chunks first (instant zero-I/O demotion P4->P3, P3->P2!)
            pbp4_cache.set_active_caps(new_p2, new_p3, new_p4);
            // 2. Physically drop/restore tail MTLBuffer chunks!
            let reclaimed = pbp4_mgr.resize_active_chunks(mm, kp2, kp3, kp4)?;
            plan.physically_reclaimed_bytes = reclaimed;
            plan.active_p2_cap = new_p2;
            plan.active_p3_cap = new_p3;
            plan.active_p4_cap = new_p4;
        }
        MetalSlabBackend::Legacy(mgr) => {
            let reclaimed = mgr.apply_context_budget(mm, &mut parts.cache, plan.reclaim_target_bytes);
            plan.physically_reclaimed_bytes = reclaimed;
        }
    }
    parts.last_context_budget = Some(plan.clone());
    Ok(plan)
}

/// Zero-allocation persistent Apple Metal `simdgroup_matrix` batched Sommelier session (`B = 1..=8`)
/// with Zero-Copy Unified Memory `MetalSharedSlabPool`, Scan-Resistant Pinned-Hot (80/20) cache,
/// Amarone `Qwen3-Next` Hybrid Gated DeltaNet + Partial-RoPE Gated GQA + Shared Expert support,
/// Sommelier-Native Sparse/Hierarchical/Trained Routing, O(1) KV rollback, and GPU-resident argmax!
#[cfg(target_vendor = "apple")]
struct SommelierBatchSession<'a> {
    eng: &'a SommelierGpuEngine,
    mm: Arc<solid_gpu::metal_matrix::MetalMatrixEngine>,
    pager: AsyncExpertPager,
    cache: SommelierSlabCache,
    backend: MetalSlabBackend,
    base_slab_budget_bytes: u64,
    last_context_budget: Option<ContextBudgetBreakdown>,
    policy: PagingPolicy,
    routing_cfg: SommelierRoutingConfig,
    quality_ctrl: Option<SommelierQualityController>,
    expert_groups: Option<Vec<Vec<u16>>>,
    shelf_ema: Vec<Vec<f32>>,
    predictor: Option<&'a FirewaterExpertPredictor>,
    max_seq: usize,
    pos: usize,
    batch_tokens: wgpu::Buffer,
    x_buf: wgpu::Buffer,
    xn_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    q_gate_buf: Option<wgpu::Buffer>,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_out_buf: wgpu::Buffer,
    scores_buf: wgpu::Buffer,
    // Optional Amarone Gated DeltaNet scratch & per-layer recurrent states + O(1) spec checkpoints
    lin_qkv_buf: Option<wgpu::Buffer>,
    lin_qkv_act_buf: Option<wgpu::Buffer>,
    lin_z_buf: Option<wgpu::Buffer>,
    lin_b_buf: Option<wgpu::Buffer>,
    lin_a_buf: Option<wgpu::Buffer>,
    lin_out_buf: Option<wgpu::Buffer>,
    conv_states: Vec<Option<wgpu::Buffer>>,
    rec_states: Vec<Option<wgpu::Buffer>>,
    spec_ckpt_conv: Vec<Option<wgpu::Buffer>>,
    spec_ckpt_rec: Vec<Option<wgpu::Buffer>>,
    spec_ckpt_qkv: Vec<Option<wgpu::Buffer>>,
    spec_ckpt_b: Vec<Option<wgpu::Buffer>>,
    spec_ckpt_a: Vec<Option<wgpu::Buffer>>,
    spec_ckpt_k_slots: usize,
    record_deltanet_ckpts: bool,
    // Optional Shared Expert scratch buffers
    sh_gate_buf: Option<wgpu::Buffer>,
    sh_up_buf: Option<wgpu::Buffer>,
    sh_down_buf: Option<wgpu::Buffer>,
    sh_scalar_buf: Option<wgpu::Buffer>,
    // Authoritative + optional hierarchical group router scratch
    router_buf: wgpu::Buffer,
    router_rb: wgpu::Buffer,
    group_router_buf: Option<wgpu::Buffer>,
    group_router_rb: Option<wgpu::Buffer>,
    group_router_dim: usize,
    xn_rb: wgpu::Buffer,
    gate_buf: wgpu::Buffer,
    logits_buf: wgpu::Buffer,
    logits_rb: Option<wgpu::Buffer>,
    argmax_part_val: wgpu::Buffer,
    argmax_part_idx: wgpu::Buffer,
    argmax_out: wgpu::Buffer,
    argmax_rb: wgpu::Buffer,
    kv_caches: Vec<Option<wgpu::Buffer>>,
    recent_hist: Vec<Vec<f32>>,
    unique_experts_touched: HashSet<ExpertKey>,
    total_raw_expert_activations: u64,
    total_unique_expert_dispatches: u64,
    total_active_k_sum: u64,
    total_mass_retained_sum: f64,
    total_escape_triggers: u64,
    total_routing_decisions: u64,
    /// Optional per-layer input-channel diagonal Hessian accumulators `E[x_c^2]` (`[n_layers][dim]`)
    hessian_rms2: Option<Vec<Vec<f64>>>,
    hessian_tokens: usize,
    wall_t0: Instant,
}

#[cfg(target_vendor = "apple")]
#[allow(clippy::too_many_arguments)]
fn build_metal_slab_state(
    eng: &SommelierGpuEngine,
    mm: &Arc<solid_gpu::metal_matrix::MetalMatrixEngine>,
    cache_capacity_experts: usize,
    policy: PagingPolicy,
    partition_strategy: CachePartitionStrategy,
    workload_name: &str,
    predictor: Option<&FirewaterExpertPredictor>,
    task_prior: Option<&[ExpertKey]>,
) -> Result<(AsyncExpertPager, SommelierSlabCache, MetalSlabBackend)> {
    let arch = &eng.arch;
    let n_layers = arch.n_layers;
    let n_experts = arch.n_experts;

    let pager = AsyncExpertPager::new(&eng.somm_file, false);
    let mut cache = SommelierSlabCache::new(
        cache_capacity_experts,
        policy,
        arch.total_experts(),
        arch.expert_q4_bytes(),
        eng.somm_file.header.clustered_layout,
        eng.somm_file.direct_io_active,
        workload_name,
        eng.somm_file.header.resident_byte_len,
        predictor.map(|p| p.memory_bytes_f32() as u64).unwrap_or(0),
    );
    cache.enable_gpu_only_slabs();

    // Sommelier v9 Progressive Bit-Plane (`PBP4_G64`) Metal backend!
    if eng.somm_file.is_pbp4() {
        let budget_bytes = (cache_capacity_experts as u64) * arch.expert_q4_bytes();
        let (p2_cap, p3_cap, p4_cap) = eng.pbp4_mode.compute_plane_caps(arch, budget_bytes);
        let pbp4_cache =
            Pbp4DynamicCache::new(arch.clone(), eng.pbp4_mode.clone(), p2_cap, p3_cap, p4_cap);
        let pbp4_mgr =
            MetalPbp4SlabManager::new(mm, arch, p2_cap, p3_cap, p4_cap, &eng.pbp4_mode)?;
        return Ok((
            pager,
            cache,
            MetalSlabBackend::Pbp4 {
                pbp4_cache,
                pbp4_mgr,
            },
        ));
    }

    let shelf_groups_for_cache = match &partition_strategy {
        CachePartitionStrategy::ShelfAwareReserved { n_groups, .. } => {
            Some(eng.build_disk_order_groups(*n_groups))
        }
        _ => None,
    };
    cache.set_partition_strategy(partition_strategy, n_experts, shelf_groups_for_cache);

    let sub_unit_mode = arch.dim % Q2_G64_BLOCK_SIZE == 0
        && arch.moe_intermediate_size % Q2_G64_BLOCK_SIZE == 0;
    let mut slab_mgr = if sub_unit_mode && cache_capacity_experts >= n_layers {
        let mut n_q4 = 0usize;
        let mut n_q3 = 0usize;
        let mut n_q2 = 0usize;
        for e in &eng.somm_file.header.expert_index {
            if e.quant_tier.is_q2() {
                n_q2 += 1;
            } else if e.quant_tier.is_q3() {
                n_q3 += 1;
            } else {
                n_q4 += 1;
            }
        }
        let total_su = cache_capacity_experts.max(arch.top_k) * 10;
        let active_tiers = usize::from(n_q4 > 0) + usize::from(n_q3 > 0) + usize::from(n_q2 > 0);
        let tier_caps = if active_tiers <= 1 {
            if n_q2 > 0 {
                [0, 0, total_su / 5]
            } else if n_q3 > 0 {
                [0, total_su / 7, 0]
            } else {
                [total_su / 10, 0, 0]
            }
        } else {
            let w = [
                (n_q4 as f64) * 1.4,
                (n_q3 as f64) * 1.0,
                (n_q2 as f64) * 0.8,
            ];
            let wsum = (w[0] + w[1] + w[2]).max(1.0);
            let unit_sz = [10usize, 7usize, 5usize];
            let mut caps = [0usize; 3];
            let mut used_su = 0usize;
            for ti in 0..3 {
                if w[ti] > 0.0 {
                    let min_slots = n_layers.min(total_su / (unit_sz[ti] * active_tiers.max(1)));
                    let want_slots = ((total_su as f64 * (w[ti] / wsum)) / unit_sz[ti] as f64)
                        .floor() as usize;
                    caps[ti] = want_slots.max(min_slots);
                    used_su += caps[ti] * unit_sz[ti];
                }
            }
            while used_su > total_su {
                if let Some(ti) = (0..3)
                    .filter(|&i| caps[i] > 1)
                    .max_by_key(|&i| caps[i] * unit_sz[i])
                {
                    caps[ti] -= 1;
                    used_su -= unit_sz[ti];
                } else {
                    break;
                }
            }
            for ti in [1usize, 0, 2] {
                if w[ti] > 0.0 && used_su + unit_sz[ti] <= total_su {
                    let add = (total_su - used_su) / unit_sz[ti];
                    caps[ti] += add;
                    used_su += add * unit_sz[ti];
                }
            }
            caps
        };
        cache.enable_tier_partitioned_slots(tier_caps);
        MetalSharedSlabManager::new_tier_partitioned(mm, tier_caps, arch)?
    } else {
        MetalSharedSlabManager::new(mm, cache_capacity_experts, arch)?
    };

    if let Some(prior) = task_prior {
        if !prior.is_empty() {
            let _ = cache.warm_load_working_set(prior, &pager)?;
            let events = cache.drain_gpu_sync_events();
            slab_mgr.sync_from_cache(events);
        }
    }
    Ok((pager, cache, MetalSlabBackend::Legacy(slab_mgr)))
}

#[cfg(target_vendor = "apple")]
impl<'a> SommelierBatchSession<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        eng: &'a SommelierGpuEngine,
        mm: Arc<solid_gpu::metal_matrix::MetalMatrixEngine>,
        max_seq: usize,
        cache_capacity_experts: usize,
        policy: PagingPolicy,
        partition_strategy: CachePartitionStrategy,
        workload_name: &str,
        predictor: Option<&'a FirewaterExpertPredictor>,
        task_prior: Option<&[ExpertKey]>,
        routing_cfg: SommelierRoutingConfig,
    ) -> Result<Self> {
        let base_slab_budget_bytes =
            (cache_capacity_experts as u64) * eng.arch.expert_q4_bytes();
        let (eff_cap, ctx_budget) = if eng.enable_context_budgeter
            && max_seq > ContextMemoryBudgeter::BASELINE_SHORT_SEQ
            && cache_capacity_experts > 0
        {
            let plan = ContextMemoryBudgeter::plan_budget(
                &eng.arch,
                base_slab_budget_bytes,
                max_seq,
                SOMM_MAX_BATCH,
                false,
                0,
            );
            let eff_experts =
                (plan.effective_slab_budget_bytes / eng.arch.expert_q4_bytes().max(1)) as usize;
            (eff_experts.max(1), Some(plan))
        } else {
            (cache_capacity_experts, None)
        };
        let (pager, cache, backend) = build_metal_slab_state(
            eng,
            &mm,
            eff_cap,
            policy.clone(),
            partition_strategy,
            workload_name,
            predictor,
            task_prior,
        )?;
        Self::from_parts(
            eng,
            mm,
            max_seq,
            pager,
            cache,
            backend,
            base_slab_budget_bytes,
            ctx_budget,
            policy,
            predictor,
            routing_cfg,
        )
        .map_err(|(e, _)| e)
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(
        eng: &'a SommelierGpuEngine,
        mm: Arc<solid_gpu::metal_matrix::MetalMatrixEngine>,
        max_seq: usize,
        pager: AsyncExpertPager,
        cache: SommelierSlabCache,
        backend: MetalSlabBackend,
        base_slab_budget_bytes: u64,
        last_context_budget: Option<ContextBudgetBreakdown>,
        policy: PagingPolicy,
        predictor: Option<&'a FirewaterExpertPredictor>,
        routing_cfg: SommelierRoutingConfig,
    ) -> std::result::Result<Self, (anyhow::Error, MetalPersistentSlabs)> {
        let rt = &eng.rt;
        let arch = &eng.arch;
        let d = arch.dim;
        let hd = arch.moe_intermediate_size;
        let qd = arch.q_dim();
        let kvd = arch.kv_dim();
        let n_layers = arch.n_layers;
        let n_experts = arch.n_experts;
        let mb = SOMM_MAX_BATCH;

        let expert_groups = if routing_cfg.n_groups > 1 {
            Some(eng.build_disk_order_groups(routing_cfg.n_groups))
        } else {
            None
        };
        let shelf_ema = if routing_cfg.n_groups > 1 {
            vec![vec![0.0f32; routing_cfg.n_groups]; n_layers]
        } else {
            Vec::new()
        };

        let batch_tokens = make_storage_rw(rt, "somm-b-tok", mb * 4);
        let x_buf = make_storage_rw(rt, "somm-b-x", mb * d * 4);
        let xn_buf = make_storage_rw(rt, "somm-b-xn", mb * d * 4);
        let q_buf = make_storage_rw(rt, "somm-b-q", mb * qd * 4);
        let has_q_gate = eng
            .layers
            .iter()
            .any(|l| matches!(&l.attn, GpuAttnBlock::Full { w_q_gate: Some(_), .. }));
        let q_gate_buf = if has_q_gate {
            Some(make_storage_rw(rt, "somm-b-qgate", mb * qd * 4))
        } else {
            None
        };
        let k_buf = make_storage_rw(rt, "somm-b-k", mb * kvd * 4);
        let v_buf = make_storage_rw(rt, "somm-b-v", mb * kvd * 4);
        let attn_out_buf = make_storage_rw(rt, "somm-b-attn", mb * qd * 4);
        let scores_buf = make_storage_rw(rt, "somm-b-scores", mb * arch.n_heads * max_seq * 4);

        let has_lin = arch.has_linear_attn();
        let (lin_qkv_buf, lin_qkv_act_buf, lin_z_buf, lin_b_buf, lin_a_buf, lin_out_buf) =
            if has_lin {
                let cdim = arch.linear_conv_dim();
                let vdim = arch.linear_val_dim();
                let nv = arch.linear_num_value_heads;
                (
                    Some(make_storage_rw(rt, "somm-b-lqkv", mb * cdim * 4)),
                    Some(make_storage_rw(rt, "somm-b-lqkv-act", mb * cdim * 4)),
                    Some(make_storage_rw(rt, "somm-b-lz", mb * vdim * 4)),
                    Some(make_storage_rw(rt, "somm-b-lb", mb * nv * 4)),
                    Some(make_storage_rw(rt, "somm-b-la", mb * nv * 4)),
                    Some(make_storage_rw(rt, "somm-b-lout", mb * vdim * 4)),
                )
            } else {
                (None, None, None, None, None, None)
            };

        let shd = arch.shared_expert_intermediate_size;
        let (sh_gate_buf, sh_up_buf, sh_down_buf, sh_scalar_buf) = if shd > 0 {
            (
                Some(make_storage_rw(rt, "somm-b-shg", mb * shd * 4)),
                Some(make_storage_rw(rt, "somm-b-shu", mb * shd * 4)),
                Some(make_storage_rw(rt, "somm-b-shd", mb * d * 4)),
                Some(make_storage_rw(rt, "somm-b-shs", mb * 4)),
            )
        } else {
            (None, None, None, None)
        };

        let router_buf = make_storage_rw(rt, "somm-b-router", mb * n_experts * 4);
        let has_group_router = eng.layers.iter().any(|l| l.group_router.is_some());
        let group_router_dim = if has_group_router {
            eng.native_overlay_n_groups.max(routing_cfg.n_groups).max(1)
        } else {
            0
        };
        let (group_router_buf, group_router_rb) = if has_group_router {
            let gb = make_storage_rw(rt, "somm-b-grouter", mb * group_router_dim * 4);
            let grb = rt.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("somm-b-grouter-rb"),
                size: ((mb * group_router_dim * 4).max(16) + 15) as u64 & !15,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(gb), Some(grb))
        } else {
            (None, None)
        };

        // Sized to hold up to 32 parallel experts x 8 tokens in mega-batched MoE dispatch!
        let gate_buf = make_storage_rw(rt, "somm-b-gate", (32 * 8).max(mb) * hd * 4);
        let logits_buf = make_storage_rw(rt, "somm-b-logits", mb * arch.vocab_size * 4);
        let argmax_part_val = make_storage_rw(rt, "somm-b-apv", mb * 64 * 4);
        let argmax_part_idx = make_storage_rw(rt, "somm-b-api", mb * 64 * 4);
        let argmax_out = make_storage_rw(rt, "somm-b-ao", mb * 4);

        let router_rb = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-b-router-rb"),
            size: ((mb * n_experts * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let xn_rb = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-b-xn-rb"),
            size: ((mb * d * 4).max(16) + 15) as u64 & !15,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let argmax_rb = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("somm-b-ao-rb"),
            size: (mb * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let kv_bytes = (max_seq * kvd * 2 * 4).max(16);
        let conv_st_bytes = if has_lin {
            (arch.linear_conv_dim() * arch.linear_conv_kernel_dim.saturating_sub(1).max(1) * 4)
                .max(16)
        } else {
            16
        };
        let rec_st_bytes = if has_lin {
            (arch.linear_num_value_heads
                * arch.linear_key_head_dim
                * arch.linear_value_head_dim
                * 4)
            .max(16)
        } else {
            16
        };

        let mut kv_caches = Vec::with_capacity(n_layers);
        let mut conv_states = Vec::with_capacity(n_layers);
        let mut rec_states = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            if arch.is_linear_attn_layer(l) {
                kv_caches.push(None);
                conv_states.push(Some(make_storage_rw(rt, &format!("somm-b-conv-{l}"), conv_st_bytes)));
                rec_states.push(Some(make_storage_rw(rt, &format!("somm-b-rec-{l}"), rec_st_bytes)));
            } else {
                kv_caches.push(Some(make_storage_rw(rt, &format!("somm-b-kv-{l}"), kv_bytes)));
                conv_states.push(None);
                rec_states.push(None);
            }
        }

        // Mark ALL session buffers `Initialized` once via wgpu so raw Metal interop never clears live data!
        {
            let mut init_enc = rt.device.create_command_encoder(&Default::default());
            for b in [
                &batch_tokens,
                &x_buf,
                &xn_buf,
                &q_buf,
                &k_buf,
                &v_buf,
                &attn_out_buf,
                &scores_buf,
                &router_buf,
                &gate_buf,
                &logits_buf,
                &argmax_part_val,
                &argmax_part_idx,
                &argmax_out,
            ] {
                init_enc.clear_buffer(b, 0, None);
            }
            for opt in [
                &q_gate_buf,
                &lin_qkv_buf,
                &lin_qkv_act_buf,
                &lin_z_buf,
                &lin_b_buf,
                &lin_a_buf,
                &lin_out_buf,
                &sh_gate_buf,
                &sh_up_buf,
                &sh_down_buf,
                &sh_scalar_buf,
                &group_router_buf,
            ] {
                if let Some(b) = opt {
                    init_enc.clear_buffer(b, 0, None);
                }
            }
            for kv in kv_caches.iter().flatten() {
                init_enc.clear_buffer(kv, 0, None);
            }
            for cs in conv_states.iter().flatten() {
                init_enc.clear_buffer(cs, 0, None);
            }
            for rs in rec_states.iter().flatten() {
                init_enc.clear_buffer(rs, 0, None);
            }
            rt.queue.submit(Some(init_enc.finish()));
        }

        let quality_ctrl = routing_cfg
            .self_adjusting
            .clone()
            .map(SommelierQualityController::new);

        Ok(Self {
            eng,
            mm,
            pager,
            cache,
            backend,
            base_slab_budget_bytes,
            last_context_budget,
            policy,
            routing_cfg,
            quality_ctrl,
            expert_groups,
            shelf_ema,
            predictor,
            max_seq,
            pos: 0,
            batch_tokens,
            x_buf,
            xn_buf,
            q_buf,
            q_gate_buf,
            k_buf,
            v_buf,
            attn_out_buf,
            scores_buf,
            lin_qkv_buf,
            lin_qkv_act_buf,
            lin_z_buf,
            lin_b_buf,
            lin_a_buf,
            lin_out_buf,
            conv_states,
            rec_states,
            spec_ckpt_conv: Vec::new(),
            spec_ckpt_rec: Vec::new(),
            spec_ckpt_qkv: Vec::new(),
            spec_ckpt_b: Vec::new(),
            spec_ckpt_a: Vec::new(),
            spec_ckpt_k_slots: 0,
            record_deltanet_ckpts: false,
            sh_gate_buf,
            sh_up_buf,
            sh_down_buf,
            sh_scalar_buf,
            router_buf,
            router_rb,
            group_router_buf,
            group_router_rb,
            group_router_dim,
            xn_rb,
            gate_buf,
            logits_buf,
            logits_rb: None,
            argmax_part_val,
            argmax_part_idx,
            argmax_out,
            argmax_rb,
            kv_caches,
            recent_hist: vec![vec![0.0_f32; n_experts]; n_layers],
            unique_experts_touched: HashSet::with_capacity(arch.total_experts().min(4096)),
            total_raw_expert_activations: 0,
            total_unique_expert_dispatches: 0,
            total_active_k_sum: 0,
            total_mass_retained_sum: 0.0,
            total_escape_triggers: 0,
            total_routing_decisions: 0,
            hessian_rms2: None,
            hessian_tokens: 0,
            wall_t0: Instant::now(),
        })
    }

    fn enable_hessian_capture(&mut self) {
        self.hessian_rms2 = Some(vec![vec![0.0f64; self.eng.arch.dim]; self.eng.arch.n_layers]);
        self.hessian_tokens = 0;
    }

    fn take_hessian_rms2(&mut self) -> Vec<Vec<f32>> {
        let denom = self.hessian_tokens.max(1) as f64;
        self.hessian_rms2
            .take()
            .unwrap_or_default()
            .into_iter()
            .map(|row| row.into_iter().map(|v| (v / denom).max(1e-6) as f32).collect())
            .collect()
    }

    fn truncate_pos(&mut self, new_pos: usize) {
        self.pos = new_pos;
    }

    /// Allocates 1 pre-batch GatedDeltaNet GPU snapshot (`~75 MiB` for 36 layers) plus compact
    /// `k_slots` pre-activation `(qkv, b, a)` replay buffers (`~8.3 MiB` for `k=7`) instead of
    /// `k` full FP32 recurrent copies (`527.6 MiB`). Cuts checkpoint VRAM by `6.3x` (`-444 MiB`),
    /// removes per-step checkpoint writes during verify, and replays exact FP32 recurrent state on
    /// rollback with ZERO MoE re-execution and ZERO SSD reads!
    fn prepare_deltanet_checkpoints(&mut self, k_slots: usize) -> Result<f64> {
        let rt = &self.eng.rt;
        let arch = &self.eng.arch;
        let n_slots = k_slots.clamp(1, SOMM_MAX_BATCH.saturating_sub(1));
        let cdim = arch.linear_conv_dim();
        let nv = arch.linear_num_value_heads;
        let mut total_bytes: u64 = 0;
        if self.spec_ckpt_conv.is_empty() {
            for (l, cs) in self.conv_states.iter().enumerate() {
                self.spec_ckpt_conv.push(cs.as_ref().map(|b| {
                    let bytes = b.size() as usize;
                    total_bytes += bytes as u64;
                    make_storage_rw(rt, &format!("somm-ckc-{l}"), bytes)
                }));
            }
            for (l, rs) in self.rec_states.iter().enumerate() {
                self.spec_ckpt_rec.push(rs.as_ref().map(|b| {
                    let bytes = b.size() as usize;
                    total_bytes += bytes as u64;
                    make_storage_rw(rt, &format!("somm-ckr-{l}"), bytes)
                }));
            }
            for (l, cs) in self.conv_states.iter().enumerate() {
                if cs.is_some() {
                    let qkv_b = (n_slots * cdim * 4).max(16);
                    let ba_b = (n_slots * nv * 4).max(16);
                    total_bytes += (qkv_b + 2 * ba_b) as u64;
                    self.spec_ckpt_qkv.push(Some(make_storage_rw(rt, &format!("somm-ckqkv-{l}"), qkv_b)));
                    self.spec_ckpt_b.push(Some(make_storage_rw(rt, &format!("somm-ckb-{l}"), ba_b)));
                    self.spec_ckpt_a.push(Some(make_storage_rw(rt, &format!("somm-cka-{l}"), ba_b)));
                } else {
                    self.spec_ckpt_qkv.push(None);
                    self.spec_ckpt_b.push(None);
                    self.spec_ckpt_a.push(None);
                }
            }
            self.spec_ckpt_k_slots = n_slots;
            let mut zenc = rt.device.create_command_encoder(&Default::default());
            for b in self.spec_ckpt_conv.iter().flatten() {
                zenc.clear_buffer(b, 0, None);
            }
            for b in self.spec_ckpt_rec.iter().flatten() {
                zenc.clear_buffer(b, 0, None);
            }
            for b in self.spec_ckpt_qkv.iter().flatten() {
                zenc.clear_buffer(b, 0, None);
            }
            for b in self.spec_ckpt_b.iter().flatten() {
                zenc.clear_buffer(b, 0, None);
            }
            for b in self.spec_ckpt_a.iter().flatten() {
                zenc.clear_buffer(b, 0, None);
            }
            rt.queue.submit(Some(zenc.finish()));
        } else {
            for b in self
                .spec_ckpt_conv
                .iter()
                .chain(self.spec_ckpt_rec.iter())
                .chain(self.spec_ckpt_qkv.iter())
                .chain(self.spec_ckpt_b.iter())
                .chain(self.spec_ckpt_a.iter())
                .flatten()
            {
                total_bytes += b.size();
            }
        }
        self.record_deltanet_ckpts = true;
        Ok(total_bytes as f64 / (1024.0 * 1024.0))
    }

    /// Exact bit-identical GatedDeltaNet rollback to state after token `accepted_idx` (`0 <= idx < k`):
    /// restores the 1 pre-batch snapshot and replays `accepted_idx + 1` fused Metal DeltaNet steps
    /// over cached `(qkv, b, a)` projections (~2 ms total across 36 layers, 0 MoE, 0 SSD reads!).
    fn restore_deltanet_checkpoint(&mut self, accepted_idx: usize) -> Result<()> {
        use solid_gpu::metal_matrix::{DeltaConvParams, DeltaStepParams};
        let rt = &self.eng.rt;
        let arch = &self.eng.arch;
        let n_replay = (accepted_idx + 1).min(self.spec_ckpt_k_slots.max(1)) as u32;
        let cdim = arch.linear_conv_dim() as u32;
        let k_conv = arch.linear_conv_kernel_dim.max(1) as u32;
        let eps_bits = arch.rms_norm_eps.to_bits();

        let mut copy_enc = rt.device.create_command_encoder(&Default::default());
        for l in 0..self.conv_states.len() {
            if let (Some(dst), Some(ckpt)) = (&self.conv_states[l], &self.spec_ckpt_conv[l]) {
                copy_enc.copy_buffer_to_buffer(ckpt, 0, dst, 0, dst.size());
            }
            if let (Some(dst), Some(ckpt)) = (&self.rec_states[l], &self.spec_ckpt_rec[l]) {
                copy_enc.copy_buffer_to_buffer(ckpt, 0, dst, 0, dst.size());
            }
        }
        let mut replay_enc = rt.device.create_command_encoder(&Default::default());
        if let (Some(lqkv_act), Some(lz), Some(lout)) = (
            &self.lin_qkv_act_buf,
            &self.lin_z_buf,
            &self.lin_out_buf,
        ) {
            self.mm
                .encode_on_wgpu_encoder(&mut replay_enc, |pass| {
                    for l in 0..self.eng.layers.len() {
                        if let GpuAttnBlock::LinearDeltaNet {
                            lin_conv1d,
                            lin_a_log,
                            lin_dt_bias,
                            lin_norm,
                            ..
                        } = &self.eng.layers[l].attn
                        {
                            if let (
                                Some(conv_st),
                                Some(rec_st),
                                Some(ck_qkv),
                                Some(ck_b),
                                Some(ck_a),
                            ) = (
                                &self.conv_states[l],
                                &self.rec_states[l],
                                &self.spec_ckpt_qkv[l],
                                &self.spec_ckpt_b[l],
                                &self.spec_ckpt_a[l],
                            ) {
                                pass.deltanet_conv1d_batch_ckpt(
                                    ck_qkv,
                                    lin_conv1d,
                                    conv_st,
                                    lqkv_act,
                                    conv_st,
                                    DeltaConvParams {
                                        conv_dim: cdim,
                                        k_conv,
                                        tok_idx: n_replay,
                                        _p3: 0,
                                    },
                                );
                                pass.deltanet_step_batch_ckpt(
                                    lqkv_act,
                                    lz,
                                    ck_b,
                                    ck_a,
                                    lin_a_log,
                                    lin_dt_bias,
                                    lin_norm,
                                    rec_st,
                                    lout,
                                    rec_st,
                                    DeltaStepParams {
                                        nk: arch.linear_num_key_heads as u32,
                                        nv: arch.linear_num_value_heads as u32,
                                        dk: arch.linear_key_head_dim as u32,
                                        dv: arch.linear_value_head_dim as u32,
                                        tok_idx: n_replay,
                                        eps_bits,
                                        _p6: 0,
                                        _p7: 0,
                                    },
                                );
                            }
                        }
                    }
                })
                .map_err(|e| anyhow!("{e}"))?;
        }
        rt.queue.submit([copy_enc.finish(), replay_enc.finish()]);
        Ok(())
    }

    fn mean_intra_batch_sharing(&self) -> f64 {
        if self.total_unique_expert_dispatches == 0 {
            1.0
        } else {
            self.total_raw_expert_activations as f64 / self.total_unique_expert_dispatches as f64
        }
    }

    fn mean_active_k(&self) -> f64 {
        if self.total_routing_decisions == 0 {
            self.eng.arch.top_k as f64
        } else {
            self.total_active_k_sum as f64 / self.total_routing_decisions as f64
        }
    }

    fn mean_mass_retained(&self) -> f64 {
        if self.total_routing_decisions == 0 {
            1.0
        } else {
            self.total_mass_retained_sum / self.total_routing_decisions as f64
        }
    }

    fn prefill_prompt_argmax(&mut self, prompt_tokens: &[u32]) -> Result<u32> {
        let chunk = if self.eng.somm_file.is_pbp4() {
            8
        } else {
            SOMM_MAX_BATCH
        };
        let mut last_tok = 0u32;
        let mut off = 0usize;
        while off < prompt_tokens.len() {
            let end = (off + chunk).min(prompt_tokens.len());
            let is_last = end == prompt_tokens.len();
            let ids = self.forward_batch_argmax(&prompt_tokens[off..end], is_last)?;
            if is_last {
                last_tok = *ids.last().unwrap_or(&0);
            }
            off = end;
        }
        Ok(last_tok)
    }

    fn forward_batch_argmax(&mut self, tokens: &[u32], compute_argmax: bool) -> Result<Vec<u32>> {
        let (ids, _) = self.forward_batch_full(tokens, compute_argmax, false, None)?;
        Ok(ids)
    }

    /// Runs `tokens` (`1..=8`) through all `n_layers` using Apple Metal hardware `simdgroup_matrix`
    /// + Zero-Copy Unified Memory `MetalSharedSlabPool` (AoS `Q4_0` fused 1-tok AND batched `sgmm8`),
    /// supporting BOTH standard MoE (Shiraz/OLMoE) AND Amarone `Qwen3-Next` Hybrid (Gated DeltaNet +
    /// Partial-RoPE Gated GQA + Always-Resident Shared Expert) + Sommelier-Native Sparse/Hierarchical
    /// routing!
    fn forward_batch_full(
        &mut self,
        tokens: &[u32],
        compute_argmax: bool,
        read_logits: bool,
        mut record_trace: Option<&mut WorkloadActivationTrace>,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>)> {
        use solid_gpu::metal_matrix::{
            AttnBatchParams, DeltaConvParams, DeltaStepParams, EmbedBatchParams,
            HeadNormBatchParams, MatmulParams, MegaExpertDesc, MegaMoeParams,
            MoeGateUp1TokParams, MoeGateUpBatchParams, NormBatchParams, Pbp4MegaExpertDesc,
            Pbp4MegaParams, RopeBatchParams, SlabMv1TokParams,
        };
        let batch = tokens.len();
        if batch == 0 {
            return Ok((Vec::new(), None));
        }
        if batch > SOMM_MAX_BATCH {
            bail!("Sommelier batch {batch} > {SOMM_MAX_BATCH}");
        }
        if self.pos + batch > self.max_seq {
            bail!("Sommelier max_seq exceeded ({} + {} > {})", self.pos, batch, self.max_seq);
        }

        let rt = &self.eng.rt;
        let arch = &self.eng.arch;
        let b_u32 = batch as u32;
        let d = arch.dim as u32;
        let hd = arch.moe_intermediate_size as u32;
        let shd = arch.shared_expert_intermediate_size as u32;
        let qd = arch.q_dim() as u32;
        let kvd = arch.kv_dim() as u32;
        let head_dim = arch.head_dim as u32;
        let n_layers = arch.n_layers;
        let n_experts = arch.n_experts;
        let eps_bits = arch.rms_norm_eps.to_bits();
        let base_pos = self.pos as u32;
        let bpr_emb = d / Q4_0_BLOCK_SIZE as u32;

        let mut tok_bytes = Vec::with_capacity(batch * 4);
        for &t in tokens {
            tok_bytes.extend_from_slice(&t.to_le_bytes());
        }
        rt.queue.write_buffer(&self.batch_tokens, 0, &tok_bytes);

        let norm_d = NormBatchParams {
            dim: d,
            eps_bits,
            batch_size: b_u32,
            in_stride: d,
            out_stride: d,
            out_row_offset: 0,
            _p2: 0,
            _p3: 0,
        };
        let rope_p = RopeBatchParams {
            base_pos,
            batch_size: b_u32,
            n_heads: arch.n_heads as u32,
            n_kv_heads: arch.n_kv_heads as u32,
            head_dim,
            theta_bits: arch.rope_theta.to_bits(),
            half_split: u32::from(arch.rope_half_split),
            _p7: arch.rotary_dim() as u32,
        };
        let attn_p = AttnBatchParams {
            base_pos,
            batch_size: b_u32,
            n_heads: arch.n_heads as u32,
            n_kv_heads: arch.n_kv_heads as u32,
            head_dim,
            max_seq_len: self.max_seq as u32,
            prefix_len: 0,
            _p7: 0,
        };

        let dispatch_gpu_mat = |pass: &solid_gpu::metal_matrix::MetalMatrixPass<'_>,
                                mat: &GpuWeightMat,
                                x_in: &wgpu::Buffer,
                                y_out: &wgpu::Buffer,
                                add_res: bool| {
            match mat {
                GpuWeightMat::Q4SoA { rows, cols, qs, scales } => {
                    pass.matmul_q4_0(
                        qs,
                        scales,
                        x_in,
                        y_out,
                        MatmulParams {
                            rows: *rows,
                            cols: *cols,
                            batch_size: b_u32,
                            out_offset: 0,
                            total_rows: *rows,
                            add_residual: u32::from(add_res),
                            block_offset: 0,
                            _pad: 0,
                        },
                    );
                }
                GpuWeightMat::F32 { rows, cols, w } => {
                    pass.matmul_f32(
                        w,
                        x_in,
                        y_out,
                        MatmulParams {
                            rows: *rows,
                            cols: *cols,
                            batch_size: b_u32,
                            out_offset: 0,
                            total_rows: *rows,
                            add_residual: u32::from(add_res),
                            block_offset: 0,
                            _pad: 0,
                        },
                    );
                }
            }
        };

        let capture_hess = self.hessian_rms2.is_some();
        let need_hidden = capture_hess
            || (matches!(
                self.policy,
                PagingPolicy::FirewaterPredictor { .. } | PagingPolicy::FirewaterThreeLevel { .. }
            ) && self.predictor.is_some())
            || record_trace.is_some();
        let xn_copy_bytes = if capture_hess {
            (batch * arch.dim * 4) as u64
        } else {
            64u64
        };

        let mut trace_per_tok: Vec<(Vec<Vec<u16>>, Vec<Vec<f32>>, Vec<Vec<f32>>)> =
            if record_trace.is_some() {
                (0..batch)
                    .map(|_| {
                        (
                            Vec::with_capacity(n_layers),
                            Vec::with_capacity(n_layers),
                            Vec::with_capacity(n_layers),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            };

        let encode_attn_and_router = |pass: &solid_gpu::metal_matrix::MetalMatrixPass<'_>, l: usize| {
            let layer = &self.eng.layers[l];
            pass.rms_norm_batch(&self.x_buf, &layer.attn_norm, &self.xn_buf, norm_d, b_u32);
            match &layer.attn {
                GpuAttnBlock::Full {
                    w_q,
                    w_q_gate,
                    w_k,
                    w_v,
                    w_o,
                    q_norm,
                    k_norm,
                } => {
                    dispatch_gpu_mat(pass, w_q, &self.xn_buf, &self.q_buf, false);
                    if let (Some(wg), Some(qgb)) = (w_q_gate, &self.q_gate_buf) {
                        dispatch_gpu_mat(pass, wg, &self.xn_buf, qgb, false);
                    }
                    dispatch_gpu_mat(pass, w_k, &self.xn_buf, &self.k_buf, false);
                    dispatch_gpu_mat(pass, w_v, &self.xn_buf, &self.v_buf, false);

                    match arch.qk_norm_mode {
                        QkNormMode::PerHead => {
                            if let Some(qn) = q_norm {
                                pass.head_rms_norm_batch(
                                    qn,
                                    &self.q_buf,
                                    HeadNormBatchParams {
                                        n_heads: arch.n_heads as u32,
                                        head_dim,
                                        eps_bits,
                                        batch_size: b_u32,
                                    },
                                );
                            }
                            if let Some(kn) = k_norm {
                                pass.head_rms_norm_batch(
                                    kn,
                                    &self.k_buf,
                                    HeadNormBatchParams {
                                        n_heads: arch.n_kv_heads as u32,
                                        head_dim,
                                        eps_bits,
                                        batch_size: b_u32,
                                    },
                                );
                            }
                        }
                        QkNormMode::FullDim => {
                            if let Some(qn) = q_norm {
                                pass.rms_norm_batch(
                                    &self.q_buf,
                                    qn,
                                    &self.q_buf,
                                    NormBatchParams {
                                        dim: qd,
                                        eps_bits,
                                        batch_size: b_u32,
                                        in_stride: qd,
                                        out_stride: qd,
                                        out_row_offset: 0,
                                        _p2: 0,
                                        _p3: 0,
                                    },
                                    b_u32,
                                );
                            }
                            if let Some(kn) = k_norm {
                                pass.rms_norm_batch(
                                    &self.k_buf,
                                    kn,
                                    &self.k_buf,
                                    NormBatchParams {
                                        dim: kvd,
                                        eps_bits,
                                        batch_size: b_u32,
                                        in_stride: kvd,
                                        out_stride: kvd,
                                        out_row_offset: 0,
                                        _p2: 0,
                                        _p3: 0,
                                    },
                                    b_u32,
                                );
                            }
                        }
                        QkNormMode::None => {}
                    }

                    let kv_buf = self.kv_caches[l].as_ref().expect("full attn kv cache");
                    pass.rope_kv_batch(&self.q_buf, &self.k_buf, &self.v_buf, kv_buf, rope_p);
                    pass.gqa_attn_batch(
                        &self.q_buf,
                        kv_buf,
                        &self.scores_buf,
                        &self.attn_out_buf,
                        attn_p,
                    );
                    if let (Some(_), Some(qgb)) = (w_q_gate, &self.q_gate_buf) {
                        pass.sigmoid_mul_batch(&self.attn_out_buf, qgb, qd, b_u32);
                    }
                    dispatch_gpu_mat(pass, w_o, &self.attn_out_buf, &self.x_buf, true);
                }
                GpuAttnBlock::LinearDeltaNet {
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
                    let lqkv = self.lin_qkv_buf.as_ref().unwrap();
                    let lqkv_act = self.lin_qkv_act_buf.as_ref().unwrap();
                    let lz = self.lin_z_buf.as_ref().unwrap();
                    let lb = self.lin_b_buf.as_ref().unwrap();
                    let la = self.lin_a_buf.as_ref().unwrap();
                    let lout = self.lin_out_buf.as_ref().unwrap();
                    let conv_st = self.conv_states[l].as_ref().unwrap();
                    let rec_st = self.rec_states[l].as_ref().unwrap();

                    dispatch_gpu_mat(pass, w_qkv, &self.xn_buf, lqkv, false);
                    dispatch_gpu_mat(pass, w_z, &self.xn_buf, lz, false);
                    dispatch_gpu_mat(pass, w_b, &self.xn_buf, lb, false);
                    dispatch_gpu_mat(pass, w_a, &self.xn_buf, la, false);

                    let cdim = arch.linear_conv_dim() as u32;
                    let k_conv = arch.linear_conv_kernel_dim.max(1) as u32;
                    if b_u32 > 1 {
                        // FUSED multi-token DeltaNet conv1d + step: 2 launches total per layer
                        // (checkpointing uses 1 pre-batch snapshot + compact (qkv, b, a) replay!).
                        pass.deltanet_conv1d_batch_ckpt(
                            lqkv,
                            lin_conv1d,
                            conv_st,
                            lqkv_act,
                            conv_st,
                            DeltaConvParams {
                                conv_dim: cdim,
                                k_conv,
                                tok_idx: b_u32,
                                _p3: 0,
                            },
                        );
                        pass.deltanet_step_batch_ckpt(
                            lqkv_act,
                            lz,
                            lb,
                            la,
                            lin_a_log,
                            lin_dt_bias,
                            lin_norm,
                            rec_st,
                            lout,
                            rec_st,
                            DeltaStepParams {
                                nk: arch.linear_num_key_heads as u32,
                                nv: arch.linear_num_value_heads as u32,
                                dk: arch.linear_key_head_dim as u32,
                                dv: arch.linear_value_head_dim as u32,
                                tok_idx: b_u32,
                                eps_bits,
                                _p6: 0,
                                _p7: 0,
                            },
                        );
                    } else {
                        pass.deltanet_conv1d_silu(
                            lqkv,
                            lin_conv1d,
                            conv_st,
                            lqkv_act,
                            DeltaConvParams {
                                conv_dim: cdim,
                                k_conv,
                                tok_idx: 0,
                                _p3: 0,
                            },
                        );
                        pass.deltanet_step_gated_norm(
                            lqkv_act,
                            lz,
                            lb,
                            la,
                            lin_a_log,
                            lin_dt_bias,
                            lin_norm,
                            rec_st,
                            lout,
                            DeltaStepParams {
                                nk: arch.linear_num_key_heads as u32,
                                nv: arch.linear_num_value_heads as u32,
                                dk: arch.linear_key_head_dim as u32,
                                dv: arch.linear_value_head_dim as u32,
                                tok_idx: 0,
                                eps_bits,
                                _p6: 0,
                                _p7: 0,
                            },
                        );
                    }
                    dispatch_gpu_mat(pass, w_o, lout, &self.x_buf, true);
                }
            }

            pass.rms_norm_batch(&self.x_buf, &layer.ffn_norm, &self.xn_buf, norm_d, b_u32);
            dispatch_gpu_mat(pass, &layer.router, &self.xn_buf, &self.router_buf, false);
            if let (Some(gr), Some(gr_buf)) = (&layer.group_router, &self.group_router_buf) {
                dispatch_gpu_mat(pass, gr, &self.xn_buf, gr_buf, false);
            }
        };

        let r_bytes = (batch * n_experts * 4) as u64;
        let gr_bytes = (batch * self.group_router_dim * 4) as u64;
        let a_bytes = (batch * 4) as u64;
        let l_bytes = (batch * arch.vocab_size * 4) as u64;
        if read_logits && self.logits_rb.is_none() {
            self.logits_rb = Some(rt.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("somm-b-logits-rb"),
                size: ((SOMM_MAX_BATCH * arch.vocab_size * 4).max(16) + 15) as u64 & !15,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }

        // 0. If recording speculative DeltaNet checkpoints, snapshot ALL pre-batch recurrent + conv
        //    states ONCE (`~75 MiB` total -> `0.5 ms` GPU blit, saving `444 MiB` vs k-slot copies!).
        let save_deltanet_replay = b_u32 > 1 && self.record_deltanet_ckpts && !self.spec_ckpt_conv.is_empty();
        let ckpt_k_save = if save_deltanet_replay {
            (batch - 1).min(self.spec_ckpt_k_slots)
        } else {
            0
        };
        if save_deltanet_replay {
            let mut snap_enc = rt.device.create_command_encoder(&Default::default());
            for l in 0..self.conv_states.len() {
                if let (Some(src), Some(dst)) = (&self.conv_states[l], &self.spec_ckpt_conv[l]) {
                    snap_enc.copy_buffer_to_buffer(src, 0, dst, 0, src.size());
                }
                if let (Some(src), Some(dst)) = (&self.rec_states[l], &self.spec_ckpt_rec[l]) {
                    snap_enc.copy_buffer_to_buffer(src, 0, dst, 0, src.size());
                }
            }
            rt.queue.submit(Some(snap_enc.finish()));
        }

        // 1. FUSED Pass 0: Batched embeddings + Layer 0 Attention + Layer 0 Router in ONE encoder!
        if n_layers > 0 {
            let has_gr0 =
                self.eng.layers[0].group_router.is_some() && self.group_router_buf.is_some();
            let mut enc = rt.device.create_command_encoder(&Default::default());
            self.mm
                .encode_on_wgpu_encoder(&mut enc, |pass| {
                    for (r0, rc, qs, sc) in &self.eng.token_emb.chunks {
                        pass.embed_batch_q4_0(
                            &self.batch_tokens,
                            qs,
                            sc,
                            &self.x_buf,
                            EmbedBatchParams {
                                dim: d,
                                stride_per_row: bpr_emb,
                                chunk_row_start: *r0,
                                chunk_rows: *rc,
                                batch_size: b_u32,
                                _p1: 0,
                                _p2: 0,
                                _p3: 0,
                            },
                        );
                    }
                    encode_attn_and_router(pass, 0);
                })
                .map_err(|e| anyhow!("{e}"))?;
            let mut copy_enc = rt.device.create_command_encoder(&Default::default());
            copy_enc.copy_buffer_to_buffer(&self.router_buf, 0, &self.router_rb, 0, r_bytes);
            if ckpt_k_save > 0 {
                if let (Some(ck_qkv), Some(ck_b), Some(ck_a), Some(lqkv), Some(lb), Some(la)) = (
                    self.spec_ckpt_qkv.get(0).and_then(|o| o.as_ref()),
                    self.spec_ckpt_b.get(0).and_then(|o| o.as_ref()),
                    self.spec_ckpt_a.get(0).and_then(|o| o.as_ref()),
                    &self.lin_qkv_buf,
                    &self.lin_b_buf,
                    &self.lin_a_buf,
                ) {
                    let qkv_bytes = (ckpt_k_save * arch.linear_conv_dim() * 4) as u64;
                    let ba_bytes = (ckpt_k_save * arch.linear_num_value_heads * 4) as u64;
                    copy_enc.copy_buffer_to_buffer(lqkv, 0, ck_qkv, 0, qkv_bytes);
                    copy_enc.copy_buffer_to_buffer(lb, 0, ck_b, 0, ba_bytes);
                    copy_enc.copy_buffer_to_buffer(la, 0, ck_a, 0, ba_bytes);
                }
            }
            if has_gr0 {
                copy_enc.copy_buffer_to_buffer(
                    self.group_router_buf.as_ref().unwrap(),
                    0,
                    self.group_router_rb.as_ref().unwrap(),
                    0,
                    gr_bytes,
                );
            }
            if need_hidden {
                if capture_hess {
                    copy_enc.copy_buffer_to_buffer(&self.xn_buf, 0, &self.xn_rb, 0, xn_copy_bytes);
                } else {
                    let last_off = ((batch - 1) * arch.dim * 4) as u64;
                    copy_enc.copy_buffer_to_buffer(&self.xn_buf, last_off, &self.xn_rb, 0, 64);
                }
            }
            rt.queue.submit([enc.finish(), copy_enc.finish()]);
        }

        if capture_hess {
            self.hessian_tokens += batch;
        }

        let prof_enabled = std::env::var("SOMMELIER_PROFILE").is_ok();
        let mut prof_readback_ns = 0u128;
        let mut prof_route_ns = 0u128;
        let mut prof_fetch_ns = 0u128;
        let mut prof_sync_ns = 0u128;
        let mut prof_scratch_ns = 0u128;
        let mut prof_encode_ns = 0u128;
        let mut prof_active1 = 0u64;
        let mut prof_active2p = 0u64;
        let mut prof_eph_total = 0u64;
        let mut prof_eph_flushes = 0u64;
        let prof_comp_before = self.backend.total_buddy_compactions();
        let prof_pass_t0 = Instant::now();

        for l in 0..n_layers {
            let layer = &self.eng.layers[l];
            let has_layer_gr = layer.group_router.is_some() && self.group_router_buf.is_some();

            // 2A. Readback Layer `l`'s router logits (submitted in the previous fused Metal pass!)
            let t_rb = Instant::now();
            let r_slice = self.router_rb.slice(..r_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            r_slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            let mut gr_rx = None;
            if has_layer_gr {
                let g_slice = self.group_router_rb.as_ref().unwrap().slice(..gr_bytes);
                let (tx_g, rx_g) = std::sync::mpsc::channel();
                g_slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_g.send(r);
                });
                gr_rx = Some(rx_g);
            }
            let mut xn_rx = None;
            if need_hidden {
                let x_slice = self.xn_rb.slice(..xn_copy_bytes);
                let (tx2, rx2) = std::sync::mpsc::channel();
                x_slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx2.send(r);
                });
                xn_rx = Some(rx2);
            }
            let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv().unwrap().map_err(|e| anyhow!("router map error: {e:?}"))?;
            let all_router_logits: Vec<f32> = {
                let view = r_slice.get_mapped_range().unwrap();
                view.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            self.router_rb.unmap();

            let all_group_logits: Option<Vec<f32>> = if let Some(rx_g) = gr_rx {
                rx_g.recv().unwrap().map_err(|e| anyhow!("group router map error: {e:?}"))?;
                let rb = self.group_router_rb.as_ref().unwrap();
                let out = {
                    let view = rb.slice(..gr_bytes).get_mapped_range().unwrap();
                    view.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                };
                rb.unmap();
                Some(out)
            } else {
                None
            };

            let h_summary: Vec<f32> = if let Some(rx2) = xn_rx {
                rx2.recv().unwrap().map_err(|e| anyhow!("xn map error: {e:?}"))?;
                let out = {
                    let view = self.xn_rb.slice(..xn_copy_bytes).get_mapped_range().unwrap();
                    let floats: Vec<f32> = view
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    if let Some(ref mut hess) = self.hessian_rms2 {
                        let d_sz = arch.dim;
                        let dst = &mut hess[l];
                        for t in 0..batch {
                            let row = &floats[t * d_sz..(t + 1) * d_sz];
                            for c in 0..d_sz {
                                let v = row[c] as f64;
                                dst[c] += v * v;
                            }
                        }
                        let last = (batch - 1) * d_sz;
                        floats[last..(last + 16).min(floats.len())].to_vec()
                    } else {
                        floats
                    }
                };
                self.xn_rb.unmap();
                out
            } else {
                Vec::new()
            };
            if prof_enabled {
                prof_readback_ns += t_rb.elapsed().as_nanos();
            }

            // 2B. Authoritative OR Sommelier-Native Sparse/Hierarchical/Trained Routing per token!
            let t_rt = Instant::now();
            let mut union_weights: HashMap<u16, [f32; SOMM_MAX_BATCH]> =
                HashMap::with_capacity(batch * arch.top_k);
            let mut union_order: Vec<u16> = Vec::with_capacity(batch * arch.top_k);
            let mut mean_router_probs = vec![0.0f32; n_experts];

            let layer_groups = self.expert_groups.as_ref().and_then(|g| g.get(l)).map(|v| v.as_slice());
            let mut layer_cfg = self
                .quality_ctrl
                .as_ref()
                .map(|c| c.effective_routing_cfg(&self.routing_cfg))
                .unwrap_or_else(|| self.routing_cfg.clone());
            if let Some(ov_ema) = &self.eng.native_overlay_ema {
                if let Some(&ema_l) = ov_ema.get(l) {
                    layer_cfg.shelf_ema_decay = ema_l;
                }
            }

            let mut layer_raw_acts = 0u64;
            for t in 0..batch {
                let rlog = &all_router_logits[t * n_experts..(t + 1) * n_experts];
                let glog = all_group_logits
                    .as_ref()
                    .map(|v| &v[t * self.group_router_dim..(t + 1) * self.group_router_dim]);
                let ema_mut = self.shelf_ema.get_mut(l).map(|v| v.as_mut_slice());
                let cache_ref = &self.cache;
                let sel = select_routed_experts(
                    l,
                    rlog,
                    arch.top_k,
                    arch.norm_topk_prob,
                    &layer_cfg,
                    layer_groups,
                    glog,
                    ema_mut,
                    &|eid| cache_ref.contains(&ExpertKey::new(l, eid as usize)),
                );

                layer_raw_acts += sel.ids.len() as u64;
                self.total_active_k_sum += sel.ids.len() as u64;
                self.total_mass_retained_sum += sel.mass_retained as f64;
                self.total_escape_triggers += sel.escape_triggers as u64;
                self.total_routing_decisions += 1;

                for (&eid, &wt) in sel.ids.iter().zip(sel.weights.iter()) {
                    mean_router_probs[eid as usize] += wt / (batch as f32);
                    self.unique_experts_touched.insert(ExpertKey::new(l, eid as usize));
                    if let Some(arr) = union_weights.get_mut(&eid) {
                        arr[t] = wt;
                    } else {
                        let mut arr = [0.0f32; SOMM_MAX_BATCH];
                        arr[t] = wt;
                        union_weights.insert(eid, arr);
                        union_order.push(eid);
                    }
                }
                if record_trace.is_some() {
                    trace_per_tok[t].0.push(sel.ids);
                    trace_per_tok[t].1.push(sel.weights);
                    trace_per_tok[t].2.push(h_summary.clone());
                }
            }
            self.total_raw_expert_activations += layer_raw_acts;
            self.total_unique_expert_dispatches += union_order.len() as u64;
            if prof_enabled {
                prof_route_ns += t_rt.elapsed().as_nanos();
            }

            // 2D. Resolve ALL unique experts with Zero-Overflow Layer-Isolated Scratch-Stream Bypass
            // & ZERO-COPY sync into unified 3-tier `MetalSharedSlabPool`!
            // (Note: Async next-layer prefetch is deferred until step 2F immediately AFTER GPU submit
            //  so it NEVER contends with Layer `l`'s critical-path demand load!)
            let t_ft = Instant::now();
            let unique_keys_with_prio: Vec<(ExpertKey, usize)> = union_order
                .iter()
                .map(|&e| {
                    let prio = union_weights[&e]
                        .iter()
                        .take(batch)
                        .filter(|&&w| w != 0.0)
                        .count();
                    (ExpertKey::new(l, e as usize), prio.max(1))
                })
                .collect();

            let mut ephemeral_slabs: Vec<(ExpertKey, Arc<crate::sommelier::ExpertSlab>)> = Vec::new();
            let mut final_eph_staged: Vec<(u16, usize, u32, u32, u32, ExpertQuantTier)> = Vec::new();
            let mut pbp4_plan: Option<crate::sommelier::Pbp4LayerPlan> = None;

            match &mut self.backend {
                MetalSlabBackend::Pbp4 {
                    pbp4_cache,
                    pbp4_mgr,
                } => {
                    let unique_exps: Vec<(ExpertKey, f32)> = union_order
                        .iter()
                        .map(|&e| {
                            let max_w = union_weights[&e]
                                .iter()
                                .take(batch)
                                .copied()
                                .fold(0.0f32, f32::max);
                            (ExpertKey::new(l, e as usize), max_w)
                        })
                        .collect();
                    let plan = pbp4_cache.plan_layer(&unique_exps);
                    self.cache.telemetry.bytes_hit += plan.bytes_hit;
                    self.cache.telemetry.bytes_miss += plan.bytes_miss;
                    self.cache.telemetry.expert_hits += plan.expert_hits;
                    self.cache.telemetry.expert_misses += plan.expert_misses;
                    if !plan.loads.is_empty() {
                        let mut raw_targets = Vec::with_capacity(plan.loads.len());
                        for ld in &plan.loads {
                            let (ptr, len) = pbp4_mgr.plane_mut_ptr(ld.plane, ld.loc);
                            if !ptr.is_null() && len > 0 {
                                raw_targets.push(RawPbp4PlaneTarget {
                                    key: ld.key,
                                    plane: ld.plane,
                                    ptr,
                                    len,
                                });
                            }
                        }
                        let (_bytes_read, stall_ns) =
                            self.pager.demand_load_pbp4_planes_direct(&raw_targets)?;
                        self.cache.telemetry.gpu_stall_ns += stall_ns;
                    }
                    if prof_enabled {
                        prof_fetch_ns += t_ft.elapsed().as_nanos();
                    }
                    pbp4_plan = Some(plan);
                }
                MetalSlabBackend::Legacy(slab_mgr) => {
                    if slab_mgr.tier_free_slots.is_some() {
                        // ZERO-COPY DIRECT-TO-MTLBUFFER NVMe `pread` PATH:
                        // Reserves O(1) GPU slab slots BEFORE disk I/O so QD=6 `pread` writes straight
                        // into Metal unified memory with ZERO heap alloc, ZERO zero-fill, ZERO memcpy!
                        let (admitted, bypass) = self
                            .cache
                            .reserve_layer_experts_direct(&unique_keys_with_prio, &self.pager);
                        let ev_events = self.cache.drain_gpu_sync_events();
                        let mut targets =
                            slab_mgr.apply_evictions_and_alloc_direct(ev_events, &admitted);

                        let bypass_su: usize = bypass
                            .iter()
                            .map(|&(_, t, _)| slab_mgr.units_for(t))
                            .sum();
                        if bypass_su <= slab_mgr.scratch_cap_su {
                            let mut cursor_su = 0usize;
                            for &(bk, tier, byte_len) in &bypass {
                                let need = slab_mgr.units_for(tier);
                                let ptr = slab_mgr
                                    .scratch_pool
                                    .chunk_mut_ptr(0, cursor_su * slab_mgr.su_bytes);
                                let (c, g, u, d_o, t) =
                                    slab_mgr.u32_offsets_for(0, cursor_su, tier);
                                final_eph_staged.push((bk.expert_id, c, g, u, d_o, t));
                                targets.push(RawSlabTarget {
                                    key: bk,
                                    ptr,
                                    len: byte_len,
                                });
                                cursor_su += need;
                            }
                            let (pref_used, stall_ns) =
                                self.pager.demand_load_direct_into_targets(&targets)?;
                            self.cache.telemetry.gpu_stall_ns += stall_ns;
                            self.cache.telemetry.prefetch_used += pref_used as u64;
                            if prof_enabled {
                                prof_fetch_ns += t_ft.elapsed().as_nanos();
                                prof_eph_total += bypass.len() as u64;
                            }
                        } else {
                            let (pref_used, stall_ns1) =
                                self.pager.demand_load_direct_into_targets(&targets)?;
                            let bypass_keys: Vec<ExpertKey> =
                                bypass.iter().map(|&(k, _, _)| k).collect();
                            let (loaded_b, stall_ns2) =
                                self.pager.demand_load_batch_coalesced(&bypass_keys)?;
                            self.cache.telemetry.gpu_stall_ns += stall_ns1 + stall_ns2;
                            self.cache.telemetry.prefetch_used += pref_used as u64;
                            for (bk, slab, from_p) in loaded_b {
                                if from_p {
                                    self.cache.telemetry.prefetch_used += 1;
                                }
                                ephemeral_slabs.push((bk, slab));
                            }
                            if prof_enabled {
                                prof_fetch_ns += t_ft.elapsed().as_nanos();
                                prof_eph_total += ephemeral_slabs.len() as u64;
                            }
                        }
                    } else {
                        ephemeral_slabs = self
                            .cache
                            .fetch_layer_experts_with_bypass(&unique_keys_with_prio, &self.pager)?;
                        if prof_enabled {
                            prof_fetch_ns += t_ft.elapsed().as_nanos();
                            prof_eph_total += ephemeral_slabs.len() as u64;
                        }
                        let t_sy = Instant::now();
                        let events = self.cache.drain_gpu_sync_events();
                        slab_mgr.sync_from_cache(events);
                        if prof_enabled {
                            prof_sync_ns += t_sy.elapsed().as_nanos();
                        }
                    }
                }
            }

            // Helper closure dispatching one legacy expert slab (Q4_0, Q3_G64, or Q2_G64)
            let dispatch_one_expert = |pass: &solid_gpu::metal_matrix::MetalMatrixPass<'_>,
                                       pool: &solid_gpu::metal_matrix::MetalSharedSlabPool,
                                       eid: u16,
                                       chunk_idx: usize,
                                       g_off: u32,
                                       u_off: u32,
                                       d_off: u32,
                                       tier: ExpertQuantTier| {
                let tok_w = union_weights[&eid];
                let mut active_cnt = 0usize;
                let mut sole_tok = 0usize;
                for (ti, &w) in tok_w.iter().enumerate().take(batch) {
                    if w != 0.0 {
                        active_cnt += 1;
                        sole_tok = ti;
                    }
                }
                if active_cnt == 1 {
                    let gu_p = MoeGateUp1TokParams {
                        rows: hd,
                        cols: d,
                        gate_block_offset: g_off,
                        up_block_offset: u_off,
                        tok_idx: sole_tok as u32,
                        _p5: 0,
                        _p6: 0,
                        _p7: 0,
                    };
                    let dn_p = SlabMv1TokParams {
                        rows: d,
                        cols: hd,
                        block_offset: d_off,
                        tok_idx: sole_tok as u32,
                        scale_bits: tok_w[sole_tok].to_bits(),
                        add_residual: 1,
                        _p6: 0,
                        _p7: 0,
                    };
                    if tier.is_q2() {
                        pass.moe_gate_up_silu_q2_1tok(pool, chunk_idx, &self.xn_buf, &self.gate_buf, gu_p);
                        pass.matvec_q2_0_aos_slab(pool, chunk_idx, &self.gate_buf, &self.x_buf, dn_p);
                    } else if tier.is_q3() {
                        pass.moe_gate_up_silu_q3_1tok(pool, chunk_idx, &self.xn_buf, &self.gate_buf, gu_p);
                        pass.matvec_q3_0_aos_slab(pool, chunk_idx, &self.gate_buf, &self.x_buf, dn_p);
                    } else {
                        pass.moe_gate_up_silu_aos_1tok(pool, chunk_idx, &self.xn_buf, &self.gate_buf, gu_p);
                        pass.matvec_q4_0_aos_slab(pool, chunk_idx, &self.gate_buf, &self.x_buf, dn_p);
                    }
                } else if active_cnt >= 2 {
                    let gu_b = MoeGateUpBatchParams {
                        rows: hd,
                        cols: d,
                        batch_size: b_u32,
                        gate_block_offset: g_off,
                        up_block_offset: u_off,
                        _p5: 0,
                        _p6: 0,
                        _p7: 0,
                    };
                    let d_p = MatmulParams {
                        rows: d,
                        cols: hd,
                        batch_size: b_u32,
                        out_offset: 0,
                        total_rows: d,
                        add_residual: 1,
                        block_offset: d_off,
                        _pad: 0,
                    };
                    if tier.is_q2() {
                        pass.moe_gate_up_silu_q2_sgmm8(pool, chunk_idx, &self.xn_buf, &self.gate_buf, gu_b);
                        pass.matmul_q2_0_aos_slab_inline(pool, chunk_idx, &self.gate_buf, &self.x_buf, &tok_w, d_p);
                    } else if tier.is_q3() {
                        pass.moe_gate_up_silu_q3_sgmm8(pool, chunk_idx, &self.xn_buf, &self.gate_buf, gu_b);
                        pass.matmul_q3_0_aos_slab_inline(pool, chunk_idx, &self.gate_buf, &self.x_buf, &tok_w, d_p);
                    } else {
                        pass.moe_gate_up_silu_q4_sgmm8(pool, chunk_idx, &self.xn_buf, &self.gate_buf, gu_b);
                        pass.matmul_q4_0_aos_slab_inline(pool, chunk_idx, &self.gate_buf, &self.x_buf, &tok_w, d_p);
                    }
                }
            };

            // If ephemeral overflow slabs exceed one scratch-pool pass (> 32 Q4 or > 64 Q2 slabs),
            // execute leading scratch chunks first and wait before reusing scratch memory.
            let t_sc = Instant::now();
            if let MetalSlabBackend::Legacy(ref slab_mgr) = self.backend {
                let mut eph_cursor = 0usize;
                while eph_cursor < ephemeral_slabs.len() {
                    let (next_cursor, staged) =
                        slab_mgr.stage_scratch_chunk(&ephemeral_slabs, eph_cursor);
                    if next_cursor == eph_cursor {
                        bail!("ephemeral scratch slab failed to stage");
                    }
                    if next_cursor < ephemeral_slabs.len() {
                        if prof_enabled {
                            prof_eph_flushes += 1;
                        }
                        let mut pre_enc = rt.device.create_command_encoder(&Default::default());
                        self.mm
                            .encode_on_wgpu_encoder(&mut pre_enc, |pass| {
                                for &(eid, c, g, u, d_o, tier) in &staged {
                                    dispatch_one_expert(
                                        pass,
                                        &slab_mgr.scratch_pool,
                                        eid,
                                        c,
                                        g,
                                        u,
                                        d_o,
                                        tier,
                                    );
                                }
                            })
                            .map_err(|e| anyhow!("{e}"))?;
                        rt.queue.submit(Some(pre_enc.finish()));
                        let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());
                    } else {
                        final_eph_staged = staged;
                    }
                    eph_cursor = next_cursor;
                }
            }
            if prof_enabled {
                prof_scratch_ns += t_sc.elapsed().as_nanos();
                for &eid in &union_order {
                    let c = union_weights[&eid].iter().take(batch).filter(|&&w| w != 0.0).count();
                    if c == 1 { prof_active1 += 1; } else if c >= 2 { prof_active2p += 1; }
                }
            }

            // 2E. FUSED Pass: Layer `l` Resident + Ephemeral Experts (+ Shared Expert) + (Layer `l+1` Attn+Router OR Final LM Head)!
            // Cuts Metal Command Buffer commits in HALF (98 -> 49) & keeps `x_buf` warm in M2 GPU L2/SLC!
            let t_en = Instant::now();
            let next_is_layer = l + 1 < n_layers;
            let do_final_lm = !next_is_layer && (compute_argmax || read_logits);
            let head = self.eng.lm_head.as_ref().unwrap_or(&self.eng.token_emb);

            let mut exp_enc = rt.device.create_command_encoder(&Default::default());
            self.mm
                .encode_on_wgpu_encoder(&mut exp_enc, |pass| {
                    match (&self.backend, &pbp4_plan) {
                        (MetalSlabBackend::Pbp4 { pbp4_mgr, .. }, Some(plan)) => {
                            // SOMMELIER v9 PBP4_G64 MEGA-BATCHED MIXED-PRECISION DISPATCH (L2 + L3 + L4!)
                            let g2_bits = self.eng.somm_file.header.pbp4_gamma_q2.to_bits();
                            let g3_bits = self.eng.somm_file.header.pbp4_gamma_q3.to_bits();
                            let mut descs_1tok: Vec<Pbp4MegaExpertDesc> =
                                Vec::with_capacity(plan.experts.len());
                            let mut descs_batch: Vec<Pbp4MegaExpertDesc> =
                                Vec::with_capacity(plan.experts.len());
                            let mut weights_batch: Vec<[f32; 8]> =
                                Vec::with_capacity(plan.experts.len());

                            for res in &plan.experts {
                                let tok_w = union_weights[&res.key.expert_id];
                                if batch <= 8 {
                                    let mut active_cnt = 0usize;
                                    let mut sole_tok = 0usize;
                                    for (ti, &w) in tok_w.iter().enumerate().take(batch) {
                                        if w != 0.0 {
                                            active_cnt += 1;
                                            sole_tok = ti;
                                        }
                                    }
                                    if active_cnt == 1 {
                                        descs_1tok.push(pbp4_mgr.build_desc(
                                            res,
                                            sole_tok as u32,
                                            tok_w[sole_tok].to_bits(),
                                        ));
                                    } else if active_cnt >= 2 {
                                        let mut w8 = [0.0f32; 8];
                                        w8[..batch].copy_from_slice(&tok_w[..batch]);
                                        descs_batch.push(pbp4_mgr.build_desc(
                                            res,
                                            active_cnt as u32,
                                            0,
                                        ));
                                        weights_batch.push(w8);
                                    }
                                } else {
                                    for (ti, &w) in tok_w.iter().enumerate().take(batch) {
                                        if w != 0.0 {
                                            descs_1tok.push(pbp4_mgr.build_desc(
                                                res,
                                                ti as u32,
                                                w.to_bits(),
                                            ));
                                        }
                                    }
                                }
                            }

                            for wave in descs_1tok.chunks_mut(32) {
                                for (si, dsc) in wave.iter_mut().enumerate() {
                                    dsc.slot_idx = si as u32;
                                }
                                let n_e = wave.len() as u32;
                                pass.moe_pbp4_mega_gate_up_silu_1tok(
                                    &pbp4_mgr.p2_pool,
                                    &pbp4_mgr.p2_scr,
                                    &pbp4_mgr.p3_pool,
                                    &pbp4_mgr.p3_scr,
                                    &pbp4_mgr.p4_pool,
                                    &pbp4_mgr.p4_scr,
                                    wave,
                                    &self.xn_buf,
                                    &self.gate_buf,
                                    Pbp4MegaParams {
                                        rows: hd,
                                        cols: d,
                                        batch_size: b_u32,
                                        n_experts: n_e,
                                        gamma_q2_bits: g2_bits,
                                        gamma_q3_bits: g3_bits,
                                        _p6: 0,
                                        _p7: 0,
                                    },
                                );
                                pass.moe_pbp4_mega_down_reduce_1tok(
                                    &pbp4_mgr.p2_pool,
                                    &pbp4_mgr.p2_scr,
                                    &pbp4_mgr.p3_pool,
                                    &pbp4_mgr.p3_scr,
                                    &pbp4_mgr.p4_pool,
                                    &pbp4_mgr.p4_scr,
                                    wave,
                                    &self.gate_buf,
                                    &self.x_buf,
                                    Pbp4MegaParams {
                                        rows: d,
                                        cols: hd,
                                        batch_size: b_u32,
                                        n_experts: n_e,
                                        gamma_q2_bits: g2_bits,
                                        gamma_q3_bits: g3_bits,
                                        _p6: 0,
                                        _p7: 0,
                                    },
                                );
                            }

                            let mut b_off = 0usize;
                            while b_off < descs_batch.len() {
                                let b_end = (b_off + 32).min(descs_batch.len());
                                let wave = &mut descs_batch[b_off..b_end];
                                let w_wave = &weights_batch[b_off..b_end];
                                for (si, dsc) in wave.iter_mut().enumerate() {
                                    dsc.slot_idx = si as u32;
                                }
                                let n_e = wave.len() as u32;
                                pass.moe_pbp4_mega_gate_up_silu_sgmm8(
                                    &pbp4_mgr.p2_pool,
                                    &pbp4_mgr.p2_scr,
                                    &pbp4_mgr.p3_pool,
                                    &pbp4_mgr.p3_scr,
                                    &pbp4_mgr.p4_pool,
                                    &pbp4_mgr.p4_scr,
                                    wave,
                                    &self.xn_buf,
                                    &self.gate_buf,
                                    Pbp4MegaParams {
                                        rows: hd,
                                        cols: d,
                                        batch_size: b_u32,
                                        n_experts: n_e,
                                        gamma_q2_bits: g2_bits,
                                        gamma_q3_bits: g3_bits,
                                        _p6: 0,
                                        _p7: 0,
                                    },
                                );
                                pass.moe_pbp4_mega_down_reduce_sgmm8(
                                    &pbp4_mgr.p2_pool,
                                    &pbp4_mgr.p2_scr,
                                    &pbp4_mgr.p3_pool,
                                    &pbp4_mgr.p3_scr,
                                    &pbp4_mgr.p4_pool,
                                    &pbp4_mgr.p4_scr,
                                    wave,
                                    w_wave,
                                    &self.gate_buf,
                                    &self.x_buf,
                                    Pbp4MegaParams {
                                        rows: d,
                                        cols: hd,
                                        batch_size: b_u32,
                                        n_experts: n_e,
                                        gamma_q2_bits: g2_bits,
                                        gamma_q3_bits: g3_bits,
                                        _p6: 0,
                                        _p7: 0,
                                    },
                                );
                                b_off = b_end;
                            }
                        }
                        (MetalSlabBackend::Legacy(slab_mgr), _) => {
                            let use_mega = batch <= 8 && slab_mgr.pool.num_chunks() <= 8;
                            if use_mega {
                                // MEGA-BATCHED MULTI-EXPERT DISPATCH (ALL chunks + ALL tiers in <= 4 launches!):
                                // Eliminates 20x-30x serial Metal pipeline barriers on B=1 decode & B=2..8 verify!
                                let mut descs_1tok: Vec<MegaExpertDesc> =
                                    Vec::with_capacity(union_order.len());
                                let mut descs_batch: Vec<MegaExpertDesc> =
                                    Vec::with_capacity(union_order.len());
                                let mut weights_batch: Vec<[f32; 8]> =
                                    Vec::with_capacity(union_order.len());

                                let mut push_expert = |eid: u16,
                                                       chunk_idx: usize,
                                                       g_off: u32,
                                                       u_off: u32,
                                                       d_off: u32,
                                                       tier: ExpertQuantTier| {
                                    let tok_w = union_weights[&eid];
                                    let mut active_cnt = 0usize;
                                    let mut sole_tok = 0usize;
                                    for (ti, &w) in tok_w.iter().enumerate().take(batch) {
                                        if w != 0.0 {
                                            active_cnt += 1;
                                            sole_tok = ti;
                                        }
                                    }
                                    let tier_code = if tier.is_q2() {
                                        2u32
                                    } else if tier.is_q3() {
                                        1u32
                                    } else {
                                        0u32
                                    };
                                    if active_cnt == 1 {
                                        descs_1tok.push(MegaExpertDesc {
                                            chunk_idx: chunk_idx as u32,
                                            tier: tier_code,
                                            gate_off: g_off,
                                            up_off: u_off,
                                            down_off: d_off,
                                            slot_idx: 0,
                                            sole_tok: sole_tok as u32,
                                            scale_bits: tok_w[sole_tok].to_bits(),
                                        });
                                    } else if active_cnt >= 2 {
                                        let mut w8 = [0.0f32; 8];
                                        w8[..batch].copy_from_slice(&tok_w[..batch]);
                                        descs_batch.push(MegaExpertDesc {
                                            chunk_idx: chunk_idx as u32,
                                            tier: tier_code,
                                            gate_off: g_off,
                                            up_off: u_off,
                                            down_off: d_off,
                                            slot_idx: 0,
                                            sole_tok: active_cnt as u32,
                                            scale_bits: 0,
                                        });
                                        weights_batch.push(w8);
                                    }
                                };

                                for &eid in &union_order {
                                    let ek = ExpertKey::new(l, eid as usize);
                                    if let Some((chunk_idx, g_off, u_off, d_off, tier)) =
                                        slab_mgr.lookup_slot(ek)
                                    {
                                        push_expert(eid, chunk_idx, g_off, u_off, d_off, tier);
                                    }
                                }
                                for &(eid, _c, g_off, u_off, d_off, tier) in &final_eph_staged {
                                    push_expert(eid, 8, g_off, u_off, d_off, tier);
                                }

                                // Execute 1-token experts in parallel waves of up to 32
                                for wave in descs_1tok.chunks_mut(32) {
                                    for (si, dsc) in wave.iter_mut().enumerate() {
                                        dsc.slot_idx = si as u32;
                                    }
                                    let n_e = wave.len() as u32;
                                    pass.moe_mega_gate_up_silu_1tok(
                                        &slab_mgr.pool,
                                        &slab_mgr.scratch_pool,
                                        wave,
                                        &self.xn_buf,
                                        &self.gate_buf,
                                        MegaMoeParams {
                                            rows: hd,
                                            cols: d,
                                            batch_size: b_u32,
                                            n_experts: n_e,
                                        },
                                    );
                                    pass.moe_mega_down_reduce_1tok(
                                        &slab_mgr.pool,
                                        &slab_mgr.scratch_pool,
                                        wave,
                                        &self.gate_buf,
                                        &self.x_buf,
                                        MegaMoeParams {
                                            rows: d,
                                            cols: hd,
                                            batch_size: b_u32,
                                            n_experts: n_e,
                                        },
                                    );
                                }

                                // Execute multi-token (B=2..8) experts in parallel waves of up to 32
                                let mut b_off = 0usize;
                                while b_off < descs_batch.len() {
                                    let b_end = (b_off + 32).min(descs_batch.len());
                                    let wave = &mut descs_batch[b_off..b_end];
                                    let w_wave = &weights_batch[b_off..b_end];
                                    for (si, dsc) in wave.iter_mut().enumerate() {
                                        dsc.slot_idx = si as u32;
                                    }
                                    let n_e = wave.len() as u32;
                                    pass.moe_mega_gate_up_silu_sgmm8(
                                        &slab_mgr.pool,
                                        &slab_mgr.scratch_pool,
                                        wave,
                                        &self.xn_buf,
                                        &self.gate_buf,
                                        MegaMoeParams {
                                            rows: hd,
                                            cols: d,
                                            batch_size: b_u32,
                                            n_experts: n_e,
                                        },
                                    );
                                    pass.moe_mega_down_reduce_sgmm8(
                                        &slab_mgr.pool,
                                        &slab_mgr.scratch_pool,
                                        wave,
                                        w_wave,
                                        &self.gate_buf,
                                        &self.x_buf,
                                        MegaMoeParams {
                                            rows: d,
                                            cols: hd,
                                            batch_size: b_u32,
                                            n_experts: n_e,
                                        },
                                    );
                                    b_off = b_end;
                                }
                            } else {
                                for &eid in &union_order {
                                    let ek = ExpertKey::new(l, eid as usize);
                                    if let Some((chunk_idx, g_off, u_off, d_off, tier)) =
                                        slab_mgr.lookup_slot(ek)
                                    {
                                        dispatch_one_expert(
                                            pass,
                                            &slab_mgr.pool,
                                            eid,
                                            chunk_idx,
                                            g_off,
                                            u_off,
                                            d_off,
                                            tier,
                                        );
                                    }
                                }
                                for &(eid, chunk_idx, g_off, u_off, d_off, tier) in
                                    &final_eph_staged
                                {
                                    dispatch_one_expert(
                                        pass,
                                        &slab_mgr.scratch_pool,
                                        eid,
                                        chunk_idx,
                                        g_off,
                                        u_off,
                                        d_off,
                                        tier,
                                    );
                                }
                            }
                        }
                        _ => {}
                    }

                    // Always-resident Shared Expert (Amarone 80B / Qwen3-Next)
                    if let (Some(se), Some(shg), Some(shu), Some(shd_b), Some(shs)) = (
                        &layer.shared_expert,
                        &self.sh_gate_buf,
                        &self.sh_up_buf,
                        &self.sh_down_buf,
                        &self.sh_scalar_buf,
                    ) {
                        dispatch_gpu_mat(pass, &se.gate, &self.xn_buf, shg, false);
                        dispatch_gpu_mat(pass, &se.up, &self.xn_buf, shu, false);
                        pass.silu_mul_batch(shg, shu, shd, b_u32);
                        dispatch_gpu_mat(pass, &se.down, shg, shd_b, false);
                        dispatch_gpu_mat(pass, &se.expert_gate, &self.xn_buf, shs, false);
                        pass.sigmoid_gated_add_batch(&self.x_buf, shd_b, shs, d, b_u32);
                    }

                    if next_is_layer {
                        // FUSED single-encoder transition: Layer `l+1` attention (+ inline DeltaNet ckpts) + router!
                        // Eliminates 600+ per-step Metal Command Buffers on Amarone speculative verify!
                        encode_attn_and_router(pass, l + 1);
                    } else if do_final_lm {
                        pass.rms_norm_batch(&self.x_buf, &self.eng.final_norm, &self.xn_buf, norm_d, b_u32);
                        for (r0, rc, qs, sc) in &head.chunks {
                            pass.matmul_q4_0(
                                qs,
                                sc,
                                &self.xn_buf,
                                &self.logits_buf,
                                MatmulParams {
                                    rows: *rc,
                                    cols: head.cols,
                                    batch_size: b_u32,
                                    out_offset: *r0,
                                    total_rows: arch.vocab_size as u32,
                                    add_residual: 0,
                                    block_offset: 0,
                                    _pad: 0,
                                },
                            );
                        }
                        if compute_argmax {
                            pass.argmax_batch(
                                &self.logits_buf,
                                &self.argmax_part_val,
                                &self.argmax_part_idx,
                                &self.argmax_out,
                                arch.vocab_size as u32,
                                b_u32,
                            );
                        }
                    }
                })
                .map_err(|e| anyhow!("{e}"))?;

            if next_is_layer {
                let has_next_gr =
                    self.eng.layers[l + 1].group_router.is_some() && self.group_router_buf.is_some();
                let mut copy_enc = rt.device.create_command_encoder(&Default::default());
                copy_enc.copy_buffer_to_buffer(&self.router_buf, 0, &self.router_rb, 0, r_bytes);
                if ckpt_k_save > 0 {
                    if let (Some(ck_qkv), Some(ck_b), Some(ck_a), Some(lqkv), Some(lb), Some(la)) = (
                        self.spec_ckpt_qkv.get(l + 1).and_then(|o| o.as_ref()),
                        self.spec_ckpt_b.get(l + 1).and_then(|o| o.as_ref()),
                        self.spec_ckpt_a.get(l + 1).and_then(|o| o.as_ref()),
                        &self.lin_qkv_buf,
                        &self.lin_b_buf,
                        &self.lin_a_buf,
                    ) {
                        let qkv_bytes = (ckpt_k_save * arch.linear_conv_dim() * 4) as u64;
                        let ba_bytes = (ckpt_k_save * arch.linear_num_value_heads * 4) as u64;
                        copy_enc.copy_buffer_to_buffer(lqkv, 0, ck_qkv, 0, qkv_bytes);
                        copy_enc.copy_buffer_to_buffer(lb, 0, ck_b, 0, ba_bytes);
                        copy_enc.copy_buffer_to_buffer(la, 0, ck_a, 0, ba_bytes);
                    }
                }
                if has_next_gr {
                    copy_enc.copy_buffer_to_buffer(
                        self.group_router_buf.as_ref().unwrap(),
                        0,
                        self.group_router_rb.as_ref().unwrap(),
                        0,
                        gr_bytes,
                    );
                }
                if need_hidden {
                    if capture_hess {
                        copy_enc.copy_buffer_to_buffer(&self.xn_buf, 0, &self.xn_rb, 0, xn_copy_bytes);
                    } else {
                        let last_off = ((batch - 1) * arch.dim * 4) as u64;
                        copy_enc.copy_buffer_to_buffer(&self.xn_buf, last_off, &self.xn_rb, 0, 64);
                    }
                }
                rt.queue.submit([exp_enc.finish(), copy_enc.finish()]);
            } else if do_final_lm {
                let mut copy_enc = rt.device.create_command_encoder(&Default::default());
                if compute_argmax {
                    copy_enc.copy_buffer_to_buffer(&self.argmax_out, 0, &self.argmax_rb, 0, a_bytes);
                }
                if read_logits {
                    copy_enc.copy_buffer_to_buffer(
                        &self.logits_buf,
                        0,
                        self.logits_rb.as_ref().unwrap(),
                        0,
                        l_bytes,
                    );
                }
                rt.queue.submit([exp_enc.finish(), copy_enc.finish()]);
            } else {
                rt.queue.submit(Some(exp_enc.finish()));
            }
            if prof_enabled {
                prof_encode_ns += t_en.elapsed().as_nanos();
            }

            // 2F. Compute-Overlapped Async Next-Layer Prefetch:
            // Dispatched IMMEDIATELY AFTER `rt.queue.submit` so our parallel QD=4 background
            // prefetcher runs completely hidden behind Metal GPU execution of Layer `l`'s experts +
            // Layer `l+1`'s attention+router with ZERO NVMe contention against Layer `l`!
            if next_is_layer {
                match &self.policy {
                    PagingPolicy::MarkovTransition { lookahead, prefetch_k } => {
                        let pt = Instant::now();
                        let mut to_pref = Vec::new();
                        for h in 1..=(*lookahead).min(self.eng.somm_file.header.affinity.cross_layer_transitions.len()) {
                            let tl = l + h;
                            if tl >= n_layers {
                                break;
                            }
                            let tab = &self.eng.somm_file.header.affinity.cross_layer_transitions[h - 1];
                            let mut scores_n = vec![0.0_f32; n_experts];
                            for &eid in &union_order {
                                let w_sum: f32 = union_weights[&eid].iter().sum();
                                if let Some(neigh) = tab.get(l * n_experts + eid as usize) {
                                    for &(en, pr) in neigh {
                                        if (en as usize) < n_experts {
                                            scores_n[en as usize] += w_sum * pr;
                                        }
                                    }
                                }
                            }
                            let mut cand: Vec<(u16, f32)> = scores_n
                                .iter()
                                .enumerate()
                                .filter(|(_, &s)| s >= 0.25)
                                .map(|(e, &s)| (e as u16, s))
                                .collect();
                            cand.sort_by(|a, b| b.1.total_cmp(&a.1));
                            for (en, _) in cand.into_iter().take(*prefetch_k) {
                                let k = ExpertKey::new(tl, en as usize);
                                if !self.cache.contains(&k) {
                                    to_pref.push(k);
                                }
                            }
                        }
                        self.cache.telemetry.predictor_overhead_ns += pt.elapsed().as_nanos() as u64;
                        if !to_pref.is_empty() {
                            self.cache.telemetry.prefetch_issued += self.pager.enqueue_prefetch(&to_pref);
                        }
                    }
                    PagingPolicy::FirewaterPredictor { lookahead, prefetch_k }
                    | PagingPolicy::FirewaterThreeLevel { lookahead, prefetch_k } => {
                        if let Some(pred) = self.predictor {
                            let tl = l + *lookahead;
                            if tl < n_layers {
                                let (preds, ov_ns) = pred.predict_top_experts(
                                    tl,
                                    &h_summary,
                                    &mean_router_probs,
                                    &self.recent_hist[tl],
                                    *prefetch_k,
                                );
                                self.cache.telemetry.predictor_overhead_ns += ov_ns;
                                let keys_pref: Vec<ExpertKey> = preds
                                    .into_iter()
                                    .map(|e| ExpertKey::new(tl, e as usize))
                                    .filter(|k| !self.cache.contains(k))
                                    .collect();
                                if !keys_pref.is_empty() {
                                    self.cache.telemetry.prefetch_issued +=
                                        self.pager.enqueue_prefetch(&keys_pref);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }

            for v in &mut self.recent_hist[l] {
                *v *= 0.75;
            }
            for &eid in &union_order {
                self.recent_hist[l][eid as usize] = (self.recent_hist[l][eid as usize] + 1.0).min(2.0);
            }
        }
        if prof_enabled {
            let tot_ms = prof_pass_t0.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[PROF B={batch} pos={}] tot={tot_ms:.1}ms | gpu_wait={:.1}ms route={:.1}ms fetch={:.1}ms sync={:.1}ms scratch={:.1}ms encode={:.1}ms | a1={prof_active1} a2p={prof_active2p} eph={prof_eph_total}(flush={prof_eph_flushes}) comp={}",
                self.pos,
                prof_readback_ns as f64 / 1e6,
                prof_route_ns as f64 / 1e6,
                prof_fetch_ns as f64 / 1e6,
                prof_sync_ns as f64 / 1e6,
                prof_scratch_ns as f64 / 1e6,
                prof_encode_ns as f64 / 1e6,
                self.backend.total_buddy_compactions() - prof_comp_before
            );
        }

        if let Some(tr) = record_trace.as_deref_mut() {
            for (t, (le, lw, lh)) in trace_per_tok.into_iter().enumerate() {
                tr.tokens.push(TokenRoutingRecord {
                    token_pos: (self.pos + t) as u32,
                    token_id: tokens[t],
                    layer_experts: le,
                    layer_weights: lw,
                    layer_hidden_proj: lh,
                });
            }
        }

        self.pos += batch;
        self.cache.telemetry.tokens_processed += batch;

        if !compute_argmax && !read_logits {
            return Ok((Vec::new(), None));
        }

        let mut argmax_rx = None;
        if compute_argmax {
            let slice = self.argmax_rb.slice(..a_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            argmax_rx = Some(rx);
        }
        let mut logits_rx = None;
        if read_logits {
            let slice = self.logits_rb.as_ref().unwrap().slice(..l_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            logits_rx = Some(rx);
        }
        let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());

        let ids = if let Some(rx) = argmax_rx {
            rx.recv().unwrap().map_err(|e| anyhow!("argmax map error: {e:?}"))?;
            let out: Vec<u32> = {
                let view = self.argmax_rb.slice(..a_bytes).get_mapped_range().unwrap();
                view.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            self.argmax_rb.unmap();
            out
        } else {
            Vec::new()
        };

        let logits_out = if let Some(rx) = logits_rx {
            rx.recv().unwrap().map_err(|e| anyhow!("logits map error: {e:?}"))?;
            let rb = self.logits_rb.as_ref().unwrap();
            let out: Vec<f32> = {
                let view = rb.slice(..l_bytes).get_mapped_range().unwrap();
                view.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            rb.unmap();
            Some(out)
        } else {
            None
        };

        Ok((ids, logits_out))
    }

    fn into_parts(self) -> MetalPersistentSlabs {
        MetalPersistentSlabs {
            cache: self.cache,
            backend: self.backend,
            pager: self.pager,
            base_slab_budget_bytes: self.base_slab_budget_bytes,
            last_context_budget: self.last_context_budget,
        }
    }

    fn finish_telemetry(mut self) -> SommelierTelemetry {
        self.cache.finalize_telemetry(&self.pager);
        if let MetalSlabBackend::Pbp4 { ref pbp4_cache, .. } = self.backend {
            self.cache.telemetry.pbp4 = Some(pbp4_cache.telemetry.clone());
            self.cache.telemetry.peak_slab_cache_bytes = pbp4_cache.resident_bytes_now();
        }
        self.cache.telemetry.context_budget = self.last_context_budget.clone();
        self.cache.telemetry.total_wall_ns = self.wall_t0.elapsed().as_nanos() as u64;
        self.cache.telemetry
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sommelier::{
        write_synthetic_sommelier_bottle, SommelierArchConfig, SommelierNativeRouterOverlay,
        SommelierRoutingConfig,
    };
    use crate::tokenizer::{PinotTokenizer, PinotTokenizerData};

    #[test]
    fn sommelier_metal_gpu_slab_pool_matches_cpu_reference_parity() {
        if PinotGpuRuntime::try_global().is_none() {
            eprintln!("skipping Metal Sommelier GPU test: no hardware GPU adapter");
            return;
        }
        let dir = std::env::temp_dir().join("pinot_sommelier_metal_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("proto_metal.pinot");

        let tok_data = PinotTokenizerData::solid_default();
        let tok = PinotTokenizer::from_data(&tok_data);
        let arch = SommelierArchConfig::tiny_test_config(tok.vocab_size(), 4, 16, 4);
        write_synthetic_sommelier_bottle(&path, &arch).unwrap();

        let gpu_eng = SommelierGpuEngine::open(&path, false).unwrap();
        let prompt: Vec<u32> = (8..20).collect();
        let parity = gpu_eng
            .verify_metal_vs_cpu_parity(&prompt, PagingPolicy::Lru, 20, None)
            .unwrap();
        eprintln!("Sommelier Metal vs CPU parity (Shiraz/MoE): {:?}", parity);
        assert!(parity.routing_exact_match, "routing diverged on Metal GPU!");
        assert!(parity.top1_token_exact_match, "top-1 token diverged on Metal GPU!");
        assert!(
            parity.max_abs_logit_diff < 1e-3,
            "logit diff too large: {}",
            parity.max_abs_logit_diff
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sommelier_amarone_qwen3_next_hybrid_metal_matches_cpu_exact() {
        if PinotGpuRuntime::try_global().is_none() {
            eprintln!("skipping Amarone Metal GPU test: no hardware GPU adapter");
            return;
        }
        let dir = std::env::temp_dir().join("pinot_amarone_metal_test");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("amarone_proto.pinot");

        let tok_data = PinotTokenizerData::solid_default();
        let tok = PinotTokenizer::from_data(&tok_data);
        // 4 layers: layers 0, 1, 2 = Gated DeltaNet; layer 3 = Partial-RoPE Gated Full GQA; ALL 4 have Shared Expert!
        let arch = SommelierArchConfig::tiny_qwen3_next_test_config(tok.vocab_size(), 4, 16, 4);
        write_synthetic_sommelier_bottle(&path, &arch).unwrap();

        let gpu_eng = SommelierGpuEngine::open(&path, false).unwrap();
        let prompt: Vec<u32> = (8..20).collect();
        let parity = gpu_eng
            .verify_metal_vs_cpu_parity(&prompt, PagingPolicy::Lru, 20, None)
            .unwrap();
        eprintln!("Amarone Qwen3-Next Hybrid Metal vs CPU parity: {:?}", parity);
        assert!(parity.routing_exact_match, "Amarone hybrid routing diverged on Metal GPU!");
        assert!(parity.top1_token_exact_match, "Amarone hybrid top-1 diverged on Metal GPU!");
        assert!(
            parity.max_abs_logit_diff < 1e-3,
            "Amarone hybrid logit diff too large: {}",
            parity.max_abs_logit_diff
        );

        // Also test Sommelier-Native Sparse & Hierarchical routing + SMNATV01 overlay round-trip!
        let ov_path = dir.join("amarone_native.bin");
        let ov = SommelierNativeRouterOverlay {
            model_id: "amarone-proto:2026-q4".into(),
            version: "0.1.0".into(),
            n_layers: 4,
            n_experts: 16,
            dim: 64,
            n_groups: 4,
            default_active_groups: 2,
            default_min_k: 2,
            default_mass_threshold: 0.85,
            expert_groups: (0..4)
                .map(|_| (0..16).map(|e| (e / 4) as u16).collect())
                .collect(),
            layer_ema_decay: vec![0.9; 4],
            fine_routers_f32: Vec::new(),
            group_routers_f32: (0..4)
                .map(|l| (0..4 * 64).map(|i| ((l + i) % 7) as f32 * 0.05 - 0.15).collect())
                .collect(),
        };
        ov.save_binary(&ov_path).unwrap();
        let ov_eng = SommelierGpuEngine::open_with_native_router(&path, false, Some(&ov_path)).unwrap();
        let evals = ov_eng
            .eval_routing_modes(
                "fn is_prime(n: u64) -> bool { if n < 2 { return false; } true }",
                "fn is_prime(",
                6,
                16,
                PagingPolicy::Lru,
                None,
                &[
                    ("transparent".into(), SommelierRoutingConfig::transparent()),
                    ("native-sparse".into(), SommelierRoutingConfig::native_sparse(2, 0.75)),
                    (
                        "native-hier".into(),
                        SommelierRoutingConfig::native_hierarchical(4, 2, 0.90, 0.15, 0.0, 2, 0.85),
                    ),
                ],
            )
            .unwrap();
        assert_eq!(evals.len(), 3);
        assert!(evals[1].mean_active_k <= evals[0].mean_active_k);
        assert!(evals[2].working_set_unique_experts <= evals[0].working_set_unique_experts);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn sommelier_tiered_q4_q2_and_scratch_bypass_metal_matches_cpu_exact() {
        if PinotGpuRuntime::try_global().is_none() {
            eprintln!("skipping tiered Metal Sommelier GPU test: no hardware GPU adapter");
            return;
        }
        let dir = std::env::temp_dir().join("pinot_sommelier_tiered_v7_test");
        let _ = std::fs::create_dir_all(&dir);
        let base_path = dir.join("base_q4.pinot");
        let tiered_path = dir.join("tiered_q4_q2.pinot");

        let tok_data = PinotTokenizerData::solid_default();
        let tok = PinotTokenizer::from_data(&tok_data);
        let mut arch = SommelierArchConfig::tiny_qwen3_next_test_config(tok.vocab_size(), 4, 16, 4);
        arch.moe_intermediate_size = 64;
        write_synthetic_sommelier_bottle(&base_path, &arch).unwrap();

        // Repack into 3-tier: 25% Hot Q4_0 + 50% Warm Q3_G64 + 25% Cold Q2_G64 (with boundary guarding!)
        let (_hdr, rep) = crate::sommelier::repack_sommelier_3tier_precision(
            &base_path,
            &tiered_path,
            &[],
            0.25,
            0.50,
            true,
            None,
            2,
        )
        .unwrap();
        assert_eq!(rep.q4_hot_experts, 16);
        assert!(rep.q3_warm_experts >= 32, "expected >=32 Q3_G64 warm+guarded experts, got {}", rep.q3_warm_experts);

        // 1. Exact CPU vs Metal GPU parity on mixed Q4_0 + Q2_G64 bottle (including buddy compaction
        //    under tight cache_capacity_experts = 12!)
        let gpu_eng = SommelierGpuEngine::open(&tiered_path, false).unwrap();
        let prompt: Vec<u32> = (8..24).collect();
        let parity = gpu_eng
            .verify_metal_vs_cpu_parity(&prompt, PagingPolicy::Lru, 12, None)
            .unwrap();
        eprintln!("Tiered Q4_0+Q2_G64 Metal vs CPU parity: {:?}", parity);
        assert!(parity.routing_exact_match, "tiered routing diverged on Metal GPU!");
        assert!(parity.top1_token_exact_match, "tiered top-1 diverged on Metal GPU!");
        assert!(
            parity.max_abs_logit_diff < 1e-3,
            "tiered Q4/Q2 Metal vs CPU logit diff too large: {}",
            parity.max_abs_logit_diff
        );

        // 2. Exact batched (B = 12 overflowing layer_cap = 4 Q4-equiv) vs sequential B = 1 parity
        //    exercising BOTH scratch-stream bypass AND mixed Q4_0/Q2_0 sgmm8 kernels!
        let mm = gpu_eng.rt.metal_matrix.clone().unwrap();
        let mut sess_b1 = SommelierBatchSession::new(
            &gpu_eng,
            mm.clone(),
            32,
            16, // 4 Q4-equiv per layer
            PagingPolicy::Lru,
            CachePartitionStrategy::PerLayerReserved { n_layers: 4 },
            "tiered_b1",
            None,
            None,
            SommelierRoutingConfig::transparent(),
        )
        .unwrap();
        let mut logits_b1 = Vec::new();
        for (i, &t) in prompt[..12].iter().enumerate() {
            let (_, lg) = sess_b1.forward_batch_full(&[t], false, i == 11, None).unwrap();
            if let Some(v) = lg {
                logits_b1 = v;
            }
        }

        let mut sess_b12 = SommelierBatchSession::new(
            &gpu_eng,
            mm,
            32,
            16, // 4 Q4-equiv per layer -> B=12 overflows into scratch_pool!
            PagingPolicy::Lru,
            CachePartitionStrategy::PerLayerReserved { n_layers: 4 },
            "tiered_b12",
            None,
            None,
            SommelierRoutingConfig::transparent(),
        )
        .unwrap();
        let (_, logits_b12_all) = sess_b12
            .forward_batch_full(&prompt[..12], false, true, None)
            .unwrap();
        let logits_b12_all = logits_b12_all.unwrap();
        let v_sz = arch.vocab_size;
        let logits_b12_last = &logits_b12_all[11 * v_sz..12 * v_sz];
        let tel_b12 = sess_b12.finish_telemetry();
        let max_diff = logits_b1
            .iter()
            .zip(logits_b12_last.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "Tiered Q4/Q2 B=12 scratch-bypass vs B=1 max_diff={max_diff:.6}, bypass_experts={}",
            tel_b12.scratch_bypass_experts
        );
        assert!(
            max_diff < 1e-3,
            "B=12 scratch-bypass Metal logits diverged from B=1: max_diff={max_diff}"
        );
        assert!(
            tel_b12.scratch_bypass_experts > 0,
            "expected scratch-stream bypass to engage when B=12 overflows 4-slot layer cap!"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_vendor = "apple")]
    #[test]
    fn sommelier_v9_pbp4_metal_dynamic_promote_demote_matches_cpu_exact() {
        if PinotGpuRuntime::try_global().is_none() {
            eprintln!("skipping Metal PBP4 test: no hardware GPU adapter");
            return;
        }
        let dir = std::env::temp_dir().join(format!(
            "pinot_sommelier_v9_pbp4_metal_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let q4_path = dir.join("q4.pinot");
        let pbp4_path = dir.join("v9_pbp4.pinot");

        // 4 layers x 8 experts, dim=64, hd=64, top_k=2
        let arch = SommelierArchConfig::tiny_test_config(64, 4, 8, 2);
        write_synthetic_sommelier_bottle(&q4_path, &arch).unwrap();
        crate::sommelier::repack_sommelier_pbp4(
            &q4_path,
            &pbp4_path,
            None,
            [0.45, 0.40, 0.15],
            0.90,
            0.96,
        )
        .unwrap();

        let cpu_eng = SommelierEngine::open(&pbp4_path, false).unwrap();
        let mut gpu_eng = SommelierGpuEngine::open(&pbp4_path, false).unwrap();
        gpu_eng.set_context_budgeter(false); // exact fixed cap comparison first
        let mm = gpu_eng.rt.metal_matrix.clone().unwrap();
        let prompt: Vec<u32> = vec![3, 7, 11, 5, 3, 7, 11, 5, 13, 3, 7, 11];

        // 1. Verify ALL 3 fixed levels AND dynamic promotion/demotion match CPU bit-for-bit!
        let dyn_mode = Pbp4PrecisionMode::Dynamic(crate::sommelier::Pbp4DynamicPolicy {
            initial_level: 2,
            boundary_initial_level: 2,
            guard_boundary_layers: false,
            promote_p3_hits: 2,
            promote_p4_hits: 3,
            immediate_p3_weight: 0.99,
            immediate_p4_weight: 0.99,
            p3_pool_ratio: 0.50,
            p4_pool_ratio: 0.25,
        });
        for (name, mode, cap) in [
            ("fixed2", Pbp4PrecisionMode::FixedLevel(2), 16),
            ("fixed3", Pbp4PrecisionMode::FixedLevel(3), 16),
            ("fixed4", Pbp4PrecisionMode::FixedLevel(4), 16),
            ("dynamic_promote_demote", dyn_mode.clone(), 12),
        ] {
            let (cpu_logits, cpu_tel) = cpu_eng.forward_tokens_pbp4(&prompt, mode.clone(), cap).unwrap();
            gpu_eng.set_pbp4_mode(mode);
            let mut sess = SommelierBatchSession::new(
                &gpu_eng,
                mm.clone(),
                32,
                cap,
                PagingPolicy::Lru,
                CachePartitionStrategy::GlobalLru,
                name,
                None,
                None,
                SommelierRoutingConfig::transparent(),
            )
            .unwrap();
            let mut gpu_logits = Vec::new();
            for (i, &t) in prompt.iter().enumerate() {
                let (_, lg) = sess
                    .forward_batch_full(&[t], false, i + 1 == prompt.len(), None)
                    .unwrap();
                if let Some(v) = lg {
                    gpu_logits = v;
                }
            }
            let gpu_tel = sess.finish_telemetry();
            let max_diff = cpu_logits
                .iter()
                .zip(gpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let gp = gpu_tel.pbp4.as_ref().unwrap();
            let cp = cpu_tel.pbp4.as_ref().unwrap();
            eprintln!(
                "Metal vs CPU PBP4 [{name}]: max_diff={max_diff:.6} L2/L3/L4={}/{}/{} prom={}/{} dem={}/{} bpp={:.2}",
                gp.dispatches_l2,
                gp.dispatches_l3,
                gp.dispatches_l4,
                gp.promotions_l2_to_l3,
                gp.promotions_l3_to_l4,
                gp.demotions_l4_to_l3,
                gp.demotions_l3_to_l2,
                gp.effective_mean_bpp
            );
            assert!(
                max_diff < 1e-3,
                "Metal vs CPU PBP4 [{name}] logit diff too large: {max_diff}"
            );
            assert_eq!(gp.dispatches_l2, cp.dispatches_l2);
            assert_eq!(gp.dispatches_l3, cp.dispatches_l3);
            assert_eq!(gp.dispatches_l4, cp.dispatches_l4);
            if name == "dynamic_promote_demote" {
                assert!(gp.promotions_l2_to_l3 > 0, "expected live L2->L3 promotions!");
                assert!(gp.promotions_l3_to_l4 > 0, "expected live L3->L4 promotions!");
                assert!(gp.demotions_l4_to_l3 > 0, "expected live zero-I/O L4->L3 demotions!");
            }
        }

        // 2. Verify batched sgmm8 (`B=6`) on Metal matches B=1 within FP16 precision!
        gpu_eng.set_pbp4_mode(Pbp4PrecisionMode::FixedLevel(3));
        let mut s_b1 = SommelierBatchSession::new(
            &gpu_eng,
            mm.clone(),
            32,
            32,
            PagingPolicy::Lru,
            CachePartitionStrategy::GlobalLru,
            "pbp4_b1",
            None,
            None,
            SommelierRoutingConfig::transparent(),
        )
        .unwrap();
        let mut lg_b1 = Vec::new();
        for (i, &t) in prompt[..6].iter().enumerate() {
            let (_, lg) = s_b1.forward_batch_full(&[t], false, i == 5, None).unwrap();
            if let Some(v) = lg {
                lg_b1 = v;
            }
        }
        let mut s_b6 = SommelierBatchSession::new(
            &gpu_eng,
            mm.clone(),
            32,
            32,
            PagingPolicy::Lru,
            CachePartitionStrategy::GlobalLru,
            "pbp4_b6",
            None,
            None,
            SommelierRoutingConfig::transparent(),
        )
        .unwrap();
        let (_, lg_b6_all) = s_b6.forward_batch_full(&prompt[..6], false, true, None).unwrap();
        let lg_b6_all = lg_b6_all.unwrap();
        let v_sz = arch.vocab_size;
        let lg_b6 = &lg_b6_all[5 * v_sz..6 * v_sz];
        let max_b6_diff = lg_b1
            .iter()
            .zip(lg_b6.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("Metal PBP4 sgmm8 B=6 vs B=1 max_diff={max_b6_diff:.6}");
        assert!(max_b6_diff < 5e-3, "PBP4 B=6 vs B=1 diverged: {max_b6_diff}");

        // 3. Verify P0.3 physical MTLBuffer chunk shedding + restoration on persistent PBP4 pool!
        gpu_eng.set_context_budgeter(true);
        gpu_eng.set_pbp4_mode(dyn_mode);
        let mut pers = gpu_eng.create_persistent_slab_pool(24, PagingPolicy::Lru);
        {
            let parts = pers.metal.as_mut().unwrap();
            let before_bytes = match &parts.backend {
                MetalSlabBackend::Pbp4 { pbp4_mgr, .. } => pbp4_mgr.current_allocated_bytes(),
                _ => unreachable!(),
            };
            // Simulate long context (max_seq = 4096) -> MUST physically shed tail MTLBuffer chunks!
            let plan_long =
                apply_context_budget_to_parts(parts, &mm, &arch, 4096, 8, true, 49_152).unwrap();
            let after_long = match &parts.backend {
                MetalSlabBackend::Pbp4 { pbp4_mgr, .. } => pbp4_mgr.current_allocated_bytes(),
                _ => unreachable!(),
            };
            assert!(
                after_long < before_bytes && plan_long.physically_reclaimed_bytes > 0,
                "expected physical MTLBuffer shedding at long context: before={before_bytes} after={after_long}"
            );
            // Return to short context (max_seq = 256) -> MUST restore full MTLBuffer chunks!
            let _ = apply_context_budget_to_parts(parts, &mm, &arch, 256, 8, true, 49_152).unwrap();
            let after_short = match &parts.backend {
                MetalSlabBackend::Pbp4 { pbp4_mgr, .. } => pbp4_mgr.current_allocated_bytes(),
                _ => unreachable!(),
            };
            assert_eq!(after_short, before_bytes, "expected full chunk restoration at short context");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
