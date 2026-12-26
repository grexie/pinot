//! Native Hardware GPU Transformer Engine (`wgpu`: Metal on Apple Silicon / Vulkan / DX12).
//!
//! Keeps all Pinot bottle weights (`Q4_0`, `F16`, `F32`) and per-session KV caches permanently
//! GPU-resident with zero per-layer CPU readbacks:
//! - Structure-of-Arrays (SoA) `Q4_0` upload: separates 4-byte block scales (`array<f32>`) from
//!   16-byte quantized nibble blocks (`array<vec4<u32>>`) for 100% 128-bit coalesced GPU loads!
//! - Hardware SIMDgroup (`enable subgroups;`) lock-free reductions on Apple Silicon Metal / modern GPUs
//!   (automatic `workgroupBarrier` fallback on GPUs without `SUBGROUP` support).
//! - 16-lane-per-row (8 rows/workgroup) Q4_0 decode + 8-token scalar-register-tiled Q4_0 batched
//!   prefill (zero local-array register spills -> massive prefill throughput!).
//! - Sub-millisecond GPU-to-GPU KV prefix cloning via `copy_buffer_to_buffer` (`0..pos` only).

use crate::cellar::{
    PinotArchConfig, PinotBottle, PinotBottleView, TensorEntry, TensorStorageDtype,
};
use anyhow::{anyhow, bail, Result};
use std::sync::{Arc, OnceLock};

pub const GPU_PREFILL_MAX_BATCH: usize = 32;
pub const GPU_VERIFY_MAX_BATCH: usize = 8;
const DEFAULT_GPU_MAX_SEQ_LEN: usize = 4096;

/// Optional on-load quantization for the vocabulary projection (`lm_head`) on GPU.
///
/// For models with large vocabularies (e.g. Qwen 151,936 tokens), an `F16` `lm_head` accounts
/// for 36%–54% of single-token memory bandwidth. Quantizing `lm_head` to `Q8_0` cuts LM-head
/// traffic by 1.78x with near-lossless precision, while `Q4_0` cuts it by 3.2x (ideal for
/// speculative draft models, since target verification preserves the exact target distribution).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LmHeadQuant {
    #[default]
    KeepOriginal,
    Q8_0,
    Q4_0,
}

impl LmHeadQuant {
    pub fn from_env() -> Self {
        match std::env::var("PINOT_LM_HEAD_QUANT")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "q8" | "q8_0" => Self::Q8_0,
            "q4" | "q4_0" => Self::Q4_0,
            _ => Self::KeepOriginal,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::KeepOriginal => "orig",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GpuMatDtype {
    Q4_0,
    Q8_0,
    F16,
    F32,
}

impl From<TensorStorageDtype> for GpuMatDtype {
    fn from(d: TensorStorageDtype) -> Self {
        match d {
            TensorStorageDtype::Q4_0 => Self::Q4_0,
            TensorStorageDtype::F16 => Self::F16,
            TensorStorageDtype::F32 => Self::F32,
        }
    }
}

// ---------------------------------------------------------------------------
// WGSL Shaders — Embeddings (SoA Q4_0, F16, F32)
// ---------------------------------------------------------------------------

const WGSL_EMBED_Q4_0: &str = r#"
struct StepParams { pos: u32, tok_id: u32, p2: u32, p3: u32 }
struct EmbDims    { dim: u32, blocks_per_row: u32, chunk_row_start: u32, chunk_rows: u32 }
@group(0) @binding(0) var<uniform> step: StepParams;
@group(0) @binding(1) var<uniform> cfg: EmbDims;
@group(0) @binding(2) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  if (b >= cfg.blocks_per_row) { return; }
  if (step.tok_id < cfg.chunk_row_start || step.tok_id >= cfg.chunk_row_start + cfg.chunk_rows) { return; }
  let local_row = step.tok_id - cfg.chunk_row_start;
  let bi = local_row * cfg.blocks_per_row + b;
  let scale = scales[bi];
  let q4 = qs[bi];
  let xb = b * 32u;
  let words = array<u32, 4>(q4.x, q4.y, q4.z, q4.w);
  for (var k = 0u; k < 4u; k += 1u) {
    let packed = words[k];
    let j = k * 4u;
    let b0 = packed & 0xFFu;
    let b1 = (packed >> 8u) & 0xFFu;
    let b2 = (packed >> 16u) & 0xFFu;
    let b3 = (packed >> 24u) & 0xFFu;
    out_x[xb + j]       = (f32(b0 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 16u] = (f32(b0 >> 4u) - 8.0) * scale;
    out_x[xb + j + 1u]  = (f32(b1 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 17u] = (f32(b1 >> 4u) - 8.0) * scale;
    out_x[xb + j + 2u]  = (f32(b2 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 18u] = (f32(b2 >> 4u) - 8.0) * scale;
    out_x[xb + j + 3u]  = (f32(b3 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 19u] = (f32(b3 >> 4u) - 8.0) * scale;
  }
}
"#;

const WGSL_EMBED_F16: &str = r#"
struct StepParams { pos: u32, tok_id: u32, p2: u32, p3: u32 }
struct EmbDims    { dim: u32, words_per_row: u32, chunk_row_start: u32, chunk_rows: u32 }
@group(0) @binding(0) var<uniform> step: StepParams;
@group(0) @binding(1) var<uniform> cfg: EmbDims;
@group(0) @binding(2) var<storage, read> weights: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let wi = gid.x;
  if (wi >= cfg.words_per_row) { return; }
  if (step.tok_id < cfg.chunk_row_start || step.tok_id >= cfg.chunk_row_start + cfg.chunk_rows) { return; }
  let local_row = step.tok_id - cfg.chunk_row_start;
  let pair = unpack2x16float(weights[local_row * cfg.words_per_row + wi]);
  out_x[wi * 2u]      = pair.x;
  out_x[wi * 2u + 1u] = pair.y;
}
"#;

const WGSL_EMBED_F32: &str = r#"
struct StepParams { pos: u32, tok_id: u32, p2: u32, p3: u32 }
struct EmbDims    { dim: u32, unused: u32, chunk_row_start: u32, chunk_rows: u32 }
@group(0) @binding(0) var<uniform> step: StepParams;
@group(0) @binding(1) var<uniform> cfg: EmbDims;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  if (c >= cfg.dim) { return; }
  if (step.tok_id < cfg.chunk_row_start || step.tok_id >= cfg.chunk_row_start + cfg.chunk_rows) { return; }
  let local_row = step.tok_id - cfg.chunk_row_start;
  out_x[c] = weights[local_row * cfg.dim + c];
}
"#;

const WGSL_RMS_NORM_SUBGROUP: &str = r#"
struct NormParams { dim: u32, eps_bits: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: NormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

var<workgroup> sg_sums: array<f32, 32>;

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_id) lid_v: vec3<u32>,
  @builtin(subgroup_invocation_id) sg_lane: u32,
  @builtin(subgroup_size) sg_size: u32
) {
  let lid = lid_v.x;
  let sg_id = lid / sg_size;
  let num_sg = 256u / sg_size;
  var acc: f32 = 0.0;
  for (var i = lid; i < cfg.dim; i += 256u) {
    let v = x[i];
    acc += v * v;
  }
  let sg_total = subgroupAdd(acc);
  if (sg_lane == 0u) {
    sg_sums[sg_id] = sg_total;
  }
  workgroupBarrier();
  var total: f32 = 0.0;
  if (lid < num_sg) {
    total = sg_sums[lid];
  }
  total = subgroupAdd(total);
  if (lid == 0u) {
    sg_sums[0] = inverseSqrt(total / f32(cfg.dim) + bitcast<f32>(cfg.eps_bits));
  }
  workgroupBarrier();
  let inv_rms = sg_sums[0];
  for (var i = lid; i < cfg.dim; i += 256u) {
    out_y[i] = x[i] * inv_rms * weight[i];
  }
}
"#;

const WGSL_RMS_NORM: &str = r#"
struct NormParams { dim: u32, eps_bits: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: NormParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid_v: vec3<u32>) {
  let lid = lid_v.x;
  var acc: f32 = 0.0;
  for (var i = lid; i < cfg.dim; i += 256u) {
    let v = x[i];
    acc += v * v;
  }
  ssum[lid] = acc;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      ssum[lid] += ssum[lid + stride];
    }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(ssum[0] / f32(cfg.dim) + bitcast<f32>(cfg.eps_bits));
  for (var i = lid; i < cfg.dim; i += 256u) {
    out_y[i] = x[i] * inv_rms * weight[i];
  }
}
"#;

// ---------------------------------------------------------------------------
// High-Bandwidth Single-Token Matvec Shaders (SoA Q4_0 + 128-bit F16)
// Both Subgroup (lock-free Apple Metal SIMDgroup) & Portable Fallback variants!
// ---------------------------------------------------------------------------

// 16 lanes/row (8 rows per workgroup of 128) + 128-bit vec4<u32> SoA loads + lock-free SIMD shuffle!
const WGSL_MATVEC_Q4_0_SUBGROUP: &str = r#"
struct MvParams { rows: u32, cols: u32, out_offset: u32, add_residual: u32 }
@group(0) @binding(0) var<uniform> cfg: MvParams;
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
    let row_base = row * blocks_per_row;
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
    let idx = cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[idx] = out_y[idx] + acc;
    } else {
      out_y[idx] = acc;
    }
  }
}
"#;

const WGSL_MATVEC_Q4_0_FALLBACK: &str = r#"
struct MvParams { rows: u32, cols: u32, out_offset: u32, add_residual: u32 }
@group(0) @binding(0) var<uniform> cfg: MvParams;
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
    let row_base = row * blocks_per_row;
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
    let idx = cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[idx] = out_y[idx] + sdata[lid];
    } else {
      out_y[idx] = sdata[lid];
    }
  }
}
"#;

// SoA Q8_0 matvec: 32 unsigned-biased (q_i8 + 128) bytes = 2x vec4<u32> per block + 1 f32 scale.
// 16 lanes/row (8 rows/workgroup) + lock-free SIMDgroup shuffle -> 1.78x lower LM-head traffic vs F16.
const WGSL_MATVEC_Q8_0_SUBGROUP: &str = r#"
struct MvParams { rows: u32, cols: u32, out_offset: u32, add_residual: u32 }
@group(0) @binding(0) var<uniform> cfg: MvParams;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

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
  let bias = vec4<f32>(128.0);
  var acc: f32 = 0.0;
  if (row < cfg.rows) {
    let row_base = row * blocks_per_row;
    for (var b = lane; b < blocks_per_row; b += 16u) {
      let bi = row_base + b;
      let q_lo = qs[bi << 1u];
      let q_hi = qs[(bi << 1u) + 1u];
      let scale = scales[bi];
      let xb4 = b << 3u;
      let bacc =
        dot(vec4<f32>(unpack4xU8(q_lo.x)) - bias, x[xb4]) +
        dot(vec4<f32>(unpack4xU8(q_lo.y)) - bias, x[xb4 + 1u]) +
        dot(vec4<f32>(unpack4xU8(q_lo.z)) - bias, x[xb4 + 2u]) +
        dot(vec4<f32>(unpack4xU8(q_lo.w)) - bias, x[xb4 + 3u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.x)) - bias, x[xb4 + 4u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.y)) - bias, x[xb4 + 5u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.z)) - bias, x[xb4 + 6u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.w)) - bias, x[xb4 + 7u]);
      acc += bacc * scale;
    }
  }
  acc += subgroupShuffleXor(acc, 8u);
  acc += subgroupShuffleXor(acc, 4u);
  acc += subgroupShuffleXor(acc, 2u);
  acc += subgroupShuffleXor(acc, 1u);
  if (lane == 0u && row < cfg.rows) {
    let idx = cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[idx] = out_y[idx] + acc;
    } else {
      out_y[idx] = acc;
    }
  }
}
"#;

const WGSL_MATVEC_Q8_0_FALLBACK: &str = r#"
struct MvParams { rows: u32, cols: u32, out_offset: u32, add_residual: u32 }
@group(0) @binding(0) var<uniform> cfg: MvParams;
@group(0) @binding(1) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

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
  let bias = vec4<f32>(128.0);
  var acc: f32 = 0.0;
  if (row < cfg.rows) {
    let row_base = row * blocks_per_row;
    for (var b = lane; b < blocks_per_row; b += 16u) {
      let bi = row_base + b;
      let q_lo = qs[bi << 1u];
      let q_hi = qs[(bi << 1u) + 1u];
      let scale = scales[bi];
      let xb4 = b << 3u;
      let bacc =
        dot(vec4<f32>(unpack4xU8(q_lo.x)) - bias, x[xb4]) +
        dot(vec4<f32>(unpack4xU8(q_lo.y)) - bias, x[xb4 + 1u]) +
        dot(vec4<f32>(unpack4xU8(q_lo.z)) - bias, x[xb4 + 2u]) +
        dot(vec4<f32>(unpack4xU8(q_lo.w)) - bias, x[xb4 + 3u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.x)) - bias, x[xb4 + 4u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.y)) - bias, x[xb4 + 5u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.z)) - bias, x[xb4 + 6u]) +
        dot(vec4<f32>(unpack4xU8(q_hi.w)) - bias, x[xb4 + 7u]);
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
    let idx = cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[idx] = out_y[idx] + sdata[lid];
    } else {
      out_y[idx] = sdata[lid];
    }
  }
}
"#;

// Coalesced 128-bit F16 matvec (4 rows x 32 lanes) with lock-free hardware subgroupAdd!
const WGSL_MATVEC_F16_SUBGROUP: &str = r#"
struct MvParams { rows: u32, cols: u32, out_offset: u32, add_residual: u32 }
@group(0) @binding(0) var<uniform> cfg: MvParams;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let lid = lid_v.x;
  let row_in_wg = lid >> 5u;
  let lane = lid & 31u;
  let row = wg_id.x * 4u + row_in_wg;
  let quads_per_row = cfg.cols >> 3u;
  var acc: f32 = 0.0;
  if (row < cfg.rows) {
    let row_base = row * quads_per_row;
    for (var qi = lane; qi < quads_per_row; qi += 32u) {
      let w4 = w[row_base + qi];
      let p0 = unpack2x16float(w4.x);
      let p1 = unpack2x16float(w4.y);
      let p2 = unpack2x16float(w4.z);
      let p3 = unpack2x16float(w4.w);
      let xi = qi << 1u;
      acc += dot(vec4<f32>(p0, p1), x[xi]) + dot(vec4<f32>(p2, p3), x[xi + 1u]);
    }
  }
  let total = subgroupAdd(acc);
  if (lane == 0u && row < cfg.rows) {
    let idx = cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[idx] = out_y[idx] + total;
    } else {
      out_y[idx] = total;
    }
  }
}
"#;

const WGSL_MATVEC_F16_FALLBACK: &str = r#"
struct MvParams { rows: u32, cols: u32, out_offset: u32, add_residual: u32 }
@group(0) @binding(0) var<uniform> cfg: MvParams;
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let lid = lid_v.x;
  let row_in_wg = lid >> 5u;
  let lane = lid & 31u;
  let row = wg_id.x * 4u + row_in_wg;
  let quads_per_row = cfg.cols >> 3u;
  var acc: f32 = 0.0;
  if (row < cfg.rows) {
    let row_base = row * quads_per_row;
    for (var qi = lane; qi < quads_per_row; qi += 32u) {
      let w4 = w[row_base + qi];
      let p0 = unpack2x16float(w4.x);
      let p1 = unpack2x16float(w4.y);
      let p2 = unpack2x16float(w4.z);
      let p3 = unpack2x16float(w4.w);
      let xi = qi << 1u;
      acc += dot(vec4<f32>(p0, p1), x[xi]) + dot(vec4<f32>(p2, p3), x[xi + 1u]);
    }
  }
  sdata[lid] = acc;
  workgroupBarrier();
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sdata[lid] += sdata[lid + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u && row < cfg.rows) {
    let idx = cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[idx] = out_y[idx] + sdata[lid];
    } else {
      out_y[idx] = sdata[lid];
    }
  }
}
"#;

const WGSL_MATVEC_F32: &str = r#"
struct MvParams { rows: u32, cols: u32, out_offset: u32, add_residual: u32 }
@group(0) @binding(0) var<uniform> cfg: MvParams;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let lid = lid_v.x;
  let row_in_wg = lid >> 5u;
  let lane = lid & 31u;
  let row = wg_id.x * 4u + row_in_wg;
  var acc: f32 = 0.0;
  if (row < cfg.rows) {
    let row_base = row * cfg.cols;
    for (var c = lane; c < cfg.cols; c += 32u) {
      acc += w[row_base + c] * x[c];
    }
  }
  sdata[lid] = acc;
  workgroupBarrier();
  for (var stride = 16u; stride > 0u; stride >>= 1u) {
    if (lane < stride) { sdata[lid] += sdata[lid + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u && row < cfg.rows) {
    let idx = cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[idx] = out_y[idx] + sdata[lid];
    } else {
      out_y[idx] = sdata[lid];
    }
  }
}
"#;

const WGSL_ADD_BIAS: &str = r#"
struct BiasParams { len: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: BiasParams;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < cfg.len) {
    out_v[gid.x] = out_v[gid.x] + bias[gid.x];
  }
}
"#;

const WGSL_HEAD_RMS_NORM: &str = r#"
struct HeadNormParams { n_heads: u32, head_dim: u32, eps_bits: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: HeadNormParams;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_v: array<f32>;

var<workgroup> ssum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let h = wg_id.x;
  let lid = lid_v.x;
  if (h >= cfg.n_heads) { return; }
  let base = h * cfg.head_dim;
  var acc: f32 = 0.0;
  for (var i = lid; i < cfg.head_dim; i += 64u) {
    let v = out_v[base + i];
    acc += v * v;
  }
  ssum[lid] = acc;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { ssum[lid] += ssum[lid + stride]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(ssum[0] / f32(cfg.head_dim) + bitcast<f32>(cfg.eps_bits));
  for (var i = lid; i < cfg.head_dim; i += 64u) {
    out_v[base + i] = out_v[base + i] * inv * w[i];
  }
}
"#;

const WGSL_ROPE_AND_KV: &str = r#"
struct StepParams { pos: u32, tok_id: u32, p2: u32, p3: u32 }
struct RopeParams { n_heads: u32, n_kv_heads: u32, head_dim: u32, theta_bits: u32, half_split: u32, rotary_dim: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> step: StepParams;
@group(0) @binding(1) var<uniform> cfg: RopeParams;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_cache: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let half = cfg.head_dim >> 1u;
  let rot_dim = select(cfg.head_dim, cfg.rotary_dim, cfg.rotary_dim > 0u && cfg.rotary_dim <= cfg.head_dim);
  let half_rot = rot_dim >> 1u;
  let pos_f = f32(step.pos);
  let theta = bitcast<f32>(cfg.theta_bits);
  let q_pairs = cfg.n_heads * half;
  if (idx < q_pairs) {
    let h = idx / half;
    let i = idx - h * half;
    if (i < half_rot) {
      let base = h * cfg.head_dim;
      let freq = 1.0 / pow(theta, f32(2u * i) / f32(rot_dim));
      let ang = pos_f * freq;
      let c = cos(ang);
      let s = sin(ang);
      let i0 = select(base + 2u * i, base + i, cfg.half_split != 0u);
      let i1 = select(base + 2u * i + 1u, base + i + half_rot, cfg.half_split != 0u);
      let v0 = q[i0];
      let v1 = q[i1];
      q[i0] = v0 * c - v1 * s;
      q[i1] = v1 * c + v0 * s;
    }
  }
  let kv_pairs = cfg.n_kv_heads * half;
  if (idx < kv_pairs) {
    let h = idx / half;
    let i = idx - h * half;
    let base = h * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let k_base = step.pos * (kv_dim * 2u);
    let v_base = k_base + kv_dim;
    if (i < half_rot) {
      let freq = 1.0 / pow(theta, f32(2u * i) / f32(rot_dim));
      let ang = pos_f * freq;
      let c = cos(ang);
      let s = sin(ang);
      let i0 = select(base + 2u * i, base + i, cfg.half_split != 0u);
      let i1 = select(base + 2u * i + 1u, base + i + half_rot, cfg.half_split != 0u);
      let k0 = k[i0];
      let k1 = k[i1];
      let rk0 = k0 * c - k1 * s;
      let rk1 = k1 * c + k0 * s;
      k[i0] = rk0;
      k[i1] = rk1;
      kv_cache[k_base + i0] = rk0;
      kv_cache[k_base + i1] = rk1;
      kv_cache[v_base + i0] = v[i0];
      kv_cache[v_base + i1] = v[i1];
    } else {
      let j0 = base + rot_dim + 2u * (i - half_rot);
      let j1 = j0 + 1u;
      kv_cache[k_base + j0] = k[j0];
      kv_cache[k_base + j1] = k[j1];
      kv_cache[v_base + j0] = v[j0];
      kv_cache[v_base + j1] = v[j1];
    }
  }
}
"#;

const WGSL_GQA_ATTENTION: &str = r#"
struct StepParams { pos: u32, tok_id: u32, p2: u32, p3: u32 }
struct AttnParams { n_heads: u32, n_kv_heads: u32, head_dim: u32, max_seq_len: u32 }
@group(0) @binding(0) var<uniform> step: StepParams;
@group(0) @binding(1) var<uniform> cfg: AttnParams;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kv_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> attn_out: array<f32>;

var<workgroup> smax: array<f32, 64>;
var<workgroup> ssum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let h = wg_id.x;
  let lid = lid_v.x;
  if (h >= cfg.n_heads) { return; }
  let kv_mul = cfg.n_heads / cfg.n_kv_heads;
  let kv_h = h / kv_mul;
  let hd = cfg.head_dim;
  let kv_dim = cfg.n_kv_heads * hd;
  let kv_stride = kv_dim * 2u;
  let q_base = h * hd;
  let s_base = h * cfg.max_seq_len;
  let scale = inverseSqrt(f32(hd));
  let seq_len = step.pos + 1u;

  var lmax: f32 = -3.402823e38;
  for (var t = lid; t < seq_len; t += 64u) {
    let k_base = t * kv_stride + kv_h * hd;
    var dot_acc: f32 = 0.0;
    for (var i = 0u; i < hd; i += 1u) {
      dot_acc += q[q_base + i] * kv_cache[k_base + i];
    }
    let sc = dot_acc * scale;
    scores[s_base + t] = sc;
    if (sc > lmax) { lmax = sc; }
  }
  smax[lid] = lmax;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { smax[lid] = max(smax[lid], smax[lid + stride]); }
    workgroupBarrier();
  }
  let gmax = smax[0];

  var lsum: f32 = 0.0;
  for (var t = lid; t < seq_len; t += 64u) {
    let e = exp(scores[s_base + t] - gmax);
    scores[s_base + t] = e;
    lsum += e;
  }
  ssum[lid] = lsum;
  storageBarrier();
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { ssum[lid] += ssum[lid + stride]; }
    workgroupBarrier();
  }
  let inv_sum = select(0.0, 1.0 / ssum[0], ssum[0] > 0.0);

  for (var i = lid; i < hd; i += 64u) {
    var acc: f32 = 0.0;
    for (var t = 0u; t < seq_len; t += 1u) {
      let w = scores[s_base + t] * inv_sum;
      acc += w * kv_cache[t * kv_stride + kv_dim + kv_h * hd + i];
    }
    attn_out[q_base + i] = acc;
  }
}
"#;

const WGSL_SILU_MUL: &str = r#"
struct SiluParams { len: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: SiluParams;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < cfg.len) {
    let g = gate[i];
    gate[i] = (g / (1.0 + exp(-g))) * up[i];
  }
}
"#;

// ---------------------------------------------------------------------------
// WGSL Shaders — Batched Causal Prefill (B in 2..=32, ZERO register spills!)
// ---------------------------------------------------------------------------

const WGSL_EMBED_BATCH_Q4_0: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct EmbDims     { dim: u32, blocks_per_row: u32, chunk_row_start: u32, chunk_rows: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: EmbDims;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> scales: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let b = gid.x;
  let t = gid.y;
  if (b >= cfg.blocks_per_row || t >= batch.batch_size) { return; }
  let tok_id = tokens[t];
  if (tok_id < cfg.chunk_row_start || tok_id >= cfg.chunk_row_start + cfg.chunk_rows) { return; }
  let local_row = tok_id - cfg.chunk_row_start;
  let bi = local_row * cfg.blocks_per_row + b;
  let scale = scales[bi];
  let q4 = qs[bi];
  let xb = t * cfg.dim + b * 32u;
  let words = array<u32, 4>(q4.x, q4.y, q4.z, q4.w);
  for (var k = 0u; k < 4u; k += 1u) {
    let packed = words[k];
    let j = k * 4u;
    let b0 = packed & 0xFFu;
    let b1 = (packed >> 8u) & 0xFFu;
    let b2 = (packed >> 16u) & 0xFFu;
    let b3 = (packed >> 24u) & 0xFFu;
    out_x[xb + j]       = (f32(b0 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 16u] = (f32(b0 >> 4u) - 8.0) * scale;
    out_x[xb + j + 1u]  = (f32(b1 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 17u] = (f32(b1 >> 4u) - 8.0) * scale;
    out_x[xb + j + 2u]  = (f32(b2 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 18u] = (f32(b2 >> 4u) - 8.0) * scale;
    out_x[xb + j + 3u]  = (f32(b3 & 0xFu) - 8.0) * scale;
    out_x[xb + j + 19u] = (f32(b3 >> 4u) - 8.0) * scale;
  }
}
"#;

const WGSL_EMBED_BATCH_F16: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct EmbDims     { dim: u32, words_per_row: u32, chunk_row_start: u32, chunk_rows: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: EmbDims;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let wi = gid.x;
  let t = gid.y;
  if (wi >= cfg.words_per_row || t >= batch.batch_size) { return; }
  let tok_id = tokens[t];
  if (tok_id < cfg.chunk_row_start || tok_id >= cfg.chunk_row_start + cfg.chunk_rows) { return; }
  let local_row = tok_id - cfg.chunk_row_start;
  let pair = unpack2x16float(weights[local_row * cfg.words_per_row + wi]);
  let base = t * cfg.dim + wi * 2u;
  out_x[base]      = pair.x;
  out_x[base + 1u] = pair.y;
}
"#;

const WGSL_EMBED_BATCH_F32: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct EmbDims     { dim: u32, unused: u32, chunk_row_start: u32, chunk_rows: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: EmbDims;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_x: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let t = gid.y;
  if (c >= cfg.dim || t >= batch.batch_size) { return; }
  let tok_id = tokens[t];
  if (tok_id < cfg.chunk_row_start || tok_id >= cfg.chunk_row_start + cfg.chunk_rows) { return; }
  let local_row = tok_id - cfg.chunk_row_start;
  out_x[t * cfg.dim + c] = weights[local_row * cfg.dim + c];
}
"#;

const WGSL_RMS_NORM_BATCH: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct NormParams  { dim: u32, eps_bits: u32, last_only: u32, p3: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: NormParams;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> weight: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

var<workgroup> ssum: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t = wg_id.y;
  if (cfg.last_only == 0u && t >= batch.batch_size) { return; }
  let in_base = select(t * cfg.dim, (batch.batch_size - 1u) * cfg.dim, cfg.last_only != 0u);
  let out_base = select(t * cfg.dim, 0u, cfg.last_only != 0u);
  let lid = lid_v.x;
  var acc: f32 = 0.0;
  for (var i = lid; i < cfg.dim; i += 256u) {
    let v = x[in_base + i];
    acc += v * v;
  }
  ssum[lid] = acc;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { ssum[lid] += ssum[lid + stride]; }
    workgroupBarrier();
  }
  let inv_rms = inverseSqrt(ssum[0] / f32(cfg.dim) + bitcast<f32>(cfg.eps_bits));
  for (var i = lid; i < cfg.dim; i += 256u) {
    out_y[out_base + i] = x[in_base + i] * inv_rms * weight[i];
  }
}
"#;

// 4-token x 16-row shared-memory-tiled SoA Q4_0 GEMM:
// Cooperatively loads 4 tokens x 512 cols (8 KiB) into on-chip threadgroup SRAM ONCE for 16 output
// rows (eliminates L1 thrashing on 7B+ `w_down` -> 25% faster prefill & 20% faster verify on Malbec 7B!),
// ZERO inner-loop branches, lock-free hardware SIMDgroup shuffle!
const WGSL_MATMUL_Q4_0_SUBGROUP: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct MmParams    { rows: u32, cols: u32, out_offset: u32, total_rows: u32, add_residual: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: MmParams;
@group(0) @binding(2) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;

var<workgroup> sx: array<vec4<f32>, 512>;

fn reduce16(v_in: f32) -> f32 {
  var v = v_in;
  v += subgroupShuffleXor(v, 8u);
  v += subgroupShuffleXor(v, 4u);
  v += subgroupShuffleXor(v, 2u);
  v += subgroupShuffleXor(v, 1u);
  return v;
}

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t0 = wg_id.y * 4u;
  if (t0 >= batch.batch_size) { return; }
  let tc = min(4u, batch.batch_size - t0);
  let lid = lid_v.x;
  let row_in_wg = lid >> 4u;
  let lane = lid & 15u;
  let row0 = wg_id.x * 16u + row_in_wg;
  let row1 = row0 + 8u;
  let blocks_per_row = cfg.cols >> 5u;
  let stride4 = cfg.cols >> 2u;
  let bias8 = vec4<f32>(8.0);
  let base_t0 = t0 * stride4;
  let s1 = select(0u, stride4, tc > 1u);
  let s2 = select(0u, stride4 * 2u, tc > 2u);
  let s3 = select(0u, stride4 * 3u, tc > 3u);

  var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;
  var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;

  let xl = lane << 3u;
  for (var b_base = 0u; b_base < blocks_per_row; b_base += 16u) {
    let col4 = (b_base << 3u) + lid;
    if (col4 < stride4) {
      sx[lid]        = x[base_t0 + col4];
      sx[128u + lid] = x[base_t0 + s1 + col4];
      sx[256u + lid] = x[base_t0 + s2 + col4];
      sx[384u + lid] = x[base_t0 + s3 + col4];
    }
    workgroupBarrier();

    let b = b_base + lane;
    if (b < blocks_per_row) {
      if (row0 < cfg.rows) {
        let bi = row0 * blocks_per_row + b;
        let q4 = qs[bi];
        let sc = scales[bi];
        var t_a0 = 0.0; var t_a1 = 0.0; var t_a2 = 0.0; var t_a3 = 0.0;
        {
          let p = q4.x;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_a0 += dot(qlo, sx[xl])        + dot(qhi, sx[xl + 4u]);
          t_a1 += dot(qlo, sx[128u + xl]) + dot(qhi, sx[132u + xl]);
          t_a2 += dot(qlo, sx[256u + xl]) + dot(qhi, sx[260u + xl]);
          t_a3 += dot(qlo, sx[384u + xl]) + dot(qhi, sx[388u + xl]);
        }
        {
          let p = q4.y;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_a0 += dot(qlo, sx[xl + 1u])   + dot(qhi, sx[xl + 5u]);
          t_a1 += dot(qlo, sx[129u + xl]) + dot(qhi, sx[133u + xl]);
          t_a2 += dot(qlo, sx[257u + xl]) + dot(qhi, sx[261u + xl]);
          t_a3 += dot(qlo, sx[385u + xl]) + dot(qhi, sx[389u + xl]);
        }
        {
          let p = q4.z;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_a0 += dot(qlo, sx[xl + 2u])   + dot(qhi, sx[xl + 6u]);
          t_a1 += dot(qlo, sx[130u + xl]) + dot(qhi, sx[134u + xl]);
          t_a2 += dot(qlo, sx[258u + xl]) + dot(qhi, sx[262u + xl]);
          t_a3 += dot(qlo, sx[386u + xl]) + dot(qhi, sx[390u + xl]);
        }
        {
          let p = q4.w;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_a0 += dot(qlo, sx[xl + 3u])   + dot(qhi, sx[xl + 7u]);
          t_a1 += dot(qlo, sx[131u + xl]) + dot(qhi, sx[135u + xl]);
          t_a2 += dot(qlo, sx[259u + xl]) + dot(qhi, sx[263u + xl]);
          t_a3 += dot(qlo, sx[387u + xl]) + dot(qhi, sx[391u + xl]);
        }
        a0 += t_a0 * sc; a1 += t_a1 * sc; a2 += t_a2 * sc; a3 += t_a3 * sc;
      }

      if (row1 < cfg.rows) {
        let bi = row1 * blocks_per_row + b;
        let q4 = qs[bi];
        let sc = scales[bi];
        var t_b0 = 0.0; var t_b1 = 0.0; var t_b2 = 0.0; var t_b3 = 0.0;
        {
          let p = q4.x;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_b0 += dot(qlo, sx[xl])        + dot(qhi, sx[xl + 4u]);
          t_b1 += dot(qlo, sx[128u + xl]) + dot(qhi, sx[132u + xl]);
          t_b2 += dot(qlo, sx[256u + xl]) + dot(qhi, sx[260u + xl]);
          t_b3 += dot(qlo, sx[384u + xl]) + dot(qhi, sx[388u + xl]);
        }
        {
          let p = q4.y;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_b0 += dot(qlo, sx[xl + 1u])   + dot(qhi, sx[xl + 5u]);
          t_b1 += dot(qlo, sx[129u + xl]) + dot(qhi, sx[133u + xl]);
          t_b2 += dot(qlo, sx[257u + xl]) + dot(qhi, sx[261u + xl]);
          t_b3 += dot(qlo, sx[385u + xl]) + dot(qhi, sx[389u + xl]);
        }
        {
          let p = q4.z;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_b0 += dot(qlo, sx[xl + 2u])   + dot(qhi, sx[xl + 6u]);
          t_b1 += dot(qlo, sx[130u + xl]) + dot(qhi, sx[134u + xl]);
          t_b2 += dot(qlo, sx[258u + xl]) + dot(qhi, sx[262u + xl]);
          t_b3 += dot(qlo, sx[386u + xl]) + dot(qhi, sx[390u + xl]);
        }
        {
          let p = q4.w;
          let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
          let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
          t_b0 += dot(qlo, sx[xl + 3u])   + dot(qhi, sx[xl + 7u]);
          t_b1 += dot(qlo, sx[131u + xl]) + dot(qhi, sx[135u + xl]);
          t_b2 += dot(qlo, sx[259u + xl]) + dot(qhi, sx[263u + xl]);
          t_b3 += dot(qlo, sx[387u + xl]) + dot(qhi, sx[391u + xl]);
        }
        b0 += t_b0 * sc; b1 += t_b1 * sc; b2 += t_b2 * sc; b3 += t_b3 * sc;
      }
    }
    workgroupBarrier();
  }

  let ra0 = reduce16(a0); let ra1 = reduce16(a1); let ra2 = reduce16(a2); let ra3 = reduce16(a3);
  let rb0 = reduce16(b0); let rb1 = reduce16(b1); let rb2 = reduce16(b2); let rb3 = reduce16(b3);

  if (lane == 0u) {
    let tr = cfg.total_rows;
    if (row0 < cfg.rows) {
      let base_y = t0 * tr + cfg.out_offset + row0;
      if (cfg.add_residual != 0u) {
        out_y[base_y] = out_y[base_y] + ra0;
        if (tc > 1u) { out_y[base_y + tr]      = out_y[base_y + tr]      + ra1; }
        if (tc > 2u) { out_y[base_y + tr * 2u] = out_y[base_y + tr * 2u] + ra2; }
        if (tc > 3u) { out_y[base_y + tr * 3u] = out_y[base_y + tr * 3u] + ra3; }
      } else {
        out_y[base_y] = ra0;
        if (tc > 1u) { out_y[base_y + tr]      = ra1; }
        if (tc > 2u) { out_y[base_y + tr * 2u] = ra2; }
        if (tc > 3u) { out_y[base_y + tr * 3u] = ra3; }
      }
    }
    if (row1 < cfg.rows) {
      let base_y = t0 * tr + cfg.out_offset + row1;
      if (cfg.add_residual != 0u) {
        out_y[base_y] = out_y[base_y] + rb0;
        if (tc > 1u) { out_y[base_y + tr]      = out_y[base_y + tr]      + rb1; }
        if (tc > 2u) { out_y[base_y + tr * 2u] = out_y[base_y + tr * 2u] + rb2; }
        if (tc > 3u) { out_y[base_y + tr * 3u] = out_y[base_y + tr * 3u] + rb3; }
      } else {
        out_y[base_y] = rb0;
        if (tc > 1u) { out_y[base_y + tr]      = rb1; }
        if (tc > 2u) { out_y[base_y + tr * 2u] = rb2; }
        if (tc > 3u) { out_y[base_y + tr * 3u] = rb3; }
      }
    }
  }
}
"#;

const WGSL_MATMUL_Q4_0_FALLBACK: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct MmParams    { rows: u32, cols: u32, out_offset: u32, total_rows: u32, add_residual: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: MmParams;
@group(0) @binding(2) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t0 = wg_id.y * 8u;
  if (t0 >= batch.batch_size) { return; }
  let tc = min(8u, batch.batch_size - t0);
  let lid = lid_v.x;
  let row_in_wg = lid >> 4u;
  let lane = lid & 15u;
  let row = wg_id.x * 8u + row_in_wg;
  let blocks_per_row = cfg.cols >> 5u;
  let stride4 = cfg.cols >> 2u;
  let bias8 = vec4<f32>(8.0);

  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;
  var acc4 = 0.0; var acc5 = 0.0; var acc6 = 0.0; var acc7 = 0.0;

  if (row < cfg.rows) {
    let row_base = row * blocks_per_row;
    let base_t0 = t0 * stride4;
    for (var b = lane; b < blocks_per_row; b += 16u) {
      let bi = row_base + b;
      let q4 = qs[bi];
      let scale = scales[bi];
      let xb4 = base_t0 + (b << 3u);
      var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;
      var b4 = 0.0; var b5 = 0.0; var b6 = 0.0; var b7 = 0.0;
      for (var k = 0u; k < 4u; k += 1u) {
        let p = select(select(q4.x, q4.y, k == 1u), select(q4.z, q4.w, k == 3u), k >= 2u);
        let qlo = vec4<f32>(unpack4xU8(p & 0x0F0F0F0Fu)) - bias8;
        let qhi = vec4<f32>(unpack4xU8((p >> 4u) & 0x0F0F0F0Fu)) - bias8;
        let o0 = xb4 + k;
        b0 += dot(qlo, x[o0]) + dot(qhi, x[o0 + 4u]);
        if (tc > 1u) { let o = o0 + stride4;      b1 += dot(qlo, x[o]) + dot(qhi, x[o + 4u]); }
        if (tc > 2u) { let o = o0 + stride4 * 2u; b2 += dot(qlo, x[o]) + dot(qhi, x[o + 4u]); }
        if (tc > 3u) { let o = o0 + stride4 * 3u; b3 += dot(qlo, x[o]) + dot(qhi, x[o + 4u]); }
        if (tc > 4u) { let o = o0 + stride4 * 4u; b4 += dot(qlo, x[o]) + dot(qhi, x[o + 4u]); }
        if (tc > 5u) { let o = o0 + stride4 * 5u; b5 += dot(qlo, x[o]) + dot(qhi, x[o + 4u]); }
        if (tc > 6u) { let o = o0 + stride4 * 6u; b6 += dot(qlo, x[o]) + dot(qhi, x[o + 4u]); }
        if (tc > 7u) { let o = o0 + stride4 * 7u; b7 += dot(qlo, x[o]) + dot(qhi, x[o + 4u]); }
      }
      acc0 += b0 * scale; acc1 += b1 * scale; acc2 += b2 * scale; acc3 += b3 * scale;
      acc4 += b4 * scale; acc5 += b5 * scale; acc6 += b6 * scale; acc7 += b7 * scale;
    }
  }

  for (var ti = 0u; ti < tc; ti += 1u) {
    var v = acc0;
    if (ti == 1u) { v = acc1; }
    else if (ti == 2u) { v = acc2; }
    else if (ti == 3u) { v = acc3; }
    else if (ti == 4u) { v = acc4; }
    else if (ti == 5u) { v = acc5; }
    else if (ti == 6u) { v = acc6; }
    else if (ti == 7u) { v = acc7; }
    sdata[lid] = v;
    workgroupBarrier();
    for (var stride = 8u; stride > 0u; stride >>= 1u) {
      if (lane < stride) { sdata[lid] += sdata[lid + stride]; }
      workgroupBarrier();
    }
    if (lane == 0u && row < cfg.rows) {
      let idx = (t0 + ti) * cfg.total_rows + cfg.out_offset + row;
      if (cfg.add_residual != 0u) {
        out_y[idx] = out_y[idx] + sdata[lid];
      } else {
        out_y[idx] = sdata[lid];
      }
    }
    workgroupBarrier();
  }
}
"#;

// 4-token x 8-row L1-cached SoA Q8_0 GEMM:
// Zero shared memory, zero workgroupBarrier, 1 word live at a time (~20 live regs -> best pure-WGSL on M2!).
const WGSL_MATMUL_Q8_0_SUBGROUP: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct MmParams    { rows: u32, cols: u32, out_offset: u32, total_rows: u32, add_residual: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: MmParams;
@group(0) @binding(2) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;

fn reduce16(v_in: f32) -> f32 {
  var v = v_in;
  v += subgroupShuffleXor(v, 8u);
  v += subgroupShuffleXor(v, 4u);
  v += subgroupShuffleXor(v, 2u);
  v += subgroupShuffleXor(v, 1u);
  return v;
}

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t0 = wg_id.y * 4u;
  if (t0 >= batch.batch_size) { return; }
  let tc = min(4u, batch.batch_size - t0);
  let lid = lid_v.x;
  let row_in_wg = lid >> 4u;
  let lane = lid & 15u;
  let row = wg_id.x * 8u + row_in_wg;
  let blocks_per_row = cfg.cols >> 5u;
  let stride4 = cfg.cols >> 2u;
  let bias = vec4<f32>(128.0);
  let base_t0 = t0 * stride4;
  let s1 = select(0u, stride4, tc > 1u);
  let s2 = select(0u, stride4 * 2u, tc > 2u);
  let s3 = select(0u, stride4 * 3u, tc > 3u);

  var a0 = 0.0; var a1 = 0.0; var a2 = 0.0; var a3 = 0.0;

  if (row < cfg.rows) {
    let row_base = row * blocks_per_row;
    for (var b = lane; b < blocks_per_row; b += 16u) {
      let bi = row_base + b;
      let q_lo = qs[bi << 1u];
      let q_hi = qs[(bi << 1u) + 1u];
      let sc = scales[bi];
      let xb = base_t0 + (b << 3u);
      var t0a = 0.0; var t1a = 0.0; var t2a = 0.0; var t3a = 0.0;
      { let qv = vec4<f32>(unpack4xU8(q_lo.x)) - bias; let o = xb;      t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      { let qv = vec4<f32>(unpack4xU8(q_lo.y)) - bias; let o = xb + 1u; t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      { let qv = vec4<f32>(unpack4xU8(q_lo.z)) - bias; let o = xb + 2u; t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      { let qv = vec4<f32>(unpack4xU8(q_lo.w)) - bias; let o = xb + 3u; t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      { let qv = vec4<f32>(unpack4xU8(q_hi.x)) - bias; let o = xb + 4u; t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      { let qv = vec4<f32>(unpack4xU8(q_hi.y)) - bias; let o = xb + 5u; t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      { let qv = vec4<f32>(unpack4xU8(q_hi.z)) - bias; let o = xb + 6u; t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      { let qv = vec4<f32>(unpack4xU8(q_hi.w)) - bias; let o = xb + 7u; t0a += dot(qv, x[o]); t1a += dot(qv, x[o + s1]); t2a += dot(qv, x[o + s2]); t3a += dot(qv, x[o + s3]); }
      a0 += t0a * sc; a1 += t1a * sc; a2 += t2a * sc; a3 += t3a * sc;
    }
  }

  let r0 = reduce16(a0); let r1 = reduce16(a1); let r2 = reduce16(a2); let r3 = reduce16(a3);

  if (lane == 0u && row < cfg.rows) {
    let tr = cfg.total_rows;
    let base_y = t0 * tr + cfg.out_offset + row;
    if (cfg.add_residual != 0u) {
      out_y[base_y] = out_y[base_y] + r0;
      if (tc > 1u) { out_y[base_y + tr]      = out_y[base_y + tr]      + r1; }
      if (tc > 2u) { out_y[base_y + tr * 2u] = out_y[base_y + tr * 2u] + r2; }
      if (tc > 3u) { out_y[base_y + tr * 3u] = out_y[base_y + tr * 3u] + r3; }
    } else {
      out_y[base_y] = r0;
      if (tc > 1u) { out_y[base_y + tr]      = r1; }
      if (tc > 2u) { out_y[base_y + tr * 2u] = r2; }
      if (tc > 3u) { out_y[base_y + tr * 3u] = r3; }
    }
  }
}
"#;

const WGSL_MATMUL_Q8_0_FALLBACK: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct MmParams    { rows: u32, cols: u32, out_offset: u32, total_rows: u32, add_residual: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: MmParams;
@group(0) @binding(2) var<storage, read> qs: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> scales: array<f32>;
@group(0) @binding(4) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t0 = wg_id.y * 8u;
  if (t0 >= batch.batch_size) { return; }
  let tc = min(8u, batch.batch_size - t0);
  let lid = lid_v.x;
  let row_in_wg = lid >> 4u;
  let lane = lid & 15u;
  let row = wg_id.x * 8u + row_in_wg;
  let blocks_per_row = cfg.cols >> 5u;
  let stride4 = cfg.cols >> 2u;
  let bias = vec4<f32>(128.0);

  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;
  var acc4 = 0.0; var acc5 = 0.0; var acc6 = 0.0; var acc7 = 0.0;

  if (row < cfg.rows) {
    let row_base = row * blocks_per_row;
    let base_t0 = t0 * stride4;
    for (var b = lane; b < blocks_per_row; b += 16u) {
      let bi = row_base + b;
      let q_lo = qs[bi << 1u];
      let q_hi = qs[(bi << 1u) + 1u];
      let scale = scales[bi];
      let xb4 = base_t0 + (b << 3u);
      var b0 = 0.0; var b1 = 0.0; var b2 = 0.0; var b3 = 0.0;
      var b4 = 0.0; var b5 = 0.0; var b6 = 0.0; var b7 = 0.0;
      for (var k = 0u; k < 8u; k += 1u) {
        let p = select(
          select(select(q_lo.x, q_lo.y, k == 1u), select(q_lo.z, q_lo.w, k == 3u), k >= 2u),
          select(select(q_hi.x, q_hi.y, k == 5u), select(q_hi.z, q_hi.w, k == 7u), k >= 6u),
          k >= 4u
        );
        let qv = vec4<f32>(unpack4xU8(p)) - bias;
        let o0 = xb4 + k;
        b0 += dot(qv, x[o0]);
        if (tc > 1u) { b1 += dot(qv, x[o0 + stride4]); }
        if (tc > 2u) { b2 += dot(qv, x[o0 + stride4 * 2u]); }
        if (tc > 3u) { b3 += dot(qv, x[o0 + stride4 * 3u]); }
        if (tc > 4u) { b4 += dot(qv, x[o0 + stride4 * 4u]); }
        if (tc > 5u) { b5 += dot(qv, x[o0 + stride4 * 5u]); }
        if (tc > 6u) { b6 += dot(qv, x[o0 + stride4 * 6u]); }
        if (tc > 7u) { b7 += dot(qv, x[o0 + stride4 * 7u]); }
      }
      acc0 += b0 * scale; acc1 += b1 * scale; acc2 += b2 * scale; acc3 += b3 * scale;
      acc4 += b4 * scale; acc5 += b5 * scale; acc6 += b6 * scale; acc7 += b7 * scale;
    }
  }

  for (var ti = 0u; ti < tc; ti += 1u) {
    var v = acc0;
    if (ti == 1u) { v = acc1; }
    else if (ti == 2u) { v = acc2; }
    else if (ti == 3u) { v = acc3; }
    else if (ti == 4u) { v = acc4; }
    else if (ti == 5u) { v = acc5; }
    else if (ti == 6u) { v = acc6; }
    else if (ti == 7u) { v = acc7; }
    sdata[lid] = v;
    workgroupBarrier();
    for (var stride = 8u; stride > 0u; stride >>= 1u) {
      if (lane < stride) { sdata[lid] += sdata[lid + stride]; }
      workgroupBarrier();
    }
    if (lane == 0u && row < cfg.rows) {
      let idx = (t0 + ti) * cfg.total_rows + cfg.out_offset + row;
      if (cfg.add_residual != 0u) {
        out_y[idx] = out_y[idx] + sdata[lid];
      } else {
        out_y[idx] = sdata[lid];
      }
    }
    workgroupBarrier();
  }
}
"#;

// 4-token branch-free register-tiled F16 GEMM with lock-free hardware subgroupAdd!
const WGSL_MATMUL_F16_SUBGROUP: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct MmParams    { rows: u32, cols: u32, out_offset: u32, total_rows: u32, add_residual: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: MmParams;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t0 = wg_id.y * 4u;
  if (t0 >= batch.batch_size) { return; }
  let tc = min(4u, batch.batch_size - t0);
  let lid = lid_v.x;
  let row_in_wg = lid >> 5u;
  let lane = lid & 31u;
  let row = wg_id.x * 4u + row_in_wg;
  let quads_per_row = cfg.cols >> 3u;
  let stride4 = cfg.cols >> 2u;
  let s1 = select(0u, stride4, tc > 1u);
  let s2 = select(0u, stride4 * 2u, tc > 2u);
  let s3 = select(0u, stride4 * 3u, tc > 3u);

  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;

  if (row < cfg.rows) {
    let row_base = row * quads_per_row;
    let base_t0 = t0 * stride4;
    for (var qi = lane; qi < quads_per_row; qi += 32u) {
      let w4 = w[row_base + qi];
      let v0 = vec4<f32>(unpack2x16float(w4.x), unpack2x16float(w4.y));
      let v1 = vec4<f32>(unpack2x16float(w4.z), unpack2x16float(w4.w));
      let bx = base_t0 + (qi << 1u);
      acc0 += dot(v0, x[bx])      + dot(v1, x[bx + 1u]);
      acc1 += dot(v0, x[bx + s1]) + dot(v1, x[bx + s1 + 1u]);
      acc2 += dot(v0, x[bx + s2]) + dot(v1, x[bx + s2 + 1u]);
      acc3 += dot(v0, x[bx + s3]) + dot(v1, x[bx + s3 + 1u]);
    }
  }

  let r0 = subgroupAdd(acc0); let r1 = subgroupAdd(acc1); let r2 = subgroupAdd(acc2); let r3 = subgroupAdd(acc3);

  if (lane == 0u && row < cfg.rows) {
    let base_y = t0 * cfg.total_rows + cfg.out_offset + row;
    let tr = cfg.total_rows;
    if (cfg.add_residual != 0u) {
      out_y[base_y] = out_y[base_y] + r0;
      if (tc > 1u) { out_y[base_y + tr]      = out_y[base_y + tr]      + r1; }
      if (tc > 2u) { out_y[base_y + tr * 2u] = out_y[base_y + tr * 2u] + r2; }
      if (tc > 3u) { out_y[base_y + tr * 3u] = out_y[base_y + tr * 3u] + r3; }
    } else {
      out_y[base_y] = r0;
      if (tc > 1u) { out_y[base_y + tr]      = r1; }
      if (tc > 2u) { out_y[base_y + tr * 2u] = r2; }
      if (tc > 3u) { out_y[base_y + tr * 3u] = r3; }
    }
  }
}
"#;

const WGSL_MATMUL_F16: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct MmParams    { rows: u32, cols: u32, out_offset: u32, total_rows: u32, add_residual: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: MmParams;
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t0 = wg_id.y * 4u;
  if (t0 >= batch.batch_size) { return; }
  let tc = min(4u, batch.batch_size - t0);
  let lid = lid_v.x;
  let row_in_wg = lid >> 5u;
  let lane = lid & 31u;
  let row = wg_id.x * 4u + row_in_wg;
  let quads_per_row = cfg.cols >> 3u;
  let stride4 = cfg.cols >> 2u;

  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;

  if (row < cfg.rows) {
    let row_base = row * quads_per_row;
    for (var qi = lane; qi < quads_per_row; qi += 32u) {
      let w4 = w[row_base + qi];
      let v0 = vec4<f32>(unpack2x16float(w4.x), unpack2x16float(w4.y));
      let v1 = vec4<f32>(unpack2x16float(w4.z), unpack2x16float(w4.w));
      let base_x = t0 * stride4 + (qi << 1u);
      acc0 += dot(v0, x[base_x]) + dot(v1, x[base_x + 1u]);
      if (tc > 1u) { let o = base_x + stride4;      acc1 += dot(v0, x[o]) + dot(v1, x[o + 1u]); }
      if (tc > 2u) { let o = base_x + stride4 * 2u; acc2 += dot(v0, x[o]) + dot(v1, x[o + 1u]); }
      if (tc > 3u) { let o = base_x + stride4 * 3u; acc3 += dot(v0, x[o]) + dot(v1, x[o + 1u]); }
    }
  }

  for (var ti = 0u; ti < tc; ti += 1u) {
    var v = acc0;
    if (ti == 1u) { v = acc1; }
    else if (ti == 2u) { v = acc2; }
    else if (ti == 3u) { v = acc3; }
    sdata[lid] = v;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
      if (lane < stride) { sdata[lid] += sdata[lid + stride]; }
      workgroupBarrier();
    }
    if (lane == 0u && row < cfg.rows) {
      let idx = (t0 + ti) * cfg.total_rows + cfg.out_offset + row;
      if (cfg.add_residual != 0u) {
        out_y[idx] = out_y[idx] + sdata[lid];
      } else {
        out_y[idx] = sdata[lid];
      }
    }
    workgroupBarrier();
  }
}
"#;

const WGSL_MATMUL_F32: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct MmParams    { rows: u32, cols: u32, out_offset: u32, total_rows: u32, add_residual: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: MmParams;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read> x: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_y: array<f32>;

var<workgroup> sdata: array<f32, 128>;

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t0 = wg_id.y * 4u;
  if (t0 >= batch.batch_size) { return; }
  let tc = min(4u, batch.batch_size - t0);
  let lid = lid_v.x;
  let row_in_wg = lid >> 5u;
  let lane = lid & 31u;
  let row = wg_id.x * 4u + row_in_wg;

  var acc0 = 0.0; var acc1 = 0.0; var acc2 = 0.0; var acc3 = 0.0;

  if (row < cfg.rows) {
    let row_base = row * cfg.cols;
    for (var c = lane; c < cfg.cols; c += 32u) {
      let wv = w[row_base + c];
      let base_x = t0 * cfg.cols + c;
      acc0 += wv * x[base_x];
      if (tc > 1u) { acc1 += wv * x[base_x + cfg.cols]; }
      if (tc > 2u) { acc2 += wv * x[base_x + cfg.cols * 2u]; }
      if (tc > 3u) { acc3 += wv * x[base_x + cfg.cols * 3u]; }
    }
  }

  for (var ti = 0u; ti < tc; ti += 1u) {
    var v = acc0;
    if (ti == 1u) { v = acc1; }
    else if (ti == 2u) { v = acc2; }
    else if (ti == 3u) { v = acc3; }
    sdata[lid] = v;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride >>= 1u) {
      if (lane < stride) { sdata[lid] += sdata[lid + stride]; }
      workgroupBarrier();
    }
    if (lane == 0u && row < cfg.rows) {
      let idx = (t0 + ti) * cfg.total_rows + cfg.out_offset + row;
      if (cfg.add_residual != 0u) {
        out_y[idx] = out_y[idx] + sdata[lid];
      } else {
        out_y[idx] = sdata[lid];
      }
    }
    workgroupBarrier();
  }
}
"#;

const WGSL_ADD_BIAS_BATCH: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct BiasParams  { len: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: BiasParams;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_v: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let c = gid.x;
  let t = gid.y;
  if (c < cfg.len && t < batch.batch_size) {
    let idx = t * cfg.len + c;
    out_v[idx] = out_v[idx] + bias[c];
  }
}
"#;

const WGSL_HEAD_RMS_NORM_BATCH: &str = r#"
struct BatchParams    { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct HeadNormParams { n_heads: u32, head_dim: u32, eps_bits: u32, p3: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: HeadNormParams;
@group(0) @binding(2) var<storage, read> w: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_v: array<f32>;

var<workgroup> ssum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let h = wg_id.x;
  let t = wg_id.y;
  let lid = lid_v.x;
  if (h >= cfg.n_heads || t >= batch.batch_size) { return; }
  let base = (t * cfg.n_heads + h) * cfg.head_dim;
  var acc: f32 = 0.0;
  for (var i = lid; i < cfg.head_dim; i += 64u) {
    let v = out_v[base + i];
    acc += v * v;
  }
  ssum[lid] = acc;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { ssum[lid] += ssum[lid + stride]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(ssum[0] / f32(cfg.head_dim) + bitcast<f32>(cfg.eps_bits));
  for (var i = lid; i < cfg.head_dim; i += 64u) {
    out_v[base + i] = out_v[base + i] * inv * w[i];
  }
}
"#;

const WGSL_ROPE_AND_KV_BATCH: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct RopeParams  { n_heads: u32, n_kv_heads: u32, head_dim: u32, theta_bits: u32, half_split: u32, p5: u32, p6: u32, p7: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: RopeParams;
@group(0) @binding(2) var<storage, read_write> q: array<f32>;
@group(0) @binding(3) var<storage, read_write> k: array<f32>;
@group(0) @binding(4) var<storage, read> v: array<f32>;
@group(0) @binding(5) var<storage, read_write> kv_cache: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let t = gid.y;
  if (t >= batch.batch_size) { return; }
  let half = cfg.head_dim >> 1u;
  let pos_t = batch.base_pos + t;
  let pos_f = f32(pos_t);
  let theta = bitcast<f32>(cfg.theta_bits);
  let q_dim = cfg.n_heads * cfg.head_dim;
  let kv_dim = cfg.n_kv_heads * cfg.head_dim;
  let q_tok_off = t * q_dim;
  let kv_tok_off = t * kv_dim;

  let q_pairs = cfg.n_heads * half;
  if (idx < q_pairs) {
    let h = idx / half;
    let i = idx - h * half;
    let base = h * cfg.head_dim;
    let freq = 1.0 / pow(theta, f32(2u * i) / f32(cfg.head_dim));
    let ang = pos_f * freq;
    let c = cos(ang);
    let s = sin(ang);
    let i0 = select(base + 2u * i, base + i, cfg.half_split != 0u);
    let i1 = select(base + 2u * i + 1u, base + i + half, cfg.half_split != 0u);
    let v0 = q[q_tok_off + i0];
    let v1 = q[q_tok_off + i1];
    q[q_tok_off + i0] = v0 * c - v1 * s;
    q[q_tok_off + i1] = v1 * c + v0 * s;
  }
  let kv_pairs = cfg.n_kv_heads * half;
  if (idx < kv_pairs) {
    let h = idx / half;
    let i = idx - h * half;
    let base = h * cfg.head_dim;
    let freq = 1.0 / pow(theta, f32(2u * i) / f32(cfg.head_dim));
    let ang = pos_f * freq;
    let c = cos(ang);
    let s = sin(ang);
    let i0 = select(base + 2u * i, base + i, cfg.half_split != 0u);
    let i1 = select(base + 2u * i + 1u, base + i + half, cfg.half_split != 0u);
    let k0 = k[kv_tok_off + i0];
    let k1 = k[kv_tok_off + i1];
    let rk0 = k0 * c - k1 * s;
    let rk1 = k1 * c + k0 * s;
    k[kv_tok_off + i0] = rk0;
    k[kv_tok_off + i1] = rk1;
    let k_base = pos_t * (kv_dim * 2u);
    let v_base = k_base + kv_dim;
    kv_cache[k_base + i0] = rk0;
    kv_cache[k_base + i1] = rk1;
    kv_cache[v_base + i0] = v[kv_tok_off + i0];
    kv_cache[v_base + i1] = v[kv_tok_off + i1];
  }
}
"#;

const WGSL_GQA_ATTENTION_BATCH: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct AttnParams  { n_heads: u32, n_kv_heads: u32, head_dim: u32, max_seq_len: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: AttnParams;
@group(0) @binding(2) var<storage, read> q: array<f32>;
@group(0) @binding(3) var<storage, read> kv_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;
@group(0) @binding(5) var<storage, read_write> attn_out: array<f32>;

var<workgroup> smax: array<f32, 64>;
var<workgroup> ssum: array<f32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let h = wg_id.x;
  let t = wg_id.y;
  let lid = lid_v.x;
  if (h >= cfg.n_heads || t >= batch.batch_size) { return; }
  let kv_mul = cfg.n_heads / cfg.n_kv_heads;
  let kv_h = h / kv_mul;
  let hd = cfg.head_dim;
  let kv_dim = cfg.n_kv_heads * hd;
  let kv_stride = kv_dim * 2u;
  let q_base = (t * cfg.n_heads + h) * hd;
  let s_base = (t * cfg.n_heads + h) * cfg.max_seq_len;
  let scale = inverseSqrt(f32(hd));
  let seq_len = batch.base_pos + t + 1u;

  var lmax: f32 = -3.402823e38;
  for (var s = lid; s < seq_len; s += 64u) {
    let k_base = s * kv_stride + kv_h * hd;
    var dot_acc: f32 = 0.0;
    for (var i = 0u; i < hd; i += 1u) {
      dot_acc += q[q_base + i] * kv_cache[k_base + i];
    }
    let sc = dot_acc * scale;
    scores[s_base + s] = sc;
    if (sc > lmax) { lmax = sc; }
  }
  smax[lid] = lmax;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { smax[lid] = max(smax[lid], smax[lid + stride]); }
    workgroupBarrier();
  }
  let gmax = smax[0];

  var lsum: f32 = 0.0;
  for (var s = lid; s < seq_len; s += 64u) {
    let e = exp(scores[s_base + s] - gmax);
    scores[s_base + s] = e;
    lsum += e;
  }
  ssum[lid] = lsum;
  storageBarrier();
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) { ssum[lid] += ssum[lid + stride]; }
    workgroupBarrier();
  }
  let inv_sum = select(0.0, 1.0 / ssum[0], ssum[0] > 0.0);

  for (var i = lid; i < hd; i += 64u) {
    var acc: f32 = 0.0;
    for (var s = 0u; s < seq_len; s += 1u) {
      let w = scores[s_base + s] * inv_sum;
      acc += w * kv_cache[s * kv_stride + kv_dim + kv_h * hd + i];
    }
    attn_out[q_base + i] = acc;
  }
}
"#;

const WGSL_SILU_MUL_BATCH: &str = r#"
struct BatchParams { base_pos: u32, batch_size: u32, p2: u32, p3: u32 }
struct SiluParams  { len: u32, p1: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> batch: BatchParams;
@group(0) @binding(1) var<uniform> cfg: SiluParams;
@group(0) @binding(2) var<storage, read_write> gate: array<f32>;
@group(0) @binding(3) var<storage, read> up: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let total = batch.batch_size * cfg.len;
  if (i < total) {
    let g = gate[i];
    gate[i] = (g / (1.0 + exp(-g))) * up[i];
  }
}
"#;

// GPU-resident 2-stage ArgMax over [batch_size, vocab_size] logits -> copies only 4*B bytes to CPU!
const ARGMAX_BLOCKS: u32 = 64;

const WGSL_ARGMAX_STAGE1: &str = r#"
struct ArgmaxParams { vocab_size: u32, batch_size: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: ArgmaxParams;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> part_val: array<f32>;
@group(0) @binding(3) var<storage, read_write> part_idx: array<u32>;

var<workgroup> sval: array<f32, 256>;
var<workgroup> sidx: array<u32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t = wg_id.y;
  if (t >= cfg.batch_size) { return; }
  let lid = lid_v.x;
  let vs = cfg.vocab_size;
  let base = t * vs;
  let stride = 64u * 256u;
  var best_v: f32 = -3.402823e38;
  var best_i: u32 = 0u;
  for (var i = wg_id.x * 256u + lid; i < vs; i += stride) {
    let v = logits[base + i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  sval[lid] = best_v;
  sidx[lid] = best_i;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let ov = sval[lid + s];
      let oi = sidx[lid + s];
      if (ov > sval[lid] || (ov == sval[lid] && oi < sidx[lid])) {
        sval[lid] = ov;
        sidx[lid] = oi;
      }
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    let out_pos = t * 64u + wg_id.x;
    part_val[out_pos] = sval[0];
    part_idx[out_pos] = sidx[0];
  }
}
"#;

const WGSL_ARGMAX_STAGE2: &str = r#"
struct ArgmaxParams { vocab_size: u32, batch_size: u32, p2: u32, p3: u32 }
@group(0) @binding(0) var<uniform> cfg: ArgmaxParams;
@group(0) @binding(1) var<storage, read> part_val: array<f32>;
@group(0) @binding(2) var<storage, read> part_idx: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_idx: array<u32>;

var<workgroup> sval: array<f32, 64>;
var<workgroup> sidx: array<u32, 64>;

@compute @workgroup_size(64)
fn main(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid_v: vec3<u32>
) {
  let t = wg_id.y;
  if (t >= cfg.batch_size) { return; }
  let lid = lid_v.x;
  let pos = t * 64u + lid;
  sval[lid] = part_val[pos];
  sidx[lid] = part_idx[pos];
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (lid < s) {
      let ov = sval[lid + s];
      let oi = sidx[lid + s];
      if (ov > sval[lid] || (ov == sval[lid] && oi < sidx[lid])) {
        sval[lid] = ov;
        sidx[lid] = oi;
      }
    }
    workgroupBarrier();
  }
  if (lid == 0u) {
    out_idx[t] = sidx[0];
  }
}
"#;

// ---------------------------------------------------------------------------
// Global GPU Runtime (Singleton wgpu Device + Precompiled Compute Pipelines)
// ---------------------------------------------------------------------------

pub(crate) struct Pipelines {
    pub(crate) embed_q4: wgpu::ComputePipeline,
    pub(crate) embed_f16: wgpu::ComputePipeline,
    pub(crate) embed_f32: wgpu::ComputePipeline,
    pub(crate) rms_norm: wgpu::ComputePipeline,
    pub(crate) matvec_q4: wgpu::ComputePipeline,
    pub(crate) matvec_q8: wgpu::ComputePipeline,
    pub(crate) matvec_f16: wgpu::ComputePipeline,
    pub(crate) matvec_f32: wgpu::ComputePipeline,
    pub(crate) add_bias: wgpu::ComputePipeline,
    pub(crate) head_rms_norm: wgpu::ComputePipeline,
    pub(crate) rope_kv: wgpu::ComputePipeline,
    pub(crate) gqa_attn: wgpu::ComputePipeline,
    pub(crate) silu_mul: wgpu::ComputePipeline,
    pub(crate) embed_batch_q4: wgpu::ComputePipeline,
    pub(crate) embed_batch_f16: wgpu::ComputePipeline,
    pub(crate) embed_batch_f32: wgpu::ComputePipeline,
    pub(crate) rms_norm_batch: wgpu::ComputePipeline,
    pub(crate) matmul_q4: wgpu::ComputePipeline,
    pub(crate) matmul_q4_tile: u32,
    pub(crate) matmul_q4_rows: u32,
    pub(crate) matmul_q8: wgpu::ComputePipeline,
    pub(crate) matmul_q8_tile: u32,
    pub(crate) matmul_q8_rows: u32,
    pub(crate) matmul_f16: wgpu::ComputePipeline,
    pub(crate) matmul_f16_tile: u32,
    pub(crate) matmul_f32: wgpu::ComputePipeline,
    pub(crate) add_bias_batch: wgpu::ComputePipeline,
    pub(crate) head_rms_norm_batch: wgpu::ComputePipeline,
    pub(crate) rope_kv_batch: wgpu::ComputePipeline,
    pub(crate) gqa_attn_batch: wgpu::ComputePipeline,
    pub(crate) silu_mul_batch: wgpu::ComputePipeline,
    pub(crate) argmax_stage1: wgpu::ComputePipeline,
    pub(crate) argmax_stage2: wgpu::ComputePipeline,
}

pub struct PinotGpuRuntime {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    pub(crate) max_storage_binding: u64,
    adapter_label: String,
    backend_short: String,
    pub(crate) p: Pipelines,
    #[cfg(target_vendor = "apple")]
    pub(crate) metal_matrix: Option<Arc<solid_gpu::metal_matrix::MetalMatrixEngine>>,
}

static GLOBAL_GPU: OnceLock<Option<Arc<PinotGpuRuntime>>> = OnceLock::new();

impl PinotGpuRuntime {
    pub fn try_global() -> Option<Arc<Self>> {
        if let Ok(v) = std::env::var("PINOT_CPU") {
            let low = v.trim().to_ascii_lowercase();
            if low == "1" || low == "true" || low == "yes" {
                return None;
            }
        }
        GLOBAL_GPU
            .get_or_init(|| match Self::init_new() {
                Ok(rt) => Some(Arc::new(rt)),
                Err(e) => {
                    eprintln!("[pinot-gpu] hardware GPU init failed (falling back to CPU): {e}");
                    None
                }
            })
            .clone()
    }

    pub fn backend_label(&self) -> &str {
        &self.adapter_label
    }

    pub fn backend_short(&self) -> &str {
        &self.backend_short
    }

    fn init_new() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = futures::executor::block_on(instance.request_adapter(
            &wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            },
        ))
        .map_err(|e| anyhow!("no wgpu adapter available: {e}"))?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            bail!("ignoring software/CPU wgpu adapter '{}'", info.name);
        }

        let adapter_limits = adapter.limits();
        let adapter_features = adapter.features();
        let use_subgroups = adapter_features.contains(wgpu::Features::SUBGROUP)
            && matches!(info.backend, wgpu::Backend::Metal | wgpu::Backend::Vulkan);
        eprintln!(
            "[pinot-gpu] adapter='{}' backend={:?} subgroups={} max_bind={} MiB",
            info.name,
            info.backend,
            use_subgroups,
            adapter_limits.max_storage_buffer_binding_size / (1024 * 1024)
        );

        let mut req_features = wgpu::Features::empty();
        if use_subgroups {
            req_features |= wgpu::Features::SUBGROUP;
        }
        let mut req_limits =
            wgpu::Limits::downlevel_defaults().using_resolution(adapter_limits.clone());
        req_limits.max_buffer_size = adapter_limits.max_buffer_size;
        req_limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size;
        req_limits.max_storage_buffers_per_shader_stage =
            adapter_limits.max_storage_buffers_per_shader_stage.min(16);
        let max_storage_binding = req_limits.max_storage_buffer_binding_size as u64;

        let (device, queue) = futures::executor::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("solid-pinot-gpu"),
                required_features: req_features,
                required_limits: req_limits,
                ..Default::default()
            },
        ))
        .map_err(|e| anyhow!("failed to open wgpu device: {e}"))?;

        let mk = |label: &str, src: &str| -> Result<wgpu::ComputePipeline> {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            let info = futures::executor::block_on(module.get_compilation_info());
            let mut errs = String::new();
            for m in &info.messages {
                if m.message_type == wgpu::CompilationMessageType::Error {
                    errs.push_str(&format!("\n  {:?}: {}", m.location, m.message));
                }
            }
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(err) = futures::executor::block_on(scope.pop()) {
                bail!("WGSL pipeline '{label}' validation error: {err}{errs}");
            }
            Ok(pipe)
        };

        // Compile subgroup-accelerated matvec/matmul/norm kernels with automatic portable fallback.
        let rms_norm = if use_subgroups {
            mk("pinot_rms_norm_sg", WGSL_RMS_NORM_SUBGROUP).unwrap_or_else(|e| {
                eprintln!("[pinot-gpu] rms_norm_sg fallback: {e}");
                mk("pinot_rms_norm", WGSL_RMS_NORM).expect("fallback rms_norm")
            })
        } else {
            mk("pinot_rms_norm", WGSL_RMS_NORM)?
        };
        let matvec_q4 = if use_subgroups {
            mk("pinot_matvec_q4_sg", WGSL_MATVEC_Q4_0_SUBGROUP).unwrap_or_else(|e| {
                eprintln!("[pinot-gpu] matvec_q4_sg fallback: {e}");
                mk("pinot_matvec_q4", WGSL_MATVEC_Q4_0_FALLBACK).expect("fallback matvec_q4")
            })
        } else {
            mk("pinot_matvec_q4", WGSL_MATVEC_Q4_0_FALLBACK)?
        };
        let matvec_q8 = if use_subgroups {
            mk("pinot_matvec_q8_sg", WGSL_MATVEC_Q8_0_SUBGROUP).unwrap_or_else(|e| {
                eprintln!("[pinot-gpu] matvec_q8_sg fallback: {e}");
                mk("pinot_matvec_q8", WGSL_MATVEC_Q8_0_FALLBACK).expect("fallback matvec_q8")
            })
        } else {
            mk("pinot_matvec_q8", WGSL_MATVEC_Q8_0_FALLBACK)?
        };
        let matvec_f16 = if use_subgroups {
            mk("pinot_matvec_f16_sg", WGSL_MATVEC_F16_SUBGROUP).unwrap_or_else(|e| {
                eprintln!("[pinot-gpu] matvec_f16_sg fallback: {e}");
                mk("pinot_matvec_f16", WGSL_MATVEC_F16_FALLBACK).expect("fallback matvec_f16")
            })
        } else {
            mk("pinot_matvec_f16", WGSL_MATVEC_F16_FALLBACK)?
        };
        let (matmul_q4, matmul_q4_tile, matmul_q4_rows) = if use_subgroups {
            match mk("pinot_matmul_q4_sg", WGSL_MATMUL_Q4_0_SUBGROUP) {
                Ok(pipe) => (pipe, 4u32, 16u32),
                Err(e) => {
                    eprintln!("[pinot-gpu] matmul_q4_sg fallback: {e}");
                    (mk("pinot_matmul_q4", WGSL_MATMUL_Q4_0_FALLBACK)?, 8u32, 8u32)
                }
            }
        } else {
            (mk("pinot_matmul_q4", WGSL_MATMUL_Q4_0_FALLBACK)?, 8u32, 8u32)
        };
        let (matmul_q8, matmul_q8_tile, matmul_q8_rows) = if use_subgroups {
            match mk("pinot_matmul_q8_sg", WGSL_MATMUL_Q8_0_SUBGROUP) {
                Ok(pipe) => (pipe, 4u32, 8u32),
                Err(e) => {
                    eprintln!("[pinot-gpu] matmul_q8_sg fallback: {e}");
                    (mk("pinot_matmul_q8", WGSL_MATMUL_Q8_0_FALLBACK)?, 8u32, 8u32)
                }
            }
        } else {
            (mk("pinot_matmul_q8", WGSL_MATMUL_Q8_0_FALLBACK)?, 8u32, 8u32)
        };
        let (matmul_f16, matmul_f16_tile) = if use_subgroups {
            match mk("pinot_matmul_f16_sg", WGSL_MATMUL_F16_SUBGROUP) {
                Ok(pipe) => (pipe, 4u32),
                Err(e) => {
                    eprintln!("[pinot-gpu] matmul_f16_sg fallback: {e}");
                    (mk("pinot_matmul_f16", WGSL_MATMUL_F16)?, 4u32)
                }
            }
        } else {
            (mk("pinot_matmul_f16", WGSL_MATMUL_F16)?, 4u32)
        };

        let p = Pipelines {
            embed_q4: mk("pinot_embed_q4", WGSL_EMBED_Q4_0)?,
            embed_f16: mk("pinot_embed_f16", WGSL_EMBED_F16)?,
            embed_f32: mk("pinot_embed_f32", WGSL_EMBED_F32)?,
            rms_norm,
            matvec_q4,
            matvec_q8,
            matvec_f16,
            matvec_f32: mk("pinot_matvec_f32", WGSL_MATVEC_F32)?,
            add_bias: mk("pinot_add_bias", WGSL_ADD_BIAS)?,
            head_rms_norm: mk("pinot_head_rms_norm", WGSL_HEAD_RMS_NORM)?,
            rope_kv: mk("pinot_rope_kv", WGSL_ROPE_AND_KV)?,
            gqa_attn: mk("pinot_gqa_attn", WGSL_GQA_ATTENTION)?,
            silu_mul: mk("pinot_silu_mul", WGSL_SILU_MUL)?,
            embed_batch_q4: mk("pinot_embed_batch_q4", WGSL_EMBED_BATCH_Q4_0)?,
            embed_batch_f16: mk("pinot_embed_batch_f16", WGSL_EMBED_BATCH_F16)?,
            embed_batch_f32: mk("pinot_embed_batch_f32", WGSL_EMBED_BATCH_F32)?,
            rms_norm_batch: mk("pinot_rms_norm_batch", WGSL_RMS_NORM_BATCH)?,
            matmul_q4,
            matmul_q4_tile,
            matmul_q4_rows,
            matmul_q8,
            matmul_q8_tile,
            matmul_q8_rows,
            matmul_f16,
            matmul_f16_tile,
            matmul_f32: mk("pinot_matmul_f32", WGSL_MATMUL_F32)?,
            add_bias_batch: mk("pinot_add_bias_batch", WGSL_ADD_BIAS_BATCH)?,
            head_rms_norm_batch: mk("pinot_head_rms_norm_batch", WGSL_HEAD_RMS_NORM_BATCH)?,
            rope_kv_batch: mk("pinot_rope_kv_batch", WGSL_ROPE_AND_KV_BATCH)?,
            gqa_attn_batch: mk("pinot_gqa_attn_batch", WGSL_GQA_ATTENTION_BATCH)?,
            silu_mul_batch: mk("pinot_silu_mul_batch", WGSL_SILU_MUL_BATCH)?,
            argmax_stage1: mk("pinot_argmax_s1", WGSL_ARGMAX_STAGE1)?,
            argmax_stage2: mk("pinot_argmax_s2", WGSL_ARGMAX_STAGE2)?,
        };

        let backend_name = match info.backend {
            wgpu::Backend::Metal => "Metal",
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Dx12 => "DX12",
            wgpu::Backend::Gl => "OpenGL",
            wgpu::Backend::BrowserWebGpu => "WebGPU",
            _ => "GPU",
        };
        let backend_short = backend_name.to_ascii_lowercase();
        let adapter_label = if info.name.trim().is_empty() {
            backend_name.to_string()
        } else {
            format!("{} ({})", info.name.trim(), backend_name)
        };

        #[cfg(target_vendor = "apple")]
        let metal_matrix = {
            let disable_mm = std::env::var("PINOT_NO_METAL_MATRIX")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            if disable_mm {
                None
            } else {
                match solid_gpu::metal_matrix::MetalMatrixEngine::try_from_wgpu_device(&device) {
                    Ok(opt) => opt,
                    Err(e) => {
                        eprintln!("[pinot-gpu] Metal simdgroup_matrix init warning: {e}");
                        None
                    }
                }
            }
        };

        Ok(Self {
            device,
            queue,
            max_storage_binding,
            adapter_label,
            backend_short,
            p,
            #[cfg(target_vendor = "apple")]
            metal_matrix,
        })
    }

    fn upload_uniform_u32(&self, words: &[u32]) -> wgpu::Buffer {
        let mut bytes = Vec::with_capacity((words.len() * 4).max(16));
        for &w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        while bytes.len() < 16 || bytes.len() % 16 != 0 {
            bytes.push(0);
        }
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-uni"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buf, 0, &bytes);
        buf
    }

    fn upload_storage_bytes(&self, data: &[u8]) -> wgpu::Buffer {
        let aligned = ((data.len() + 3) & !3).max(4);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-weight"),
            size: aligned as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        const CHUNK: usize = 32 * 1024 * 1024;
        let full_aligned = data.len() - (data.len() % 4);
        let mut off = 0usize;
        while off < full_aligned {
            let end = (off + CHUNK).min(full_aligned);
            self.queue.write_buffer(&buf, off as u64, &data[off..end]);
            // Flush & reclaim wgpu staging buffers incrementally so loading 7B+ bottles
            // never accumulates multi-gigabyte pending staging RAM on 16 GiB hosts!
            if end - off >= 8 * 1024 * 1024 {
                self.queue.submit(std::iter::empty());
                let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            }
            off = end;
        }
        if full_aligned < data.len() {
            let mut tail = [0u8; 4];
            let rem = data.len() - full_aligned;
            tail[..rem].copy_from_slice(&data[full_aligned..]);
            self.queue.write_buffer(&buf, full_aligned as u64, &tail);
        }
        buf
    }
}

// ---------------------------------------------------------------------------
// GPU-Resident Weight Buffers (`PinotGpuModel`)
// ---------------------------------------------------------------------------

struct GpuMatrixChunk {
    rows: u32,
    row_start: u32,
    total_rows: u32,
    add_residual: u32,
    buf: wgpu::Buffer,
    scales_buf: Option<wgpu::Buffer>,
    mv_uniform: wgpu::Buffer,
    mm_uniform: wgpu::Buffer,
    emb_uniform: wgpu::Buffer,
}

struct GpuMatrix {
    dtype: GpuMatDtype,
    cols: u32,
    chunks: Vec<GpuMatrixChunk>,
}

struct GpuLayer {
    attn_norm: wgpu::Buffer,
    w_q: GpuMatrix,
    b_q: Option<wgpu::Buffer>,
    w_k: GpuMatrix,
    b_k: Option<wgpu::Buffer>,
    w_v: GpuMatrix,
    b_v: Option<wgpu::Buffer>,
    q_norm: Option<wgpu::Buffer>,
    k_norm: Option<wgpu::Buffer>,
    w_o: GpuMatrix,
    ffn_norm: wgpu::Buffer,
    w_gate: GpuMatrix,
    w_up: GpuMatrix,
    w_down: GpuMatrix,
}

struct ModelUniforms {
    norm_dim: wgpu::Buffer,
    norm_dim_last: wgpu::Buffer,
    bias_q: wgpu::Buffer,
    bias_kv: wgpu::Buffer,
    q_norm: wgpu::Buffer,
    k_norm: wgpu::Buffer,
    rope: wgpu::Buffer,
    attn: wgpu::Buffer,
    silu: wgpu::Buffer,
}

pub struct PinotGpuModel {
    rt: Arc<PinotGpuRuntime>,
    pub arch: PinotArchConfig,
    pub max_seq_len: usize,
    token_emb: GpuMatrix,
    lm_head: Option<GpuMatrix>,
    final_norm: wgpu::Buffer,
    layers: Vec<GpuLayer>,
    uniforms: ModelUniforms,
}

trait TensorSource {
    fn get_tensor(&self, name: &str) -> Result<(&TensorEntry, &[u8])>;
}

impl TensorSource for PinotBottle {
    fn get_tensor(&self, name: &str) -> Result<(&TensorEntry, &[u8])> {
        self.tensor(name)
    }
}

impl<'a> TensorSource for PinotBottleView<'a> {
    fn get_tensor(&self, name: &str) -> Result<(&TensorEntry, &[u8])> {
        self.tensor(name)
    }
}

pub fn is_arch_gpu_compatible(arch: &PinotArchConfig) -> bool {
    let d = arch.dim;
    let qd = arch.q_dim();
    let kvd = arch.kv_dim();
    let hd = arch.hidden_dim;
    let head_dim = arch.head_dim();
    d >= 32
        && d % 32 == 0
        && qd >= 32
        && qd % 32 == 0
        && kvd >= 32
        && kvd % 32 == 0
        && hd >= 32
        && hd % 32 == 0
        && head_dim >= 2
        && head_dim % 2 == 0
}

impl PinotGpuModel {
    pub fn try_from_bottle(bottle: &PinotBottle) -> Result<Option<Self>> {
        Self::try_from_source(&bottle.header.arch, bottle, LmHeadQuant::from_env())
    }

    pub fn try_from_bottle_with_lm_quant(
        bottle: &PinotBottle,
        lm_quant: LmHeadQuant,
    ) -> Result<Option<Self>> {
        Self::try_from_source(&bottle.header.arch, bottle, lm_quant)
    }

    pub fn try_from_view(view: &PinotBottleView<'_>) -> Result<Option<Self>> {
        Self::try_from_source(&view.header.arch, view, LmHeadQuant::from_env())
    }

    pub fn try_from_view_with_lm_quant(
        view: &PinotBottleView<'_>,
        lm_quant: LmHeadQuant,
    ) -> Result<Option<Self>> {
        Self::try_from_source(&view.header.arch, view, lm_quant)
    }

    pub fn backend_label(&self) -> &str {
        self.rt.backend_label()
    }

    pub fn backend_short(&self) -> &str {
        self.rt.backend_short()
    }

    fn try_from_source<S: TensorSource>(
        arch: &PinotArchConfig,
        src: &S,
        lm_quant: LmHeadQuant,
    ) -> Result<Option<Self>> {
        if !is_arch_gpu_compatible(arch) {
            return Ok(None);
        }
        let Some(rt) = PinotGpuRuntime::try_global() else {
            return Ok(None);
        };

        let val_scope = rt.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom_scope = rt.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);

        let d = arch.dim;
        let qd = arch.q_dim();
        let hd = arch.hidden_dim;
        let kvd = arch.kv_dim();
        let head_dim = arch.head_dim();
        let vs = arch.vocab_size;

        let cap_seq = std::env::var("PINOT_MAX_SEQ_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_GPU_MAX_SEQ_LEN)
            .clamp(256, 32768);
        let max_seq_len = arch.max_seq_len.min(cap_seq);

        let upload_mat = |name: &str, rows: usize, cols: usize, add_res: u32| -> Result<GpuMatrix> {
            let (entry, raw) = src.get_tensor(name)?;
            let dtype = entry.dtype;
            let bytes_per_row = match dtype {
                TensorStorageDtype::Q4_0 => (cols / 32) * 20,
                TensorStorageDtype::F16 => cols * 2,
                TensorStorageDtype::F32 => cols * 4,
            };
            if raw.len() != rows * bytes_per_row {
                bail!(
                    "GPU upload tensor '{name}' size {} != expected {}",
                    raw.len(),
                    rows * bytes_per_row
                );
            }
            let max_bind = rt.max_storage_binding as usize;
            let max_rows_per_chunk = ((max_bind / bytes_per_row) / 64 * 64).max(64);

            let mut chunks = Vec::new();
            let mut r0 = 0usize;
            while r0 < rows {
                let r_count = max_rows_per_chunk.min(rows - r0);
                let slice = &raw[r0 * bytes_per_row..(r0 + r_count) * bytes_per_row];
                let (buf, scales_buf) = if dtype == TensorStorageDtype::Q4_0 {
                    // Split interleaved 20-byte Q4_0 blocks into 16-byte aligned `qs` (`vec4<u32>`)
                    // and 4-byte `scales` (`f32`) for 100% coalesced 128-bit GPU reads!
                    let n_blocks = r_count * (cols / 32);
                    let mut qs_bytes = Vec::with_capacity(n_blocks * 16);
                    let mut sc_bytes = Vec::with_capacity(n_blocks * 4);
                    for blk in slice.chunks_exact(20) {
                        sc_bytes.extend_from_slice(&blk[0..4]);
                        qs_bytes.extend_from_slice(&blk[4..20]);
                    }
                    (
                        rt.upload_storage_bytes(&qs_bytes),
                        Some(rt.upload_storage_bytes(&sc_bytes)),
                    )
                } else {
                    (rt.upload_storage_bytes(slice), None)
                };

                let mv_uniform =
                    rt.upload_uniform_u32(&[r_count as u32, cols as u32, r0 as u32, add_res]);
                let mm_uniform = rt.upload_uniform_u32(&[
                    r_count as u32,
                    cols as u32,
                    r0 as u32,
                    rows as u32,
                    add_res,
                    0,
                    0,
                    0,
                ]);
                let emb_units = match dtype {
                    TensorStorageDtype::Q4_0 => (cols / 32) as u32,
                    TensorStorageDtype::F16 => (cols / 2) as u32,
                    TensorStorageDtype::F32 => cols as u32,
                };
                let emb_uniform =
                    rt.upload_uniform_u32(&[cols as u32, emb_units, r0 as u32, r_count as u32]);
                chunks.push(GpuMatrixChunk {
                    rows: r_count as u32,
                    row_start: r0 as u32,
                    total_rows: rows as u32,
                    add_residual: add_res,
                    buf,
                    scales_buf,
                    mv_uniform,
                    mm_uniform,
                    emb_uniform,
                });
                r0 += r_count;
            }
            Ok(GpuMatrix {
                dtype: GpuMatDtype::from(dtype),
                cols: cols as u32,
                chunks,
            })
        };

        // Quantizes an F16/F32 LM-head tensor on-load into SoA Q8_0 (1.78x less traffic) or
        // SoA Q4_0 (3.2x less traffic) for higher Apple Metal memory-bandwidth efficiency.
        let upload_lm_head_quantized =
            |name: &str, rows: usize, cols: usize, qmode: LmHeadQuant| -> Result<GpuMatrix> {
                let (entry, raw) = src.get_tensor(name)?;
                if qmode == LmHeadQuant::KeepOriginal
                    || entry.dtype == TensorStorageDtype::Q4_0
                    || cols % 32 != 0
                {
                    return upload_mat(name, rows, cols, 0);
                }
                let src_bytes_per_row = match entry.dtype {
                    TensorStorageDtype::F16 => cols * 2,
                    TensorStorageDtype::F32 => cols * 4,
                    TensorStorageDtype::Q4_0 => unreachable!(),
                };
                if raw.len() != rows * src_bytes_per_row {
                    bail!(
                        "GPU LM-head '{name}' size {} != expected {}",
                        raw.len(),
                        rows * src_bytes_per_row
                    );
                }
                let blocks_per_row = cols / 32;
                let (dst_dtype, qs_bytes_per_block) = match qmode {
                    LmHeadQuant::Q8_0 => (GpuMatDtype::Q8_0, 32usize),
                    LmHeadQuant::Q4_0 => (GpuMatDtype::Q4_0, 16usize),
                    LmHeadQuant::KeepOriginal => unreachable!(),
                };
                let dst_bytes_per_row = blocks_per_row * qs_bytes_per_block;
                let max_bind = rt.max_storage_binding as usize;
                let max_rows_per_chunk = ((max_bind / dst_bytes_per_row) / 64 * 64).max(64);

                let mut chunks = Vec::new();
                let mut r0 = 0usize;
                let mut block_vals = [0.0f32; 32];
                while r0 < rows {
                    let r_count = max_rows_per_chunk.min(rows - r0);
                    let n_blocks = r_count * blocks_per_row;
                    let mut qs_bytes = Vec::with_capacity(n_blocks * qs_bytes_per_block);
                    let mut sc_bytes = Vec::with_capacity(n_blocks * 4);

                    for r in r0..(r0 + r_count) {
                        let row_raw = &raw[r * src_bytes_per_row..(r + 1) * src_bytes_per_row];
                        for b in 0..blocks_per_row {
                            let mut amax = 0.0f32;
                            match entry.dtype {
                                TensorStorageDtype::F16 => {
                                    let off = b * 64;
                                    for j in 0..32 {
                                        let bits = u16::from_le_bytes([
                                            row_raw[off + j * 2],
                                            row_raw[off + j * 2 + 1],
                                        ]);
                                        let v = solid_pinot_core::f16_to_f32(bits);
                                        block_vals[j] = v;
                                        let av = v.abs();
                                        if av > amax {
                                            amax = av;
                                        }
                                    }
                                }
                                TensorStorageDtype::F32 => {
                                    let off = b * 128;
                                    for j in 0..32 {
                                        let v = f32::from_le_bytes([
                                            row_raw[off + j * 4],
                                            row_raw[off + j * 4 + 1],
                                            row_raw[off + j * 4 + 2],
                                            row_raw[off + j * 4 + 3],
                                        ]);
                                        block_vals[j] = v;
                                        let av = v.abs();
                                        if av > amax {
                                            amax = av;
                                        }
                                    }
                                }
                                TensorStorageDtype::Q4_0 => unreachable!(),
                            }
                            match qmode {
                                LmHeadQuant::Q8_0 => {
                                    let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                                    sc_bytes.extend_from_slice(&scale.to_le_bytes());
                                    for j in 0..32 {
                                        let q = (block_vals[j] * inv).round().clamp(-127.0, 127.0)
                                            as i32;
                                        qs_bytes.push((q + 128) as u8);
                                    }
                                }
                                LmHeadQuant::Q4_0 => {
                                    let scale = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                                    sc_bytes.extend_from_slice(&scale.to_le_bytes());
                                    for j in 0..16 {
                                        let lo = ((block_vals[j] * inv).round().clamp(-8.0, 7.0)
                                            as i32
                                            + 8) as u8;
                                        let hi = ((block_vals[j + 16] * inv)
                                            .round()
                                            .clamp(-8.0, 7.0)
                                            as i32
                                            + 8) as u8;
                                        qs_bytes.push((lo & 0x0F) | ((hi & 0x0F) << 4));
                                    }
                                }
                                LmHeadQuant::KeepOriginal => unreachable!(),
                            }
                        }
                    }

                    let buf = rt.upload_storage_bytes(&qs_bytes);
                    let scales_buf = Some(rt.upload_storage_bytes(&sc_bytes));
                    let mv_uniform =
                        rt.upload_uniform_u32(&[r_count as u32, cols as u32, r0 as u32, 0]);
                    let mm_uniform = rt.upload_uniform_u32(&[
                        r_count as u32,
                        cols as u32,
                        r0 as u32,
                        rows as u32,
                        0,
                        0,
                        0,
                        0,
                    ]);
                    let emb_uniform = rt.upload_uniform_u32(&[
                        cols as u32,
                        blocks_per_row as u32,
                        r0 as u32,
                        r_count as u32,
                    ]);
                    chunks.push(GpuMatrixChunk {
                        rows: r_count as u32,
                        row_start: r0 as u32,
                        total_rows: rows as u32,
                        add_residual: 0,
                        buf,
                        scales_buf,
                        mv_uniform,
                        mm_uniform,
                        emb_uniform,
                    });
                    r0 += r_count;
                }
                Ok(GpuMatrix {
                    dtype: dst_dtype,
                    cols: cols as u32,
                    chunks,
                })
            };

        let upload_f32_req = |name: &str| -> Result<wgpu::Buffer> {
            let (entry, raw) = src.get_tensor(name)?;
            if entry.dtype != TensorStorageDtype::F32 {
                bail!("expected F32 vector for '{name}'");
            }
            Ok(rt.upload_storage_bytes(raw))
        };
        let upload_f32_opt = |name: &str| -> Option<wgpu::Buffer> {
            let (entry, raw) = src.get_tensor(name).ok()?;
            if entry.dtype != TensorStorageDtype::F32 {
                return None;
            }
            Some(rt.upload_storage_bytes(raw))
        };

        let token_emb = upload_mat("token_emb", vs, d, 0)?;
        let mut layers = Vec::with_capacity(arch.n_layers);
        for l in 0..arch.n_layers {
            layers.push(GpuLayer {
                attn_norm: upload_f32_req(&format!("layers.{l}.attn_norm"))?,
                w_q: upload_mat(&format!("layers.{l}.w_q"), qd, d, 0)?,
                b_q: upload_f32_opt(&format!("layers.{l}.b_q")),
                w_k: upload_mat(&format!("layers.{l}.w_k"), kvd, d, 0)?,
                b_k: upload_f32_opt(&format!("layers.{l}.b_k")),
                w_v: upload_mat(&format!("layers.{l}.w_v"), kvd, d, 0)?,
                b_v: upload_f32_opt(&format!("layers.{l}.b_v")),
                q_norm: upload_f32_opt(&format!("layers.{l}.q_norm")),
                k_norm: upload_f32_opt(&format!("layers.{l}.k_norm")),
                w_o: upload_mat(&format!("layers.{l}.w_o"), d, qd, 1)?,
                ffn_norm: upload_f32_req(&format!("layers.{l}.ffn_norm"))?,
                w_gate: upload_mat(&format!("layers.{l}.w_gate"), hd, d, 0)?,
                w_up: upload_mat(&format!("layers.{l}.w_up"), hd, d, 0)?,
                w_down: upload_mat(&format!("layers.{l}.w_down"), d, hd, 1)?,
            });
        }
        let final_norm = upload_f32_req("final_norm")?;
        let has_explicit_lm = src.get_tensor("lm_head").is_ok();
        let lm_head = if has_explicit_lm {
            Some(upload_lm_head_quantized("lm_head", vs, d, lm_quant)?)
        } else if arch.tied_lm_head {
            if lm_quant != LmHeadQuant::KeepOriginal
                && token_emb.dtype != GpuMatDtype::Q4_0
                && d % 32 == 0
            {
                Some(upload_lm_head_quantized("token_emb", vs, d, lm_quant)?)
            } else {
                None
            }
        } else {
            Some(upload_lm_head_quantized("lm_head", vs, d, lm_quant)?)
        };

        let uniforms = ModelUniforms {
            norm_dim: rt.upload_uniform_u32(&[d as u32, arch.rms_norm_eps.to_bits(), 0, 0]),
            norm_dim_last: rt.upload_uniform_u32(&[d as u32, arch.rms_norm_eps.to_bits(), 1, 0]),
            bias_q: rt.upload_uniform_u32(&[qd as u32, 0, 0, 0]),
            bias_kv: rt.upload_uniform_u32(&[kvd as u32, 0, 0, 0]),
            q_norm: rt.upload_uniform_u32(&[
                arch.n_heads as u32,
                head_dim as u32,
                arch.rms_norm_eps.to_bits(),
                0,
            ]),
            k_norm: rt.upload_uniform_u32(&[
                arch.n_kv_heads as u32,
                head_dim as u32,
                arch.rms_norm_eps.to_bits(),
                0,
            ]),
            rope: rt.upload_uniform_u32(&[
                arch.n_heads as u32,
                arch.n_kv_heads as u32,
                head_dim as u32,
                arch.rope_theta.to_bits(),
                u32::from(arch.rope_half_split),
                0,
                0,
                0,
            ]),
            attn: rt.upload_uniform_u32(&[
                arch.n_heads as u32,
                arch.n_kv_heads as u32,
                head_dim as u32,
                max_seq_len as u32,
            ]),
            silu: rt.upload_uniform_u32(&[hd as u32, 0, 0, 0]),
        };

        rt.queue.submit(std::iter::empty());
        let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());

        let oom_err = futures::executor::block_on(oom_scope.pop());
        let val_err = futures::executor::block_on(val_scope.pop());
        if let Some(err) = oom_err.or(val_err) {
            eprintln!("[pinot-gpu] GPU load failed ({err}); falling back to CPU");
            return Ok(None);
        }

        Ok(Some(Self {
            rt,
            arch: arch.clone(),
            max_seq_len,
            token_emb,
            lm_head,
            final_norm,
            layers,
            uniforms,
        }))
    }
}

// ---------------------------------------------------------------------------
// Per-Session GPU Scratch Buffers, Pre-Built BindGroups & KV Cache
// ---------------------------------------------------------------------------

struct MatDispatch {
    dtype: GpuMatDtype,
    wg_x: u32,
    bg: wgpu::BindGroup,
}

struct EmbDispatch {
    dtype: GpuMatDtype,
    wg_x: u32,
    bg: wgpu::BindGroup,
}

struct LayerDecodeBGs {
    attn_norm: wgpu::BindGroup,
    w_q: Vec<MatDispatch>,
    b_q: Option<wgpu::BindGroup>,
    w_k: Vec<MatDispatch>,
    b_k: Option<wgpu::BindGroup>,
    w_v: Vec<MatDispatch>,
    b_v: Option<wgpu::BindGroup>,
    q_norm: Option<wgpu::BindGroup>,
    k_norm: Option<wgpu::BindGroup>,
    rope_kv: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    w_o: Vec<MatDispatch>,
    ffn_norm: wgpu::BindGroup,
    w_gate: Vec<MatDispatch>,
    w_up: Vec<MatDispatch>,
    silu_mul: wgpu::BindGroup,
    w_down: Vec<MatDispatch>,
}

struct LayerBatchBGs {
    attn_norm: wgpu::BindGroup,
    w_q: Vec<MatDispatch>,
    b_q: Option<wgpu::BindGroup>,
    w_k: Vec<MatDispatch>,
    b_k: Option<wgpu::BindGroup>,
    w_v: Vec<MatDispatch>,
    b_v: Option<wgpu::BindGroup>,
    q_norm: Option<wgpu::BindGroup>,
    k_norm: Option<wgpu::BindGroup>,
    rope_kv: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    w_o: Vec<MatDispatch>,
    ffn_norm: wgpu::BindGroup,
    w_gate: Vec<MatDispatch>,
    w_up: Vec<MatDispatch>,
    silu_mul: wgpu::BindGroup,
    w_down: Vec<MatDispatch>,
}

pub struct PinotGpuSession {
    model: Arc<PinotGpuModel>,
    session_max_seq: usize,
    step_uni: wgpu::Buffer,
    batch_uni: wgpu::Buffer,
    batch_tokens: wgpu::Buffer,
    argmax_uni: wgpu::Buffer,
    x_buf: wgpu::Buffer,
    xn_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    k_buf: wgpu::Buffer,
    v_buf: wgpu::Buffer,
    attn_out_buf: wgpu::Buffer,
    gate_buf: wgpu::Buffer,
    up_buf: wgpu::Buffer,
    scores_buf: wgpu::Buffer,
    argmax_part_val_buf: wgpu::Buffer,
    argmax_part_idx_buf: wgpu::Buffer,
    logits: wgpu::Buffer,
    readback: wgpu::Buffer,
    verify_logits: wgpu::Buffer,
    verify_readback: wgpu::Buffer,
    argmax_out: wgpu::Buffer,
    argmax_readback: wgpu::Buffer,
    kv_cache: Vec<wgpu::Buffer>,
    emb_bgs: Vec<EmbDispatch>,
    layer_bgs: Vec<LayerDecodeBGs>,
    final_norm_bg: wgpu::BindGroup,
    lm_head_bgs: Vec<MatDispatch>,
    emb_batch_bgs: Vec<EmbDispatch>,
    layer_batch_bgs: Vec<LayerBatchBGs>,
    final_norm_batch_bg: wgpu::BindGroup,
    final_norm_all_batch_bg: wgpu::BindGroup,
    lm_head_batch_bgs: Vec<MatDispatch>,
    argmax_single_s1_bg: wgpu::BindGroup,
    argmax_verify_s1_bg: wgpu::BindGroup,
    argmax_s2_bg: wgpu::BindGroup,
}

impl PinotGpuSession {
    pub fn new(model: Arc<PinotGpuModel>) -> Self {
        let mseq = model.max_seq_len;
        Self::new_with_max_seq(model, mseq)
    }

    /// Creates a compact GPU session capped to `max_seq_len` tokens (e.g., `256` for speculative
    /// drafting) so KV cache & attention scores allocate only a few MiB instead of hundreds of MiB!
    pub fn new_with_max_seq(model: Arc<PinotGpuModel>, max_seq_len: usize) -> Self {
        let rt = &model.rt;
        let arch = &model.arch;
        let d = arch.dim;
        let qd = arch.q_dim();
        let hd = arch.hidden_dim;
        let kvd = arch.kv_dim();
        let vs = arch.vocab_size;
        let n_layers = arch.n_layers;
        let n_heads = arch.n_heads;
        let max_seq_len = max_seq_len.clamp(16, model.max_seq_len);
        let mb = GPU_PREFILL_MAX_BATCH;

        let mk_rw = |floats: usize, extra: wgpu::BufferUsages| -> wgpu::Buffer {
            rt.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("pinot-scratch"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };

        let step_uni = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-step-uni"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batch_uni = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-batch-uni"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batch_tokens = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-batch-tokens"),
            size: (mb * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let x = mk_rw(mb * d, wgpu::BufferUsages::empty());
        let xn = mk_rw(mb * d, wgpu::BufferUsages::empty());
        let q = mk_rw(mb * qd, wgpu::BufferUsages::empty());
        let k = mk_rw(mb * kvd, wgpu::BufferUsages::empty());
        let v = mk_rw(mb * kvd, wgpu::BufferUsages::empty());
        let attn_out = mk_rw(mb * qd, wgpu::BufferUsages::empty());
        let gate = mk_rw(mb * hd, wgpu::BufferUsages::empty());
        let up = mk_rw(mb * hd, wgpu::BufferUsages::empty());
        let scores = mk_rw(mb * n_heads * max_seq_len, wgpu::BufferUsages::empty());
        let logits = mk_rw(vs, wgpu::BufferUsages::COPY_SRC);
        let readback = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-logits-readback"),
            size: (vs * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let verify_logits = mk_rw(GPU_VERIFY_MAX_BATCH * vs, wgpu::BufferUsages::COPY_SRC);
        let verify_readback = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-verify-logits-readback"),
            size: (GPU_VERIFY_MAX_BATCH * vs * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let argmax_uni = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-argmax-uni"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let argmax_part_val = mk_rw(
            GPU_VERIFY_MAX_BATCH * ARGMAX_BLOCKS as usize,
            wgpu::BufferUsages::empty(),
        );
        let argmax_part_idx = mk_rw(
            GPU_VERIFY_MAX_BATCH * ARGMAX_BLOCKS as usize,
            wgpu::BufferUsages::empty(),
        );
        let argmax_out = mk_rw(GPU_VERIFY_MAX_BATCH, wgpu::BufferUsages::COPY_SRC);
        let argmax_readback = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pinot-argmax-readback"),
            size: (GPU_VERIFY_MAX_BATCH * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let kv_cache: Vec<wgpu::Buffer> = (0..n_layers)
            .map(|_| {
                mk_rw(
                    max_seq_len * kvd * 2,
                    wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                )
            })
            .collect();

        let mk_bg = |pipe: &wgpu::ComputePipeline, bufs: &[&wgpu::Buffer]| -> wgpu::BindGroup {
            let layout = pipe.get_bind_group_layout(0);
            let entries: Vec<wgpu::BindGroupEntry<'_>> = bufs
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            rt.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pinot-bg"),
                layout: &layout,
                entries: &entries,
            })
        };

        let mv_pipe = |dtype: GpuMatDtype| match dtype {
            GpuMatDtype::Q4_0 => &rt.p.matvec_q4,
            GpuMatDtype::Q8_0 => &rt.p.matvec_q8,
            GpuMatDtype::F16 => &rt.p.matvec_f16,
            GpuMatDtype::F32 => &rt.p.matvec_f32,
        };
        let mm_pipe = |dtype: GpuMatDtype| match dtype {
            GpuMatDtype::Q4_0 => &rt.p.matmul_q4,
            GpuMatDtype::Q8_0 => &rt.p.matmul_q8,
            GpuMatDtype::F16 => &rt.p.matmul_f16,
            GpuMatDtype::F32 => &rt.p.matmul_f32,
        };
        let emb_pipe = |dtype: GpuMatDtype| match dtype {
            GpuMatDtype::Q4_0 => &rt.p.embed_q4,
            GpuMatDtype::Q8_0 => &rt.p.embed_q4,
            GpuMatDtype::F16 => &rt.p.embed_f16,
            GpuMatDtype::F32 => &rt.p.embed_f32,
        };
        let emb_batch_pipe = |dtype: GpuMatDtype| match dtype {
            GpuMatDtype::Q4_0 => &rt.p.embed_batch_q4,
            GpuMatDtype::Q8_0 => &rt.p.embed_batch_q4,
            GpuMatDtype::F16 => &rt.p.embed_batch_f16,
            GpuMatDtype::F32 => &rt.p.embed_batch_f32,
        };

        let mk_mv_bgs = |mat: &GpuMatrix, x_buf: &wgpu::Buffer, y_buf: &wgpu::Buffer| {
            let pipe = mv_pipe(mat.dtype);
            let rows_per_wg = match mat.dtype {
                GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => 8,
                GpuMatDtype::F16 | GpuMatDtype::F32 => 4,
            };
            mat.chunks
                .iter()
                .map(|ch| {
                    let bg = if let Some(sc) = &ch.scales_buf {
                        mk_bg(pipe, &[&ch.mv_uniform, &ch.buf, sc, x_buf, y_buf])
                    } else {
                        mk_bg(pipe, &[&ch.mv_uniform, &ch.buf, x_buf, y_buf])
                    };
                    MatDispatch {
                        dtype: mat.dtype,
                        wg_x: ch.rows.div_ceil(rows_per_wg),
                        bg,
                    }
                })
                .collect::<Vec<_>>()
        };

        let mk_mm_bgs = |mat: &GpuMatrix, x_buf: &wgpu::Buffer, y_buf: &wgpu::Buffer| {
            let pipe = mm_pipe(mat.dtype);
            let rows_per_wg = match mat.dtype {
                GpuMatDtype::Q4_0 => rt.p.matmul_q4_rows,
                GpuMatDtype::Q8_0 => rt.p.matmul_q8_rows,
                GpuMatDtype::F16 | GpuMatDtype::F32 => 4,
            };
            mat.chunks
                .iter()
                .map(|ch| {
                    let bg = if let Some(sc) = &ch.scales_buf {
                        mk_bg(pipe, &[&batch_uni, &ch.mm_uniform, &ch.buf, sc, x_buf, y_buf])
                    } else {
                        mk_bg(pipe, &[&batch_uni, &ch.mm_uniform, &ch.buf, x_buf, y_buf])
                    };
                    MatDispatch {
                        dtype: mat.dtype,
                        wg_x: ch.rows.div_ceil(rows_per_wg),
                        bg,
                    }
                })
                .collect::<Vec<_>>()
        };

        let emb_wg_x = match model.token_emb.dtype {
            GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => (model.token_emb.cols / 32).div_ceil(64),
            GpuMatDtype::F16 => (model.token_emb.cols / 2).div_ceil(64),
            GpuMatDtype::F32 => model.token_emb.cols.div_ceil(64),
        };
        let emb_bgs: Vec<EmbDispatch> = model
            .token_emb
            .chunks
            .iter()
            .map(|ch| {
                let pipe = emb_pipe(model.token_emb.dtype);
                let bg = if let Some(sc) = &ch.scales_buf {
                    mk_bg(pipe, &[&step_uni, &ch.emb_uniform, &ch.buf, sc, &x])
                } else {
                    mk_bg(pipe, &[&step_uni, &ch.emb_uniform, &ch.buf, &x])
                };
                EmbDispatch {
                    dtype: model.token_emb.dtype,
                    wg_x: emb_wg_x,
                    bg,
                }
            })
            .collect();
        let emb_batch_bgs: Vec<EmbDispatch> = model
            .token_emb
            .chunks
            .iter()
            .map(|ch| {
                let pipe = emb_batch_pipe(model.token_emb.dtype);
                let bg = if let Some(sc) = &ch.scales_buf {
                    mk_bg(
                        pipe,
                        &[&batch_uni, &ch.emb_uniform, &batch_tokens, &ch.buf, sc, &x],
                    )
                } else {
                    mk_bg(
                        pipe,
                        &[&batch_uni, &ch.emb_uniform, &batch_tokens, &ch.buf, &x],
                    )
                };
                EmbDispatch {
                    dtype: model.token_emb.dtype,
                    wg_x: emb_wg_x,
                    bg,
                }
            })
            .collect();

        let u = &model.uniforms;
        let mut layer_bgs = Vec::with_capacity(n_layers);
        let mut layer_batch_bgs = Vec::with_capacity(n_layers);

        for (l, layer) in model.layers.iter().enumerate() {
            layer_bgs.push(LayerDecodeBGs {
                attn_norm: mk_bg(&rt.p.rms_norm, &[&u.norm_dim, &x, &layer.attn_norm, &xn]),
                w_q: mk_mv_bgs(&layer.w_q, &xn, &q),
                b_q: layer
                    .b_q
                    .as_ref()
                    .map(|b| mk_bg(&rt.p.add_bias, &[&u.bias_q, b, &q])),
                w_k: mk_mv_bgs(&layer.w_k, &xn, &k),
                b_k: layer
                    .b_k
                    .as_ref()
                    .map(|b| mk_bg(&rt.p.add_bias, &[&u.bias_kv, b, &k])),
                w_v: mk_mv_bgs(&layer.w_v, &xn, &v),
                b_v: layer
                    .b_v
                    .as_ref()
                    .map(|b| mk_bg(&rt.p.add_bias, &[&u.bias_kv, b, &v])),
                q_norm: layer
                    .q_norm
                    .as_ref()
                    .map(|w| mk_bg(&rt.p.head_rms_norm, &[&u.q_norm, w, &q])),
                k_norm: layer
                    .k_norm
                    .as_ref()
                    .map(|w| mk_bg(&rt.p.head_rms_norm, &[&u.k_norm, w, &k])),
                rope_kv: mk_bg(
                    &rt.p.rope_kv,
                    &[&step_uni, &u.rope, &q, &k, &v, &kv_cache[l]],
                ),
                attn: mk_bg(
                    &rt.p.gqa_attn,
                    &[&step_uni, &u.attn, &q, &kv_cache[l], &scores, &attn_out],
                ),
                w_o: mk_mv_bgs(&layer.w_o, &attn_out, &x),
                ffn_norm: mk_bg(&rt.p.rms_norm, &[&u.norm_dim, &x, &layer.ffn_norm, &xn]),
                w_gate: mk_mv_bgs(&layer.w_gate, &xn, &gate),
                w_up: mk_mv_bgs(&layer.w_up, &xn, &up),
                silu_mul: mk_bg(&rt.p.silu_mul, &[&u.silu, &gate, &up]),
                w_down: mk_mv_bgs(&layer.w_down, &gate, &x),
            });

            layer_batch_bgs.push(LayerBatchBGs {
                attn_norm: mk_bg(
                    &rt.p.rms_norm_batch,
                    &[&batch_uni, &u.norm_dim, &x, &layer.attn_norm, &xn],
                ),
                w_q: mk_mm_bgs(&layer.w_q, &xn, &q),
                b_q: layer
                    .b_q
                    .as_ref()
                    .map(|b| mk_bg(&rt.p.add_bias_batch, &[&batch_uni, &u.bias_q, b, &q])),
                w_k: mk_mm_bgs(&layer.w_k, &xn, &k),
                b_k: layer
                    .b_k
                    .as_ref()
                    .map(|b| mk_bg(&rt.p.add_bias_batch, &[&batch_uni, &u.bias_kv, b, &k])),
                w_v: mk_mm_bgs(&layer.w_v, &xn, &v),
                b_v: layer
                    .b_v
                    .as_ref()
                    .map(|b| mk_bg(&rt.p.add_bias_batch, &[&batch_uni, &u.bias_kv, b, &v])),
                q_norm: layer.q_norm.as_ref().map(|w| {
                    mk_bg(
                        &rt.p.head_rms_norm_batch,
                        &[&batch_uni, &u.q_norm, w, &q],
                    )
                }),
                k_norm: layer.k_norm.as_ref().map(|w| {
                    mk_bg(
                        &rt.p.head_rms_norm_batch,
                        &[&batch_uni, &u.k_norm, w, &k],
                    )
                }),
                rope_kv: mk_bg(
                    &rt.p.rope_kv_batch,
                    &[&batch_uni, &u.rope, &q, &k, &v, &kv_cache[l]],
                ),
                attn: mk_bg(
                    &rt.p.gqa_attn_batch,
                    &[&batch_uni, &u.attn, &q, &kv_cache[l], &scores, &attn_out],
                ),
                w_o: mk_mm_bgs(&layer.w_o, &attn_out, &x),
                ffn_norm: mk_bg(
                    &rt.p.rms_norm_batch,
                    &[&batch_uni, &u.norm_dim, &x, &layer.ffn_norm, &xn],
                ),
                w_gate: mk_mm_bgs(&layer.w_gate, &xn, &gate),
                w_up: mk_mm_bgs(&layer.w_up, &xn, &up),
                silu_mul: mk_bg(&rt.p.silu_mul_batch, &[&batch_uni, &u.silu, &gate, &up]),
                w_down: mk_mm_bgs(&layer.w_down, &gate, &x),
            });
        }

        let final_norm_bg = mk_bg(
            &rt.p.rms_norm,
            &[&u.norm_dim, &x, &model.final_norm, &xn],
        );
        let final_norm_batch_bg = mk_bg(
            &rt.p.rms_norm_batch,
            &[&batch_uni, &u.norm_dim_last, &x, &model.final_norm, &xn],
        );
        let final_norm_all_batch_bg = mk_bg(
            &rt.p.rms_norm_batch,
            &[&batch_uni, &u.norm_dim, &x, &model.final_norm, &xn],
        );
        let lm_mat = model.lm_head.as_ref().unwrap_or(&model.token_emb);
        let lm_head_bgs = mk_mv_bgs(lm_mat, &xn, &logits);
        let lm_head_batch_bgs = mk_mm_bgs(lm_mat, &xn, &verify_logits);

        let argmax_single_s1_bg = mk_bg(
            &rt.p.argmax_stage1,
            &[&argmax_uni, &logits, &argmax_part_val, &argmax_part_idx],
        );
        let argmax_verify_s1_bg = mk_bg(
            &rt.p.argmax_stage1,
            &[
                &argmax_uni,
                &verify_logits,
                &argmax_part_val,
                &argmax_part_idx,
            ],
        );
        let argmax_s2_bg = mk_bg(
            &rt.p.argmax_stage2,
            &[&argmax_uni, &argmax_part_val, &argmax_part_idx, &argmax_out],
        );

        // Eagerly zero-initialize all session buffers once through wgpu so wgpu-core marks them
        // `Initialized`. Without this, raw Metal passes (`as_hal_mut`) would leave them tracked as
        // `Uninitialized` and subsequent wgpu passes (`copy_buffer_to_buffer` / single-token WGSL)
        // would silently zero-clear live logits, argmax outputs, or KV cache!
        {
            let mut init_enc = rt
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pinot-session-init-clear"),
                });
            init_enc.clear_buffer(&step_uni, 0, None);
            init_enc.clear_buffer(&batch_uni, 0, None);
            init_enc.clear_buffer(&batch_tokens, 0, None);
            init_enc.clear_buffer(&argmax_uni, 0, None);
            init_enc.clear_buffer(&x, 0, None);
            init_enc.clear_buffer(&xn, 0, None);
            init_enc.clear_buffer(&q, 0, None);
            init_enc.clear_buffer(&k, 0, None);
            init_enc.clear_buffer(&v, 0, None);
            init_enc.clear_buffer(&attn_out, 0, None);
            init_enc.clear_buffer(&gate, 0, None);
            init_enc.clear_buffer(&up, 0, None);
            init_enc.clear_buffer(&scores, 0, None);
            init_enc.clear_buffer(&argmax_part_val, 0, None);
            init_enc.clear_buffer(&argmax_part_idx, 0, None);
            init_enc.clear_buffer(&logits, 0, None);
            init_enc.clear_buffer(&verify_logits, 0, None);
            init_enc.clear_buffer(&argmax_out, 0, None);
            for kv in &kv_cache {
                init_enc.clear_buffer(kv, 0, None);
            }
            rt.queue.submit(Some(init_enc.finish()));
        }

        Self {
            model,
            session_max_seq: max_seq_len,
            step_uni,
            batch_uni,
            batch_tokens,
            argmax_uni,
            x_buf: x,
            xn_buf: xn,
            q_buf: q,
            k_buf: k,
            v_buf: v,
            attn_out_buf: attn_out,
            gate_buf: gate,
            up_buf: up,
            scores_buf: scores,
            argmax_part_val_buf: argmax_part_val,
            argmax_part_idx_buf: argmax_part_idx,
            logits,
            readback,
            verify_logits,
            verify_readback,
            argmax_out,
            argmax_readback,
            kv_cache,
            emb_bgs,
            layer_bgs,
            final_norm_bg,
            lm_head_bgs,
            emb_batch_bgs,
            layer_batch_bgs,
            final_norm_batch_bg,
            final_norm_all_batch_bg,
            lm_head_batch_bgs,
            argmax_single_s1_bg,
            argmax_verify_s1_bg,
            argmax_s2_bg,
        }
    }

    pub fn max_seq_len(&self) -> usize {
        self.session_max_seq
    }

    pub fn sync(&self) {
        let _ = self.model.rt.device.poll(wgpu::PollType::wait_indefinitely());
    }

    pub fn clone_prefix(&self, active_pos: usize) -> Self {
        let cloned = Self::new(self.model.clone());
        self.copy_prefix_into(&cloned, active_pos);
        cloned
    }

    /// Zero-allocation GPU-to-GPU KV prefix copy (`0..active_pos`) into an existing warm session.
    pub fn copy_prefix_into(&self, dst: &Self, active_pos: usize) {
        if active_pos > 0 {
            let kvd = self.model.arch.kv_dim();
            let active_bytes = (active_pos * kvd * 2 * 4) as u64;
            let mut enc = self
                .model
                .rt
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pinot-kv-copy-into"),
                });
            for (src_b, dst_b) in self.kv_cache.iter().zip(dst.kv_cache.iter()) {
                enc.copy_buffer_to_buffer(src_b, 0, dst_b, 0, active_bytes);
            }
            self.model.rt.queue.submit(Some(enc.finish()));
        }
    }

    pub fn forward_token(
        &self,
        pos: usize,
        token: u32,
        compute_logits: bool,
    ) -> Result<Vec<f32>> {
        if pos >= self.model.max_seq_len {
            bail!(
                "Pinot GPU context length exceeded ({} >= {})",
                pos,
                self.model.max_seq_len
            );
        }
        let rt = &self.model.rt;
        let arch = &self.model.arch;
        let step_words: [u32; 4] = [pos as u32, token, 0, 0];
        let mut step_bytes = [0u8; 16];
        for (i, &w) in step_words.iter().enumerate() {
            step_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        rt.queue.write_buffer(&self.step_uni, 0, &step_bytes);

        let mut enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-decode"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pinot-decode-pass"),
                timestamp_writes: None,
            });

            let run_mv = |pass: &mut wgpu::ComputePass<'_>, items: &[MatDispatch]| {
                for item in items {
                    let pipe = match item.dtype {
                        GpuMatDtype::Q4_0 => &rt.p.matvec_q4,
                        GpuMatDtype::Q8_0 => &rt.p.matvec_q8,
                        GpuMatDtype::F16 => &rt.p.matvec_f16,
                        GpuMatDtype::F32 => &rt.p.matvec_f32,
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &item.bg, &[]);
                    pass.dispatch_workgroups(item.wg_x, 1, 1);
                }
            };

            for emb in &self.emb_bgs {
                let pipe = match emb.dtype {
                    GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => &rt.p.embed_q4,
                    GpuMatDtype::F16 => &rt.p.embed_f16,
                    GpuMatDtype::F32 => &rt.p.embed_f32,
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &emb.bg, &[]);
                pass.dispatch_workgroups(emb.wg_x, 1, 1);
            }

            let rope_wg = ((arch.n_heads.max(arch.n_kv_heads) * (arch.head_dim() / 2)) as u32)
                .div_ceil(64);
            let bias_q_wg = (arch.q_dim() as u32).div_ceil(64);
            let bias_kv_wg = (arch.kv_dim() as u32).div_ceil(64);
            let silu_wg = (arch.hidden_dim as u32).div_ceil(256);

            for l in &self.layer_bgs {
                pass.set_pipeline(&rt.p.rms_norm);
                pass.set_bind_group(0, &l.attn_norm, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                run_mv(&mut pass, &l.w_q);
                if let Some(bg) = &l.b_q {
                    pass.set_pipeline(&rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_q_wg, 1, 1);
                }
                run_mv(&mut pass, &l.w_k);
                if let Some(bg) = &l.b_k {
                    pass.set_pipeline(&rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, 1, 1);
                }
                run_mv(&mut pass, &l.w_v);
                if let Some(bg) = &l.b_v {
                    pass.set_pipeline(&rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, 1, 1);
                }
                if let Some(bg) = &l.q_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_heads as u32, 1, 1);
                }
                if let Some(bg) = &l.k_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_kv_heads as u32, 1, 1);
                }

                pass.set_pipeline(&rt.p.rope_kv);
                pass.set_bind_group(0, &l.rope_kv, &[]);
                pass.dispatch_workgroups(rope_wg, 1, 1);

                pass.set_pipeline(&rt.p.gqa_attn);
                pass.set_bind_group(0, &l.attn, &[]);
                pass.dispatch_workgroups(arch.n_heads as u32, 1, 1);

                run_mv(&mut pass, &l.w_o);

                pass.set_pipeline(&rt.p.rms_norm);
                pass.set_bind_group(0, &l.ffn_norm, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                run_mv(&mut pass, &l.w_gate);
                run_mv(&mut pass, &l.w_up);

                pass.set_pipeline(&rt.p.silu_mul);
                pass.set_bind_group(0, &l.silu_mul, &[]);
                pass.dispatch_workgroups(silu_wg, 1, 1);

                run_mv(&mut pass, &l.w_down);
            }

            if compute_logits {
                pass.set_pipeline(&rt.p.rms_norm);
                pass.set_bind_group(0, &self.final_norm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                run_mv(&mut pass, &self.lm_head_bgs);
            }
        }

        if compute_logits {
            self.submit_and_read_logits(enc.finish())
        } else {
            rt.queue.submit(Some(enc.finish()));
            let _ = rt.device.poll(wgpu::PollType::Poll);
            Ok(Vec::new())
        }
    }

    /// Encode a complete batched forward pass (`B = 2..=32` prefill or `B = 2..=8` speculative
    /// verification) using the reusable `solid-gpu` Apple Metal hardware `simdgroup_matrix`
    /// capability — zero-copy over existing `wgpu::Buffer` weights!
    #[cfg(target_vendor = "apple")]
    fn encode_batch_metal_matrix(
        &self,
        mm: &solid_gpu::metal_matrix::MetalMatrixEngine,
        base_pos: usize,
        batch: usize,
        mode: u8, // 0 = prefill (no logits), 1 = prefill (last-token logits), 2 = verify all logits, 3 = verify all + GPU argmax
    ) -> Result<wgpu::CommandBuffer> {
        use solid_gpu::metal_matrix::{
            AttnBatchParams, EmbedBatchParams, HeadNormBatchParams, MatmulParams, NormBatchParams,
            RopeBatchParams,
        };
        let rt = &self.model.rt;
        let arch = &self.model.arch;
        let b_u32 = batch as u32;
        let d = arch.dim as u32;
        let qd = arch.q_dim() as u32;
        let kvd = arch.kv_dim() as u32;
        let hd = arch.hidden_dim as u32;
        let head_dim = arch.head_dim() as u32;
        let eps_bits = arch.rms_norm_eps.to_bits();

        let mut enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-metal-sgmm-batch"),
            });

        mm.encode_on_wgpu_encoder(&mut enc, |pass| {
            let run_mat = |mat: &GpuMatrix, x_in: &wgpu::Buffer, y_out: &wgpu::Buffer, bs: u32| {
                for ch in &mat.chunks {
                    let params = MatmulParams {
                        rows: ch.rows,
                        cols: mat.cols,
                        batch_size: bs,
                        out_offset: ch.row_start,
                        total_rows: ch.total_rows,
                        add_residual: ch.add_residual,
                        block_offset: 0,
                        _pad: 0,
                    };
                    match mat.dtype {
                        GpuMatDtype::Q4_0 => pass.matmul_q4_0(
                            &ch.buf,
                            ch.scales_buf.as_ref().unwrap(),
                            x_in,
                            y_out,
                            params,
                        ),
                        GpuMatDtype::Q8_0 => pass.matmul_q8_0(
                            &ch.buf,
                            ch.scales_buf.as_ref().unwrap(),
                            x_in,
                            y_out,
                            params,
                        ),
                        GpuMatDtype::F16 => pass.matmul_f16(&ch.buf, x_in, y_out, params),
                        GpuMatDtype::F32 => pass.matmul_f32(&ch.buf, x_in, y_out, params),
                    }
                }
            };

            // 1. Embeddings
            for ch in &self.model.token_emb.chunks {
                let stride = match self.model.token_emb.dtype {
                    GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => d / 32,
                    GpuMatDtype::F16 => d / 2,
                    GpuMatDtype::F32 => d,
                };
                let ep = EmbedBatchParams {
                    dim: d,
                    stride_per_row: stride,
                    chunk_row_start: ch.row_start,
                    chunk_rows: ch.rows,
                    batch_size: b_u32,
                    _p1: 0,
                    _p2: 0,
                    _p3: 0,
                };
                match self.model.token_emb.dtype {
                    GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => pass.embed_batch_q4_0(
                        &self.batch_tokens,
                        &ch.buf,
                        ch.scales_buf.as_ref().unwrap(),
                        &self.x_buf,
                        ep,
                    ),
                    GpuMatDtype::F16 => {
                        pass.embed_batch_f16(&self.batch_tokens, &ch.buf, &self.x_buf, ep)
                    }
                    GpuMatDtype::F32 => {
                        pass.embed_batch_f32(&self.batch_tokens, &ch.buf, &self.x_buf, ep)
                    }
                }
            }

            let norm_all = NormBatchParams {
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
                base_pos: base_pos as u32,
                batch_size: b_u32,
                n_heads: arch.n_heads as u32,
                n_kv_heads: arch.n_kv_heads as u32,
                head_dim,
                theta_bits: arch.rope_theta.to_bits(),
                half_split: u32::from(arch.rope_half_split),
                _p7: 0,
            };
            let attn_p = AttnBatchParams {
                base_pos: base_pos as u32,
                batch_size: b_u32,
                n_heads: arch.n_heads as u32,
                n_kv_heads: arch.n_kv_heads as u32,
                head_dim,
                max_seq_len: self.session_max_seq as u32,
                prefix_len: 0,
                _p7: 0,
            };

            // 2. Transformer Layers — every matmul runs on Apple Silicon hardware simdgroup_matrix!
            for (li, l) in self.model.layers.iter().enumerate() {
                pass.rms_norm_batch(&self.x_buf, &l.attn_norm, &self.xn_buf, norm_all, b_u32);
                run_mat(&l.w_q, &self.xn_buf, &self.q_buf, b_u32);
                if let Some(bq) = &l.b_q {
                    pass.add_bias_batch(bq, &self.q_buf, qd, b_u32);
                }
                run_mat(&l.w_k, &self.xn_buf, &self.k_buf, b_u32);
                if let Some(bk) = &l.b_k {
                    pass.add_bias_batch(bk, &self.k_buf, kvd, b_u32);
                }
                run_mat(&l.w_v, &self.xn_buf, &self.v_buf, b_u32);
                if let Some(bv) = &l.b_v {
                    pass.add_bias_batch(bv, &self.v_buf, kvd, b_u32);
                }
                if let Some(qn) = &l.q_norm {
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
                if let Some(kn) = &l.k_norm {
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
                pass.rope_kv_batch(
                    &self.q_buf,
                    &self.k_buf,
                    &self.v_buf,
                    &self.kv_cache[li],
                    rope_p,
                );
                pass.gqa_attn_batch(
                    &self.q_buf,
                    &self.kv_cache[li],
                    &self.scores_buf,
                    &self.attn_out_buf,
                    attn_p,
                );
                run_mat(&l.w_o, &self.attn_out_buf, &self.x_buf, b_u32);

                pass.rms_norm_batch(&self.x_buf, &l.ffn_norm, &self.xn_buf, norm_all, b_u32);
                run_mat(&l.w_gate, &self.xn_buf, &self.gate_buf, b_u32);
                run_mat(&l.w_up, &self.xn_buf, &self.up_buf, b_u32);
                pass.silu_mul_batch(&self.gate_buf, &self.up_buf, hd, b_u32);
                run_mat(&l.w_down, &self.gate_buf, &self.x_buf, b_u32);
            }

            // 3. Final norm + LM head + optional GPU argmax
            let lm_mat = self.model.lm_head.as_ref().unwrap_or(&self.model.token_emb);
            match mode {
                0 => {}
                1 => {
                    let norm_last = NormBatchParams {
                        dim: d,
                        eps_bits,
                        batch_size: b_u32,
                        in_stride: d,
                        out_stride: d,
                        out_row_offset: 0xFFFFFFFFu32,
                        _p2: 0,
                        _p3: 0,
                    };
                    pass.rms_norm_batch(&self.x_buf, &self.model.final_norm, &self.xn_buf, norm_last, 1);
                    run_mat(lm_mat, &self.xn_buf, &self.logits, 1);
                }
                2 | 3 => {
                    pass.rms_norm_batch(&self.x_buf, &self.model.final_norm, &self.xn_buf, norm_all, b_u32);
                    run_mat(lm_mat, &self.xn_buf, &self.verify_logits, b_u32);
                    if mode == 3 {
                        pass.argmax_batch(
                            &self.verify_logits,
                            &self.argmax_part_val_buf,
                            &self.argmax_part_idx_buf,
                            &self.argmax_out,
                            arch.vocab_size as u32,
                            b_u32,
                        );
                    }
                }
                _ => {}
            }
        })
        .map_err(|e| anyhow!("{e}"))?;

        Ok(enc.finish())
    }

    pub fn forward_tokens_prefill_batch(
        &self,
        base_pos: usize,
        tokens: &[u32],
        compute_last_logits: bool,
    ) -> Result<Vec<f32>> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch == 1 {
            return self.forward_token(base_pos, tokens[0], compute_last_logits);
        }
        if batch > GPU_PREFILL_MAX_BATCH {
            bail!("GPU prefill batch {batch} exceeds max {GPU_PREFILL_MAX_BATCH}");
        }
        if base_pos + batch > self.model.max_seq_len {
            bail!(
                "Pinot GPU context length exceeded ({} + {} > {})",
                base_pos,
                batch,
                self.model.max_seq_len
            );
        }

        let rt = &self.model.rt;
        let arch = &self.model.arch;
        let b_u32 = batch as u32;

        let batch_words: [u32; 4] = [base_pos as u32, b_u32, 0, 0];
        let mut batch_bytes = [0u8; 16];
        for (i, &w) in batch_words.iter().enumerate() {
            batch_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        rt.queue.write_buffer(&self.batch_uni, 0, &batch_bytes);

        let mut tok_bytes = Vec::with_capacity(batch * 4);
        for &tok in tokens {
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        rt.queue.write_buffer(&self.batch_tokens, 0, &tok_bytes);

        #[cfg(target_vendor = "apple")]
        if let Some(mm) = &rt.metal_matrix {
            let mode = if compute_last_logits { 1 } else { 0 };
            let cmd = self.encode_batch_metal_matrix(mm, base_pos, batch, mode)?;
            return if compute_last_logits {
                self.submit_and_read_logits(cmd)
            } else {
                rt.queue.submit(Some(cmd));
                let _ = rt.device.poll(wgpu::PollType::Poll);
                Ok(Vec::new())
            };
        }

        let mut enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-prefill-batch"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pinot-prefill-batch-pass"),
                timestamp_writes: None,
            });

            let run_mm = |pass: &mut wgpu::ComputePass<'_>, items: &[MatDispatch]| {
                for item in items {
                    let (pipe, wg_y) = match item.dtype {
                        GpuMatDtype::Q4_0 => (&rt.p.matmul_q4, b_u32.div_ceil(rt.p.matmul_q4_tile)),
                        GpuMatDtype::Q8_0 => (&rt.p.matmul_q8, b_u32.div_ceil(rt.p.matmul_q8_tile)),
                        GpuMatDtype::F16 => (&rt.p.matmul_f16, b_u32.div_ceil(rt.p.matmul_f16_tile)),
                        GpuMatDtype::F32 => (&rt.p.matmul_f32, b_u32.div_ceil(4)),
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &item.bg, &[]);
                    pass.dispatch_workgroups(item.wg_x, wg_y, 1);
                }
            };

            for emb in &self.emb_batch_bgs {
                let pipe = match emb.dtype {
                    GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => &rt.p.embed_batch_q4,
                    GpuMatDtype::F16 => &rt.p.embed_batch_f16,
                    GpuMatDtype::F32 => &rt.p.embed_batch_f32,
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &emb.bg, &[]);
                pass.dispatch_workgroups(emb.wg_x, b_u32, 1);
            }

            let rope_wg = ((arch.n_heads.max(arch.n_kv_heads) * (arch.head_dim() / 2)) as u32)
                .div_ceil(64);
            let bias_q_wg = (arch.q_dim() as u32).div_ceil(64);
            let bias_kv_wg = (arch.kv_dim() as u32).div_ceil(64);
            let silu_wg = (b_u32 * (arch.hidden_dim as u32)).div_ceil(256);

            for l in &self.layer_batch_bgs {
                pass.set_pipeline(&rt.p.rms_norm_batch);
                pass.set_bind_group(0, &l.attn_norm, &[]);
                pass.dispatch_workgroups(1, b_u32, 1);

                run_mm(&mut pass, &l.w_q);
                if let Some(bg) = &l.b_q {
                    pass.set_pipeline(&rt.p.add_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_q_wg, b_u32, 1);
                }
                run_mm(&mut pass, &l.w_k);
                if let Some(bg) = &l.b_k {
                    pass.set_pipeline(&rt.p.add_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, b_u32, 1);
                }
                run_mm(&mut pass, &l.w_v);
                if let Some(bg) = &l.b_v {
                    pass.set_pipeline(&rt.p.add_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, b_u32, 1);
                }
                if let Some(bg) = &l.q_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_heads as u32, b_u32, 1);
                }
                if let Some(bg) = &l.k_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_kv_heads as u32, b_u32, 1);
                }

                pass.set_pipeline(&rt.p.rope_kv_batch);
                pass.set_bind_group(0, &l.rope_kv, &[]);
                pass.dispatch_workgroups(rope_wg, b_u32, 1);

                pass.set_pipeline(&rt.p.gqa_attn_batch);
                pass.set_bind_group(0, &l.attn, &[]);
                pass.dispatch_workgroups(arch.n_heads as u32, b_u32, 1);

                run_mm(&mut pass, &l.w_o);

                pass.set_pipeline(&rt.p.rms_norm_batch);
                pass.set_bind_group(0, &l.ffn_norm, &[]);
                pass.dispatch_workgroups(1, b_u32, 1);

                run_mm(&mut pass, &l.w_gate);
                run_mm(&mut pass, &l.w_up);

                pass.set_pipeline(&rt.p.silu_mul_batch);
                pass.set_bind_group(0, &l.silu_mul, &[]);
                pass.dispatch_workgroups(silu_wg, 1, 1);

                run_mm(&mut pass, &l.w_down);
            }

            if compute_last_logits {
                pass.set_pipeline(&rt.p.rms_norm_batch);
                pass.set_bind_group(0, &self.final_norm_batch_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                for item in &self.lm_head_bgs {
                    let pipe = match item.dtype {
                        GpuMatDtype::Q4_0 => &rt.p.matvec_q4,
                        GpuMatDtype::Q8_0 => &rt.p.matvec_q8,
                        GpuMatDtype::F16 => &rt.p.matvec_f16,
                        GpuMatDtype::F32 => &rt.p.matvec_f32,
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &item.bg, &[]);
                    pass.dispatch_workgroups(item.wg_x, 1, 1);
                }
            }
        }

        if compute_last_logits {
            self.submit_and_read_logits(enc.finish())
        } else {
            rt.queue.submit(Some(enc.finish()));
            let _ = rt.device.poll(wgpu::PollType::Poll);
            Ok(Vec::new())
        }
    }

    /// Single-token forward pass with GPU-resident greedy argmax (reads back only 4 bytes
    /// instead of `vocab_size * 4` bytes = 608 KB, ideal for rapid speculative drafting!).
    pub fn forward_token_argmax(&self, pos: usize, token: u32) -> Result<u32> {
        if pos >= self.session_max_seq {
            bail!(
                "Pinot GPU context length exceeded ({} >= {})",
                pos,
                self.session_max_seq
            );
        }
        let rt = &self.model.rt;
        let arch = &self.model.arch;
        #[cfg(target_vendor = "apple")]
        if let Some(mm) = &rt.metal_matrix {
            // Native Apple Metal single-encoder `solid_matvec_q4_0_soa` + `argmax_batch`
            // (~2.5-3.0 ms/tok on Riesling 500M vs ~9 ms/tok WGSL/CPU!).
            rt.queue
                .write_buffer(&self.batch_tokens, 0, &token.to_le_bytes());
            let cmd = self.encode_batch_metal_matrix(mm, pos, 1, 3)?;
            let ids = self.submit_and_read_argmax(cmd, 1)?;
            return Ok(ids[0]);
        }
        let step_words: [u32; 4] = [pos as u32, token, 0, 0];
        let mut step_bytes = [0u8; 16];
        for (i, &w) in step_words.iter().enumerate() {
            step_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        rt.queue.write_buffer(&self.step_uni, 0, &step_bytes);

        let am_words: [u32; 4] = [arch.vocab_size as u32, 1, 0, 0];
        let mut am_bytes = [0u8; 16];
        for (i, &w) in am_words.iter().enumerate() {
            am_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        rt.queue.write_buffer(&self.argmax_uni, 0, &am_bytes);

        let mut enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-decode-argmax"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pinot-decode-argmax-pass"),
                timestamp_writes: None,
            });
            let run_mv = |pass: &mut wgpu::ComputePass<'_>, items: &[MatDispatch]| {
                for item in items {
                    let pipe = match item.dtype {
                        GpuMatDtype::Q4_0 => &rt.p.matvec_q4,
                        GpuMatDtype::Q8_0 => &rt.p.matvec_q8,
                        GpuMatDtype::F16 => &rt.p.matvec_f16,
                        GpuMatDtype::F32 => &rt.p.matvec_f32,
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &item.bg, &[]);
                    pass.dispatch_workgroups(item.wg_x, 1, 1);
                }
            };
            for emb in &self.emb_bgs {
                let pipe = match emb.dtype {
                    GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => &rt.p.embed_q4,
                    GpuMatDtype::F16 => &rt.p.embed_f16,
                    GpuMatDtype::F32 => &rt.p.embed_f32,
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &emb.bg, &[]);
                pass.dispatch_workgroups(emb.wg_x, 1, 1);
            }
            let rope_wg = ((arch.n_heads.max(arch.n_kv_heads) * (arch.head_dim() / 2)) as u32)
                .div_ceil(64);
            let bias_q_wg = (arch.q_dim() as u32).div_ceil(64);
            let bias_kv_wg = (arch.kv_dim() as u32).div_ceil(64);
            let silu_wg = (arch.hidden_dim as u32).div_ceil(256);

            for l in &self.layer_bgs {
                pass.set_pipeline(&rt.p.rms_norm);
                pass.set_bind_group(0, &l.attn_norm, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                run_mv(&mut pass, &l.w_q);
                if let Some(bg) = &l.b_q {
                    pass.set_pipeline(&rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_q_wg, 1, 1);
                }
                run_mv(&mut pass, &l.w_k);
                if let Some(bg) = &l.b_k {
                    pass.set_pipeline(&rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, 1, 1);
                }
                run_mv(&mut pass, &l.w_v);
                if let Some(bg) = &l.b_v {
                    pass.set_pipeline(&rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, 1, 1);
                }
                if let Some(bg) = &l.q_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_heads as u32, 1, 1);
                }
                if let Some(bg) = &l.k_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_kv_heads as u32, 1, 1);
                }
                pass.set_pipeline(&rt.p.rope_kv);
                pass.set_bind_group(0, &l.rope_kv, &[]);
                pass.dispatch_workgroups(rope_wg, 1, 1);
                pass.set_pipeline(&rt.p.gqa_attn);
                pass.set_bind_group(0, &l.attn, &[]);
                pass.dispatch_workgroups(arch.n_heads as u32, 1, 1);
                run_mv(&mut pass, &l.w_o);
                pass.set_pipeline(&rt.p.rms_norm);
                pass.set_bind_group(0, &l.ffn_norm, &[]);
                pass.dispatch_workgroups(1, 1, 1);
                run_mv(&mut pass, &l.w_gate);
                run_mv(&mut pass, &l.w_up);
                pass.set_pipeline(&rt.p.silu_mul);
                pass.set_bind_group(0, &l.silu_mul, &[]);
                pass.dispatch_workgroups(silu_wg, 1, 1);
                run_mv(&mut pass, &l.w_down);
            }
            pass.set_pipeline(&rt.p.rms_norm);
            pass.set_bind_group(0, &self.final_norm_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
            run_mv(&mut pass, &self.lm_head_bgs);

            pass.set_pipeline(&rt.p.argmax_stage1);
            pass.set_bind_group(0, &self.argmax_single_s1_bg, &[]);
            pass.dispatch_workgroups(ARGMAX_BLOCKS, 1, 1);
            pass.set_pipeline(&rt.p.argmax_stage2);
            pass.set_bind_group(0, &self.argmax_s2_bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        let ids = self.submit_and_read_argmax(enc.finish(), 1)?;
        Ok(ids[0])
    }

    /// Single-pass batched speculative verification for `tokens` (`1..=GPU_VERIFY_MAX_BATCH`).
    /// Reads EVERY transformer weight matrix AND `lm_head` ONCE across all `K + 1` positions
    /// and returns flattened `[tokens.len() * vocab_size]` logits (exact target distribution!).
    pub fn forward_tokens_verify_batch(
        &self,
        base_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch == 1 {
            return self.forward_token(base_pos, tokens[0], true);
        }
        let enc = self.encode_verify_batch(base_pos, tokens, false)?;
        self.submit_and_read_verify_logits(enc, batch)
    }

    /// Single-pass batched greedy speculative verification (`1..=GPU_VERIFY_MAX_BATCH` tokens).
    /// Computes argmax for all `batch` positions ON THE GPU and reads back only `4 * batch` bytes!
    pub fn forward_tokens_verify_batch_argmax(
        &self,
        base_pos: usize,
        tokens: &[u32],
    ) -> Result<Vec<u32>> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        if batch == 1 {
            return Ok(vec![self.forward_token_argmax(base_pos, tokens[0])?]);
        }
        let enc = self.encode_verify_batch(base_pos, tokens, true)?;
        self.submit_and_read_argmax(enc, batch)
    }

    fn encode_verify_batch(
        &self,
        base_pos: usize,
        tokens: &[u32],
        with_gpu_argmax: bool,
    ) -> Result<wgpu::CommandBuffer> {
        let batch = tokens.len();
        if batch > GPU_VERIFY_MAX_BATCH {
            bail!("GPU verify batch {batch} exceeds max {GPU_VERIFY_MAX_BATCH}");
        }
        if base_pos + batch > self.model.max_seq_len {
            bail!(
                "Pinot GPU context length exceeded ({} + {} > {})",
                base_pos,
                batch,
                self.model.max_seq_len
            );
        }
        let rt = &self.model.rt;
        let arch = &self.model.arch;
        let b_u32 = batch as u32;

        let mut tok_bytes = Vec::with_capacity(batch * 4);
        for &tok in tokens {
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        rt.queue.write_buffer(&self.batch_tokens, 0, &tok_bytes);

        #[cfg(target_vendor = "apple")]
        if let Some(mm) = &rt.metal_matrix {
            let mode = if with_gpu_argmax { 3 } else { 2 };
            return self.encode_batch_metal_matrix(mm, base_pos, batch, mode);
        }

        let batch_words: [u32; 4] = [base_pos as u32, b_u32, 0, 0];
        let mut batch_bytes = [0u8; 16];
        for (i, &w) in batch_words.iter().enumerate() {
            batch_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        rt.queue.write_buffer(&self.batch_uni, 0, &batch_bytes);

        if with_gpu_argmax {
            let am_words: [u32; 4] = [arch.vocab_size as u32, b_u32, 0, 0];
            let mut am_bytes = [0u8; 16];
            for (i, &w) in am_words.iter().enumerate() {
                am_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
            }
            rt.queue.write_buffer(&self.argmax_uni, 0, &am_bytes);
        }

        let mut enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-verify-batch"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pinot-verify-batch-pass"),
                timestamp_writes: None,
            });
            let run_mm = |pass: &mut wgpu::ComputePass<'_>, items: &[MatDispatch]| {
                for item in items {
                    let (pipe, wg_y) = match item.dtype {
                        GpuMatDtype::Q4_0 => (&rt.p.matmul_q4, b_u32.div_ceil(rt.p.matmul_q4_tile)),
                        GpuMatDtype::Q8_0 => (&rt.p.matmul_q8, b_u32.div_ceil(rt.p.matmul_q8_tile)),
                        GpuMatDtype::F16 => (&rt.p.matmul_f16, b_u32.div_ceil(rt.p.matmul_f16_tile)),
                        GpuMatDtype::F32 => (&rt.p.matmul_f32, b_u32.div_ceil(4)),
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &item.bg, &[]);
                    pass.dispatch_workgroups(item.wg_x, wg_y, 1);
                }
            };
            for emb in &self.emb_batch_bgs {
                let pipe = match emb.dtype {
                    GpuMatDtype::Q4_0 | GpuMatDtype::Q8_0 => &rt.p.embed_batch_q4,
                    GpuMatDtype::F16 => &rt.p.embed_batch_f16,
                    GpuMatDtype::F32 => &rt.p.embed_batch_f32,
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &emb.bg, &[]);
                pass.dispatch_workgroups(emb.wg_x, b_u32, 1);
            }
            let rope_wg = ((arch.n_heads.max(arch.n_kv_heads) * (arch.head_dim() / 2)) as u32)
                .div_ceil(64);
            let bias_q_wg = (arch.q_dim() as u32).div_ceil(64);
            let bias_kv_wg = (arch.kv_dim() as u32).div_ceil(64);
            let silu_wg = (b_u32 * (arch.hidden_dim as u32)).div_ceil(256);

            for l in &self.layer_batch_bgs {
                pass.set_pipeline(&rt.p.rms_norm_batch);
                pass.set_bind_group(0, &l.attn_norm, &[]);
                pass.dispatch_workgroups(1, b_u32, 1);
                run_mm(&mut pass, &l.w_q);
                if let Some(bg) = &l.b_q {
                    pass.set_pipeline(&rt.p.add_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_q_wg, b_u32, 1);
                }
                run_mm(&mut pass, &l.w_k);
                if let Some(bg) = &l.b_k {
                    pass.set_pipeline(&rt.p.add_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, b_u32, 1);
                }
                run_mm(&mut pass, &l.w_v);
                if let Some(bg) = &l.b_v {
                    pass.set_pipeline(&rt.p.add_bias_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, b_u32, 1);
                }
                if let Some(bg) = &l.q_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_heads as u32, b_u32, 1);
                }
                if let Some(bg) = &l.k_norm {
                    pass.set_pipeline(&rt.p.head_rms_norm_batch);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(arch.n_kv_heads as u32, b_u32, 1);
                }
                pass.set_pipeline(&rt.p.rope_kv_batch);
                pass.set_bind_group(0, &l.rope_kv, &[]);
                pass.dispatch_workgroups(rope_wg, b_u32, 1);
                pass.set_pipeline(&rt.p.gqa_attn_batch);
                pass.set_bind_group(0, &l.attn, &[]);
                pass.dispatch_workgroups(arch.n_heads as u32, b_u32, 1);
                run_mm(&mut pass, &l.w_o);
                pass.set_pipeline(&rt.p.rms_norm_batch);
                pass.set_bind_group(0, &l.ffn_norm, &[]);
                pass.dispatch_workgroups(1, b_u32, 1);
                run_mm(&mut pass, &l.w_gate);
                run_mm(&mut pass, &l.w_up);
                pass.set_pipeline(&rt.p.silu_mul_batch);
                pass.set_bind_group(0, &l.silu_mul, &[]);
                pass.dispatch_workgroups(silu_wg, 1, 1);
                run_mm(&mut pass, &l.w_down);
            }

            // Normalize ALL batch positions and project all batch logits in ONE LM-head pass!
            pass.set_pipeline(&rt.p.rms_norm_batch);
            pass.set_bind_group(0, &self.final_norm_all_batch_bg, &[]);
            pass.dispatch_workgroups(1, b_u32, 1);
            run_mm(&mut pass, &self.lm_head_batch_bgs);

            if with_gpu_argmax {
                pass.set_pipeline(&rt.p.argmax_stage1);
                pass.set_bind_group(0, &self.argmax_verify_s1_bg, &[]);
                pass.dispatch_workgroups(ARGMAX_BLOCKS, b_u32, 1);
                pass.set_pipeline(&rt.p.argmax_stage2);
                pass.set_bind_group(0, &self.argmax_s2_bg, &[]);
                pass.dispatch_workgroups(1, b_u32, 1);
            }
        }
        Ok(enc.finish())
    }

    fn submit_and_read_verify_logits(
        &self,
        cmd: wgpu::CommandBuffer,
        batch: usize,
    ) -> Result<Vec<f32>> {
        let rt = &self.model.rt;
        let total = batch * self.model.arch.vocab_size;
        let byte_len = (total * 4) as u64;
        let mut copy_enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-verify-copy"),
            });
        copy_enc.copy_buffer_to_buffer(&self.verify_logits, 0, &self.verify_readback, 0, byte_len);
        rt.queue.submit([cmd, copy_enc.finish()]);

        let slice = self.verify_readback.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| anyhow!("GPU verify logits readback channel error: {e}"))?
            .map_err(|e| anyhow!("GPU verify logits map error: {e:?}"))?;

        let view = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("GPU verify logits mapped range error: {e:?}"))?;
        let mut out = Vec::with_capacity(total);
        for chunk in view.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        drop(view);
        self.verify_readback.unmap();
        Ok(out)
    }

    fn submit_and_read_argmax(
        &self,
        cmd: wgpu::CommandBuffer,
        batch: usize,
    ) -> Result<Vec<u32>> {
        let rt = &self.model.rt;
        let byte_len = (batch * 4) as u64;
        let mut copy_enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-argmax-copy"),
            });
        copy_enc.copy_buffer_to_buffer(&self.argmax_out, 0, &self.argmax_readback, 0, byte_len);
        rt.queue.submit([cmd, copy_enc.finish()]);

        let slice = self.argmax_readback.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| anyhow!("GPU argmax readback channel error: {e}"))?
            .map_err(|e| anyhow!("GPU argmax map error: {e:?}"))?;

        let view = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("GPU argmax mapped range error: {e:?}"))?;
        let mut out = Vec::with_capacity(batch);
        for chunk in view.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        drop(view);
        self.argmax_readback.unmap();
        Ok(out)
    }

    fn submit_and_read_logits(&self, cmd: wgpu::CommandBuffer) -> Result<Vec<f32>> {
        let rt = &self.model.rt;
        let vs = self.model.arch.vocab_size;
        let byte_len = (vs * 4) as u64;
        let mut copy_enc = rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pinot-logits-copy"),
            });
        copy_enc.copy_buffer_to_buffer(&self.logits, 0, &self.readback, 0, byte_len);
        rt.queue.submit([cmd, copy_enc.finish()]);

        let slice = self.readback.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| anyhow!("GPU logits readback channel error: {e}"))?
            .map_err(|e| anyhow!("GPU logits map error: {e:?}"))?;

        let view = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("GPU logits mapped range error: {e:?}"))?;
        let mut out = Vec::with_capacity(vs);
        for chunk in view.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        drop(view);
        self.readback.unmap();
        Ok(out)
    }
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::*;

    #[test]
    fn metal_matrix_batch_matches_single_token_decode() {
        let home = std::env::var("HOME").unwrap();
        let path = std::path::PathBuf::from(home).join(".solid/cellar/merlot__2026-q4.pinot");
        if !path.exists() {
            return;
        }
        let bytes = std::fs::read(&path).unwrap();
        let view = PinotBottleView::from_bytes(&bytes).unwrap();
        let gpu_model = Arc::new(
            PinotGpuModel::try_from_view(&view)
                .unwrap()
                .expect("Metal GPU available"),
        );
        let toks = [151644u32, 8948, 198, 2610, 525, 1207];

        // Reference: single-token forward (WGSL matvec)
        let s_ref = PinotGpuSession::new(gpu_model.clone());
        let mut ref_logits_all = Vec::new();
        for (pos, &tok) in toks.iter().enumerate() {
            let lg = s_ref.forward_token(pos, tok, true).unwrap();
            ref_logits_all.push(lg);
        }

        // Batch verify (MetalMatrix sgmm8)
        let s_mm = PinotGpuSession::new(gpu_model.clone());
        let mm_flat = s_mm.forward_tokens_verify_batch(0, &toks).unwrap();
        let vs = gpu_model.arch.vocab_size;

        // Also test prefill batch mode=1 and verify batch argmax mode=3
        let s_pf = PinotGpuSession::new(gpu_model.clone());
        let pf_last = s_pf.forward_tokens_prefill_batch(0, &toks, true).unwrap();
        let s_am = PinotGpuSession::new(gpu_model.clone());
        let am_ids = s_am.forward_tokens_verify_batch_argmax(0, &toks).unwrap();

        let mut pf_top = (0usize, f32::NEG_INFINITY);
        for (i, &v) in pf_last.iter().enumerate() {
            if v > pf_top.1 {
                pf_top = (i, v);
            }
        }
        println!("prefill last top: {pf_top:?} pf_last[0..4]={:?}", &pf_last[..4]);
        println!("verify argmax ids: {am_ids:?}");

        for (t, ref_lg) in ref_logits_all.iter().enumerate() {
            let mm_lg = &mm_flat[t * vs..(t + 1) * vs];
            let mut max_err = 0.0f32;
            let mut ref_top = (0usize, f32::NEG_INFINITY);
            let mut mm_top = (0usize, f32::NEG_INFINITY);
            for i in 0..vs {
                let e = (ref_lg[i] - mm_lg[i]).abs();
                if e > max_err {
                    max_err = e;
                }
                if ref_lg[i] > ref_top.1 {
                    ref_top = (i, ref_lg[i]);
                }
                if mm_lg[i] > mm_top.1 {
                    mm_top = (i, mm_lg[i]);
                }
            }
            println!(
                "tok[{t}]: max_err={max_err:.5} ref_top={ref_top:?} mm_top={mm_top:?} ref[0..4]={:?} mm[0..4]={:?}",
                &ref_lg[..4],
                &mm_lg[..4]
            );
        }
        for (t, ref_lg) in ref_logits_all.iter().enumerate() {
            let ref_best = ref_lg
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(ref_best as u32, am_ids[t], "argmax mismatch at pos {t}");
        }
    }
}
