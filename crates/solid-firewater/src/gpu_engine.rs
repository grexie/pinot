//! Native Hardware GPU Inference Engine (`wgpu`: Metal / Vulkan / DX12) for **Pinot Firewater**
//! (`shared_kv_prefix = true` bottles).
//!
//! Runs Stage 1 (shared JSON state KV prefix encoding) + Stage 2 (batched proposition forward
//! passes attending into `0..s_len` + local causal tokens) + final `score_norm` completely on GPU,
//! transferring ONLY `dim * 4` bytes (~3.5 KB per proposition) back to CPU for the F32 scalar
//! dot product + Platt calibration — achieving ~10–30x speedup over CPU on Apple M-series Metal!

use crate::bottle::{FirewaterArchConfig, FirewaterBottle};
use anyhow::{anyhow, bail, Result};
use solid_pinot_core::TensorStorageDtype;
use std::sync::{Arc, Mutex, OnceLock};

pub const FW_GPU_MAX_BATCH: usize = 128;
const FW_MAX_BATCH_READBACK: usize = 64;

// ---------------------------------------------------------------------------
// WGSL Compute Shaders (SoA Q4_0 + F16 + F32, Metal SIMDgroup + Portable Fallback)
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

const WGSL_MATMUL_Q4_0_SUBGROUP: &str = r#"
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

  let r0 = reduce16(acc0);
  let r1 = reduce16(acc1);
  let r2 = reduce16(acc2);
  let r3 = reduce16(acc3);
  let r4 = reduce16(acc4);
  let r5 = reduce16(acc5);
  let r6 = reduce16(acc6);
  let r7 = reduce16(acc7);

  if (lane == 0u && row < cfg.rows) {
    let base_y = t0 * cfg.total_rows + cfg.out_offset + row;
    let tr = cfg.total_rows;
    if (cfg.add_residual != 0u) {
      out_y[base_y] = out_y[base_y] + r0;
      if (tc > 1u) { out_y[base_y + tr]      = out_y[base_y + tr]      + r1; }
      if (tc > 2u) { out_y[base_y + tr * 2u] = out_y[base_y + tr * 2u] + r2; }
      if (tc > 3u) { out_y[base_y + tr * 3u] = out_y[base_y + tr * 3u] + r3; }
      if (tc > 4u) { out_y[base_y + tr * 4u] = out_y[base_y + tr * 4u] + r4; }
      if (tc > 5u) { out_y[base_y + tr * 5u] = out_y[base_y + tr * 5u] + r5; }
      if (tc > 6u) { out_y[base_y + tr * 6u] = out_y[base_y + tr * 6u] + r6; }
      if (tc > 7u) { out_y[base_y + tr * 7u] = out_y[base_y + tr * 7u] + r7; }
    } else {
      out_y[base_y] = r0;
      if (tc > 1u) { out_y[base_y + tr]      = r1; }
      if (tc > 2u) { out_y[base_y + tr * 2u] = r2; }
      if (tc > 3u) { out_y[base_y + tr * 3u] = r3; }
      if (tc > 4u) { out_y[base_y + tr * 4u] = r4; }
      if (tc > 5u) { out_y[base_y + tr * 5u] = r5; }
      if (tc > 6u) { out_y[base_y + tr * 6u] = r6; }
      if (tc > 7u) { out_y[base_y + tr * 7u] = r7; }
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

// ---------------------------------------------------------------------------
// Global Firewater GPU Runtime
// ---------------------------------------------------------------------------

struct FwPipelines {
    embed_q4: wgpu::ComputePipeline,
    embed_f16: wgpu::ComputePipeline,
    embed_f32: wgpu::ComputePipeline,
    rms_norm: wgpu::ComputePipeline,
    matmul_q4: wgpu::ComputePipeline,
    matmul_f16: wgpu::ComputePipeline,
    matmul_f32: wgpu::ComputePipeline,
    add_bias: wgpu::ComputePipeline,
    rope_kv: wgpu::ComputePipeline,
    gqa_attn: wgpu::ComputePipeline,
    silu_mul: wgpu::ComputePipeline,
}

pub struct FirewaterGpuRuntime {
    device: wgpu::Device,
    queue: wgpu::Queue,
    max_storage_binding: u64,
    adapter_label: String,
    backend_short: String,
    p: FwPipelines,
    #[cfg(target_vendor = "apple")]
    metal_matrix: Option<Arc<solid_gpu::metal_matrix::MetalMatrixEngine>>,
}

static FW_GLOBAL_GPU: OnceLock<Option<Arc<FirewaterGpuRuntime>>> = OnceLock::new();

impl FirewaterGpuRuntime {
    pub fn try_global() -> Option<Arc<Self>> {
        if let Ok(v) = std::env::var("PINOT_CPU") {
            let low = v.trim().to_ascii_lowercase();
            if low == "1" || low == "true" || low == "yes" {
                return None;
            }
        }
        FW_GLOBAL_GPU
            .get_or_init(|| match Self::init_new() {
                Ok(rt) => Some(Arc::new(rt)),
                Err(e) => {
                    eprintln!("[firewater-gpu] hardware GPU init failed (falling back to CPU): {e}");
                    None
                }
            })
            .clone()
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
            bail!("ignoring software wgpu adapter '{}'", info.name);
        }

        let adapter_limits = adapter.limits();
        let adapter_features = adapter.features();
        let use_subgroups = adapter_features.contains(wgpu::Features::SUBGROUP)
            && info.backend == wgpu::Backend::Metal;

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
                label: Some("solid-firewater-gpu"),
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
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
            if let Some(err) = futures::executor::block_on(scope.pop()) {
                bail!("WGSL pipeline '{label}' validation error: {err}");
            }
            Ok(pipe)
        };

        let matmul_q4 = if use_subgroups {
            mk("fw_matmul_q4_sg", WGSL_MATMUL_Q4_0_SUBGROUP)
                .or_else(|_| mk("fw_matmul_q4", WGSL_MATMUL_Q4_0_FALLBACK))?
        } else {
            mk("fw_matmul_q4", WGSL_MATMUL_Q4_0_FALLBACK)?
        };

        let p = FwPipelines {
            embed_q4: mk("fw_embed_q4", WGSL_EMBED_BATCH_Q4_0)?,
            embed_f16: mk("fw_embed_f16", WGSL_EMBED_BATCH_F16)?,
            embed_f32: mk("fw_embed_f32", WGSL_EMBED_BATCH_F32)?,
            rms_norm: mk("fw_rms_norm", WGSL_RMS_NORM_BATCH)?,
            matmul_q4,
            matmul_f16: mk("fw_matmul_f16", WGSL_MATMUL_F16)?,
            matmul_f32: mk("fw_matmul_f32", WGSL_MATMUL_F32)?,
            add_bias: mk("fw_add_bias", WGSL_ADD_BIAS_BATCH)?,
            rope_kv: mk("fw_rope_kv", WGSL_ROPE_AND_KV_BATCH)?,
            gqa_attn: mk("fw_gqa_attn", WGSL_GQA_ATTENTION_BATCH)?,
            silu_mul: mk("fw_silu_mul", WGSL_SILU_MUL_BATCH)?,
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
                        eprintln!("[firewater-gpu] Metal simdgroup_matrix init warning: {e}");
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
            label: Some("fw-uni"),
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
            label: Some("fw-weight"),
            size: aligned as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        const CHUNK: usize = 64 * 1024 * 1024;
        let full_aligned = data.len() - (data.len() % 4);
        let mut off = 0usize;
        while off < full_aligned {
            let end = (off + CHUNK).min(full_aligned);
            self.queue.write_buffer(&buf, off as u64, &data[off..end]);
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
// GPU-Resident Firewater Model + Reusable Pre-Built Workspace
// ---------------------------------------------------------------------------

struct MatDispatch {
    dtype: TensorStorageDtype,
    wg_x: u32,
    bg: wgpu::BindGroup,
    rows: u32,
    cols: u32,
    row_start: u32,
    total_rows: u32,
    add_residual: u32,
    buf: wgpu::Buffer,
    scales_buf: Option<wgpu::Buffer>,
}

struct EmbDispatch {
    dtype: TensorStorageDtype,
    wg_x: u32,
    bg: wgpu::BindGroup,
    dim: u32,
    stride_per_row: u32,
    row_start: u32,
    rows: u32,
    buf: wgpu::Buffer,
    scales_buf: Option<wgpu::Buffer>,
}

struct FwLayerBGs {
    attn_norm: wgpu::BindGroup,
    attn_norm_w: wgpu::Buffer,
    w_q: Vec<MatDispatch>,
    b_q: Option<wgpu::BindGroup>,
    b_q_w: Option<wgpu::Buffer>,
    w_k: Vec<MatDispatch>,
    b_k: Option<wgpu::BindGroup>,
    b_k_w: Option<wgpu::Buffer>,
    w_v: Vec<MatDispatch>,
    b_v: Option<wgpu::BindGroup>,
    b_v_w: Option<wgpu::Buffer>,
    rope_kv: wgpu::BindGroup,
    attn: wgpu::BindGroup,
    w_o: Vec<MatDispatch>,
    ffn_norm: wgpu::BindGroup,
    ffn_norm_w: wgpu::Buffer,
    w_gate: Vec<MatDispatch>,
    w_up: Vec<MatDispatch>,
    silu_mul: wgpu::BindGroup,
    w_down: Vec<MatDispatch>,
}

struct FwWorkspace {
    batch_uni: wgpu::Buffer,
    batch_tokens: wgpu::Buffer,
    x: wgpu::Buffer,
    xn: wgpu::Buffer,
    q: wgpu::Buffer,
    k: wgpu::Buffer,
    v: wgpu::Buffer,
    attn_out: wgpu::Buffer,
    gate: wgpu::Buffer,
    up: wgpu::Buffer,
    scores: wgpu::Buffer,
    score_norm_w: wgpu::Buffer,
    readback: wgpu::Buffer,
    batch_readback: wgpu::Buffer,
    kv_cache: Vec<wgpu::Buffer>,
    /// Tokens currently materialized inside `kv_cache[0..cached_kv_tokens.len()]` for exact causal prefix reuse.
    cached_kv_tokens: Vec<u32>,
    emb_bgs: Vec<EmbDispatch>,
    layer_bgs: Vec<FwLayerBGs>,
    score_norm_bg: wgpu::BindGroup,
    max_seq_len: usize,
}

pub struct FirewaterGpuEncodedState {
    pub seq_len: usize,
    kv_cache: Vec<wgpu::Buffer>,
}

pub struct FirewaterGpuModel {
    rt: Arc<FirewaterGpuRuntime>,
    arch: FirewaterArchConfig,
    score_weight: Vec<f32>,
    score_bias: f32,
    ws: Mutex<FwWorkspace>,
}

pub fn is_fw_arch_gpu_compatible(arch: &FirewaterArchConfig) -> bool {
    if !arch.shared_kv_prefix {
        return false;
    }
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

impl FirewaterGpuModel {
    pub fn try_from_bottle(bottle: &FirewaterBottle) -> Result<Option<Self>> {
        let arch = &bottle.header.arch;
        if !is_fw_arch_gpu_compatible(arch) {
            return Ok(None);
        }
        let Some(rt) = FirewaterGpuRuntime::try_global() else {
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
        let n_layers = arch.n_enc_layers;
        let n_heads = arch.n_heads;
        let max_seq_len = (arch.max_context_tokens + arch.max_question_tokens).min(2048);

        let score_weight = bottle.tensor_f32("score_weight")?;
        let score_bias = bottle
            .tensor_f32("score_bias")?
            .first()
            .copied()
            .unwrap_or(0.0);

        let mk_rw = |floats: usize, extra: wgpu::BufferUsages| -> wgpu::Buffer {
            rt.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fw-scratch"),
                size: ((floats * 4).max(16)) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };

        let batch_uni = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fw-batch-uni"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batch_tokens = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fw-batch-tokens"),
            size: (FW_GPU_MAX_BATCH * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mb = FW_GPU_MAX_BATCH;
        let x = mk_rw(mb * d, wgpu::BufferUsages::empty());
        let xn = mk_rw(mb * d, wgpu::BufferUsages::COPY_SRC);
        let q = mk_rw(mb * qd, wgpu::BufferUsages::empty());
        let k = mk_rw(mb * kvd, wgpu::BufferUsages::empty());
        let v = mk_rw(mb * kvd, wgpu::BufferUsages::empty());
        let attn_out = mk_rw(mb * qd, wgpu::BufferUsages::empty());
        let gate = mk_rw(mb * hd, wgpu::BufferUsages::empty());
        let up = mk_rw(mb * hd, wgpu::BufferUsages::empty());
        let scores = mk_rw(mb * n_heads * max_seq_len, wgpu::BufferUsages::empty());
        let readback = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fw-hlast-readback"),
            size: (d * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let batch_readback = rt.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fw-batch-readback"),
            size: (FW_MAX_BATCH_READBACK * d * 4) as u64,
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
                label: Some("fw-bg"),
                layout: &layout,
                entries: &entries,
            })
        };

        let upload_mm_bgs = |name: &str,
                             rows: usize,
                             cols: usize,
                             add_res: u32,
                             x_buf: &wgpu::Buffer,
                             y_buf: &wgpu::Buffer|
         -> Result<Vec<MatDispatch>> {
            let (entry, raw) = bottle.tensor(name)?;
            let dtype = entry.dtype;
            let bytes_per_row = match dtype {
                TensorStorageDtype::Q4_0 => (cols / 32) * 20,
                TensorStorageDtype::F16 => cols * 2,
                TensorStorageDtype::F32 => cols * 4,
            };
            if raw.len() != rows * bytes_per_row {
                bail!("Firewater GPU tensor '{name}' len {} != {}", raw.len(), rows * bytes_per_row);
            }
            let max_bind = rt.max_storage_binding as usize;
            let max_rows_per_chunk = ((max_bind / bytes_per_row) / 64 * 64).max(64);
            let pipe = match dtype {
                TensorStorageDtype::Q4_0 => &rt.p.matmul_q4,
                TensorStorageDtype::F16 => &rt.p.matmul_f16,
                TensorStorageDtype::F32 => &rt.p.matmul_f32,
            };
            let rows_per_wg = if dtype == TensorStorageDtype::Q4_0 { 8 } else { 4 };

            let mut dispatches = Vec::new();
            let mut r0 = 0usize;
            while r0 < rows {
                let r_count = max_rows_per_chunk.min(rows - r0);
                let slice = &raw[r0 * bytes_per_row..(r0 + r_count) * bytes_per_row];
                let mm_uni = rt.upload_uniform_u32(&[
                    r_count as u32,
                    cols as u32,
                    r0 as u32,
                    rows as u32,
                    add_res,
                    0,
                    0,
                    0,
                ]);
                let (bg, buf, scales_buf) = if dtype == TensorStorageDtype::Q4_0 {
                    let n_blocks = r_count * (cols / 32);
                    let mut qs_bytes = Vec::with_capacity(n_blocks * 16);
                    let mut sc_bytes = Vec::with_capacity(n_blocks * 4);
                    for blk in slice.chunks_exact(20) {
                        sc_bytes.extend_from_slice(&blk[0..4]);
                        qs_bytes.extend_from_slice(&blk[4..20]);
                    }
                    let qbuf = rt.upload_storage_bytes(&qs_bytes);
                    let sbuf = rt.upload_storage_bytes(&sc_bytes);
                    let bg = mk_bg(pipe, &[&batch_uni, &mm_uni, &qbuf, &sbuf, x_buf, y_buf]);
                    (bg, qbuf, Some(sbuf))
                } else {
                    let wbuf = rt.upload_storage_bytes(slice);
                    let bg = mk_bg(pipe, &[&batch_uni, &mm_uni, &wbuf, x_buf, y_buf]);
                    (bg, wbuf, None)
                };
                dispatches.push(MatDispatch {
                    dtype,
                    wg_x: (r_count as u32).div_ceil(rows_per_wg),
                    bg,
                    rows: r_count as u32,
                    cols: cols as u32,
                    row_start: r0 as u32,
                    total_rows: rows as u32,
                    add_residual: add_res,
                    buf,
                    scales_buf,
                });
                r0 += r_count;
            }
            Ok(dispatches)
        };

        // Upload token_emb
        let emb_bgs = {
            let (entry, raw) = bottle.tensor("token_emb")?;
            let dtype = entry.dtype;
            let bytes_per_row = match dtype {
                TensorStorageDtype::Q4_0 => (d / 32) * 20,
                TensorStorageDtype::F16 => d * 2,
                TensorStorageDtype::F32 => d * 4,
            };
            let max_bind = rt.max_storage_binding as usize;
            let max_rows_per_chunk = ((max_bind / bytes_per_row) / 64 * 64).max(64);
            let pipe = match dtype {
                TensorStorageDtype::Q4_0 => &rt.p.embed_q4,
                TensorStorageDtype::F16 => &rt.p.embed_f16,
                TensorStorageDtype::F32 => &rt.p.embed_f32,
            };
            let emb_units = match dtype {
                TensorStorageDtype::Q4_0 => (d / 32) as u32,
                TensorStorageDtype::F16 => (d / 2) as u32,
                TensorStorageDtype::F32 => d as u32,
            };
            let wg_x = emb_units.div_ceil(64);
            let mut out = Vec::new();
            let mut r0 = 0usize;
            while r0 < vs {
                let r_count = max_rows_per_chunk.min(vs - r0);
                let slice = &raw[r0 * bytes_per_row..(r0 + r_count) * bytes_per_row];
                let emb_uni =
                    rt.upload_uniform_u32(&[d as u32, emb_units, r0 as u32, r_count as u32]);
                let (bg, buf, scales_buf) = if dtype == TensorStorageDtype::Q4_0 {
                    let n_blocks = r_count * (d / 32);
                    let mut qs_bytes = Vec::with_capacity(n_blocks * 16);
                    let mut sc_bytes = Vec::with_capacity(n_blocks * 4);
                    for blk in slice.chunks_exact(20) {
                        sc_bytes.extend_from_slice(&blk[0..4]);
                        qs_bytes.extend_from_slice(&blk[4..20]);
                    }
                    let qbuf = rt.upload_storage_bytes(&qs_bytes);
                    let sbuf = rt.upload_storage_bytes(&sc_bytes);
                    let bg = mk_bg(pipe, &[&batch_uni, &emb_uni, &batch_tokens, &qbuf, &sbuf, &x]);
                    (bg, qbuf, Some(sbuf))
                } else {
                    let wbuf = rt.upload_storage_bytes(slice);
                    let bg = mk_bg(pipe, &[&batch_uni, &emb_uni, &batch_tokens, &wbuf, &x]);
                    (bg, wbuf, None)
                };
                out.push(EmbDispatch {
                    dtype,
                    wg_x,
                    bg,
                    dim: d as u32,
                    stride_per_row: emb_units,
                    row_start: r0 as u32,
                    rows: r_count as u32,
                    buf,
                    scales_buf,
                });
                r0 += r_count;
            }
            out
        };

        let norm_dim = rt.upload_uniform_u32(&[d as u32, arch.rms_norm_eps.to_bits(), 0, 0]);
        let norm_dim_last = rt.upload_uniform_u32(&[d as u32, arch.rms_norm_eps.to_bits(), 1, 0]);
        let bias_q_uni = rt.upload_uniform_u32(&[qd as u32, 0, 0, 0]);
        let bias_kv_uni = rt.upload_uniform_u32(&[kvd as u32, 0, 0, 0]);
        let rope_uni = rt.upload_uniform_u32(&[
            n_heads as u32,
            arch.n_kv_heads as u32,
            head_dim as u32,
            arch.rope_theta.to_bits(),
            u32::from(arch.rope_half_split),
            0,
            0,
            0,
        ]);
        let attn_uni = rt.upload_uniform_u32(&[
            n_heads as u32,
            arch.n_kv_heads as u32,
            head_dim as u32,
            max_seq_len as u32,
        ]);
        let silu_uni = rt.upload_uniform_u32(&[hd as u32, 0, 0, 0]);

        let upload_f32_req = |name: &str| -> Result<wgpu::Buffer> {
            let (entry, raw) = bottle.tensor(name)?;
            if entry.dtype != TensorStorageDtype::F32 {
                bail!("expected F32 tensor '{name}'");
            }
            Ok(rt.upload_storage_bytes(raw))
        };
        let upload_f32_opt = |name: &str| -> Option<wgpu::Buffer> {
            let (entry, raw) = bottle.tensor(name).ok()?;
            if entry.dtype != TensorStorageDtype::F32 {
                return None;
            }
            Some(rt.upload_storage_bytes(raw))
        };

        let mut layer_bgs = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let attn_norm_w = upload_f32_req(&format!("enc.{l}.attn_norm"))?;
            let ffn_norm_w = upload_f32_req(&format!("enc.{l}.ffn_norm"))?;
            let b_q_w = upload_f32_opt(&format!("enc.{l}.b_q"));
            let b_q = b_q_w
                .as_ref()
                .map(|b| mk_bg(&rt.p.add_bias, &[&batch_uni, &bias_q_uni, b, &q]));
            let b_k_w = upload_f32_opt(&format!("enc.{l}.b_k"));
            let b_k = b_k_w
                .as_ref()
                .map(|b| mk_bg(&rt.p.add_bias, &[&batch_uni, &bias_kv_uni, b, &k]));
            let b_v_w = upload_f32_opt(&format!("enc.{l}.b_v"));
            let b_v = b_v_w
                .as_ref()
                .map(|b| mk_bg(&rt.p.add_bias, &[&batch_uni, &bias_kv_uni, b, &v]));

            let attn_norm_bg = mk_bg(&rt.p.rms_norm, &[&batch_uni, &norm_dim, &x, &attn_norm_w, &xn]);
            let ffn_norm_bg = mk_bg(&rt.p.rms_norm, &[&batch_uni, &norm_dim, &x, &ffn_norm_w, &xn]);
            layer_bgs.push(FwLayerBGs {
                attn_norm: attn_norm_bg,
                attn_norm_w,
                w_q: upload_mm_bgs(&format!("enc.{l}.w_q"), qd, d, 0, &xn, &q)?,
                b_q,
                b_q_w,
                w_k: upload_mm_bgs(&format!("enc.{l}.w_k"), kvd, d, 0, &xn, &k)?,
                b_k,
                b_k_w,
                w_v: upload_mm_bgs(&format!("enc.{l}.w_v"), kvd, d, 0, &xn, &v)?,
                b_v,
                b_v_w,
                rope_kv: mk_bg(&rt.p.rope_kv, &[&batch_uni, &rope_uni, &q, &k, &v, &kv_cache[l]]),
                attn: mk_bg(
                    &rt.p.gqa_attn,
                    &[&batch_uni, &attn_uni, &q, &kv_cache[l], &scores, &attn_out],
                ),
                w_o: upload_mm_bgs(&format!("enc.{l}.w_o"), d, qd, 1, &attn_out, &x)?,
                ffn_norm: ffn_norm_bg,
                ffn_norm_w,
                w_gate: upload_mm_bgs(&format!("enc.{l}.w_gate"), hd, d, 0, &xn, &gate)?,
                w_up: upload_mm_bgs(&format!("enc.{l}.w_up"), hd, d, 0, &xn, &up)?,
                silu_mul: mk_bg(&rt.p.silu_mul, &[&batch_uni, &silu_uni, &gate, &up]),
                w_down: upload_mm_bgs(&format!("enc.{l}.w_down"), d, hd, 1, &gate, &x)?,
            });
        }

        let score_norm_w = upload_f32_req("score_norm")?;
        let score_norm_bg = mk_bg(
            &rt.p.rms_norm,
            &[&batch_uni, &norm_dim_last, &x, &score_norm_w, &xn],
        );

        // Eagerly zero-init workspace & KV buffers once so wgpu-core tracks them `Initialized`
        // for zero-copy raw Apple Metal (`as_hal_mut`) interoperability.
        {
            let mut init_enc = rt
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("fw-init-clear"),
                });
            init_enc.clear_buffer(&batch_uni, 0, None);
            init_enc.clear_buffer(&batch_tokens, 0, None);
            init_enc.clear_buffer(&x, 0, None);
            init_enc.clear_buffer(&xn, 0, None);
            init_enc.clear_buffer(&q, 0, None);
            init_enc.clear_buffer(&k, 0, None);
            init_enc.clear_buffer(&v, 0, None);
            init_enc.clear_buffer(&attn_out, 0, None);
            init_enc.clear_buffer(&gate, 0, None);
            init_enc.clear_buffer(&up, 0, None);
            init_enc.clear_buffer(&scores, 0, None);
            for kv in &kv_cache {
                init_enc.clear_buffer(kv, 0, None);
            }
            rt.queue.submit(Some(init_enc.finish()));
        }
        let _ = rt.device.poll(wgpu::PollType::wait_indefinitely());
        let oom_err = futures::executor::block_on(oom_scope.pop());
        let val_err = futures::executor::block_on(val_scope.pop());
        if let Some(err) = oom_err.or(val_err) {
            eprintln!("[firewater-gpu] GPU load failed ({err}); falling back to CPU");
            return Ok(None);
        }

        Ok(Some(Self {
            rt,
            arch: arch.clone(),
            score_weight,
            score_bias,
            ws: Mutex::new(FwWorkspace {
                batch_uni,
                batch_tokens,
                x,
                xn,
                q,
                k,
                v,
                attn_out,
                gate,
                up,
                scores,
                score_norm_w,
                readback,
                batch_readback,
                kv_cache,
                cached_kv_tokens: Vec::new(),
                emb_bgs,
                layer_bgs,
                score_norm_bg,
                max_seq_len,
            }),
        }))
    }

    pub fn backend_label(&self) -> &str {
        &self.rt.adapter_label
    }

    pub fn backend_short(&self) -> &str {
        &self.rt.backend_short
    }

    /// Encodes and submits one chunk of `<= FW_GPU_MAX_BATCH` tokens through all causal layers at `base_pos`.
    /// When `copy_to_batch_slot` is `Some((dst, slot_idx))`, appends a `score_norm` + GPU-to-GPU copy into
    /// `dst` at `slot_idx * dim * 4` WITHOUT blocking CPU on `wait_indefinitely()` (zero pipeline stalls!).
    fn submit_chunk(
        &self,
        ws: &FwWorkspace,
        base_pos: usize,
        tokens: &[u32],
        run_final_norm: bool,
        copy_to_slot: Option<(&wgpu::Buffer, usize)>,
    ) -> Result<()> {
        let batch = tokens.len();
        if batch == 0 {
            return Ok(());
        }
        if base_pos + batch > ws.max_seq_len {
            bail!(
                "Firewater GPU sequence length exceeded ({} + {} > {})",
                base_pos,
                batch,
                ws.max_seq_len
            );
        }
        let b_u32 = batch as u32;
        let words: [u32; 4] = [base_pos as u32, b_u32, 0, 0];
        let mut uni_bytes = [0u8; 16];
        for (i, &w) in words.iter().enumerate() {
            uni_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        self.rt.queue.write_buffer(&ws.batch_uni, 0, &uni_bytes);

        let mut tok_bytes = Vec::with_capacity(batch * 4);
        for &tok in tokens {
            tok_bytes.extend_from_slice(&tok.to_le_bytes());
        }
        self.rt.queue.write_buffer(&ws.batch_tokens, 0, &tok_bytes);

        #[cfg(target_vendor = "apple")]
        if batch >= 2 {
            if let Some(mm) = &self.rt.metal_matrix {
                use solid_gpu::metal_matrix::{
                    AttnBatchParams, EmbedBatchParams, MatmulParams, NormBatchParams,
                    RopeBatchParams,
                };
                let d = self.arch.dim as u32;
                let qd = self.arch.q_dim() as u32;
                let kvd = self.arch.kv_dim() as u32;
                let hd = self.arch.hidden_dim as u32;
                let head_dim = self.arch.head_dim() as u32;
                let eps_bits = self.arch.rms_norm_eps.to_bits();

                let mut enc = self
                    .rt
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("fw-metal-sgmm"),
                    });
                mm.encode_on_wgpu_encoder(&mut enc, |pass| {
                    let run_mat = |items: &[MatDispatch], x_in: &wgpu::Buffer, y_out: &wgpu::Buffer| {
                        for item in items {
                            let params = MatmulParams {
                                rows: item.rows,
                                cols: item.cols,
                                batch_size: b_u32,
                                out_offset: item.row_start,
                                total_rows: item.total_rows,
                                add_residual: item.add_residual,
                                block_offset: 0,
                                _pad: 0,
                            };
                            match item.dtype {
                                TensorStorageDtype::Q4_0 => pass.matmul_q4_0(
                                    &item.buf,
                                    item.scales_buf.as_ref().unwrap(),
                                    x_in,
                                    y_out,
                                    params,
                                ),
                                TensorStorageDtype::F16 => {
                                    pass.matmul_f16(&item.buf, x_in, y_out, params)
                                }
                                TensorStorageDtype::F32 => {
                                    pass.matmul_f32(&item.buf, x_in, y_out, params)
                                }
                            }
                        }
                    };

                    for emb in &ws.emb_bgs {
                        let ep = EmbedBatchParams {
                            dim: emb.dim,
                            stride_per_row: emb.stride_per_row,
                            chunk_row_start: emb.row_start,
                            chunk_rows: emb.rows,
                            batch_size: b_u32,
                            _p1: 0,
                            _p2: 0,
                            _p3: 0,
                        };
                        match emb.dtype {
                            TensorStorageDtype::Q4_0 => pass.embed_batch_q4_0(
                                &ws.batch_tokens,
                                &emb.buf,
                                emb.scales_buf.as_ref().unwrap(),
                                &ws.x,
                                ep,
                            ),
                            TensorStorageDtype::F16 => {
                                pass.embed_batch_f16(&ws.batch_tokens, &emb.buf, &ws.x, ep)
                            }
                            TensorStorageDtype::F32 => {
                                pass.embed_batch_f32(&ws.batch_tokens, &emb.buf, &ws.x, ep)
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
                        n_heads: self.arch.n_heads as u32,
                        n_kv_heads: self.arch.n_kv_heads as u32,
                        head_dim,
                        theta_bits: self.arch.rope_theta.to_bits(),
                        half_split: u32::from(self.arch.rope_half_split),
                        _p7: 0,
                    };
                    let attn_p = AttnBatchParams {
                        base_pos: base_pos as u32,
                        batch_size: b_u32,
                        n_heads: self.arch.n_heads as u32,
                        n_kv_heads: self.arch.n_kv_heads as u32,
                        head_dim,
                        max_seq_len: ws.max_seq_len as u32,
                        prefix_len: 0,
                        _p7: 0,
                    };

                    for (li, l) in ws.layer_bgs.iter().enumerate() {
                        pass.rms_norm_batch(&ws.x, &l.attn_norm_w, &ws.xn, norm_all, b_u32);
                        run_mat(&l.w_q, &ws.xn, &ws.q);
                        if let Some(bq) = &l.b_q_w {
                            pass.add_bias_batch(bq, &ws.q, qd, b_u32);
                        }
                        run_mat(&l.w_k, &ws.xn, &ws.k);
                        if let Some(bk) = &l.b_k_w {
                            pass.add_bias_batch(bk, &ws.k, kvd, b_u32);
                        }
                        run_mat(&l.w_v, &ws.xn, &ws.v);
                        if let Some(bv) = &l.b_v_w {
                            pass.add_bias_batch(bv, &ws.v, kvd, b_u32);
                        }
                        pass.rope_kv_batch(&ws.q, &ws.k, &ws.v, &ws.kv_cache[li], rope_p);
                        pass.gqa_attn_batch(
                            &ws.q,
                            &ws.kv_cache[li],
                            &ws.scores,
                            &ws.attn_out,
                            attn_p,
                        );
                        run_mat(&l.w_o, &ws.attn_out, &ws.x);
                        pass.rms_norm_batch(&ws.x, &l.ffn_norm_w, &ws.xn, norm_all, b_u32);
                        run_mat(&l.w_gate, &ws.xn, &ws.gate);
                        run_mat(&l.w_up, &ws.xn, &ws.up);
                        pass.silu_mul_batch(&ws.gate, &ws.up, hd, b_u32);
                        run_mat(&l.w_down, &ws.gate, &ws.x);
                    }

                    if run_final_norm {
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
                        pass.rms_norm_batch(&ws.x, &ws.score_norm_w, &ws.xn, norm_last, 1);
                    }
                })
                .map_err(|e| anyhow!("{e}"))?;

                let cmd = enc.finish();
                if let Some((dst_buf, slot_idx)) = copy_to_slot {
                    let byte_len = (self.arch.dim * 4) as u64;
                    let mut copy_enc = self
                        .rt
                        .device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("fw-metal-copy"),
                        });
                    copy_enc.copy_buffer_to_buffer(
                        &ws.xn,
                        0,
                        dst_buf,
                        (slot_idx as u64) * byte_len,
                        byte_len,
                    );
                    self.rt.queue.submit([cmd, copy_enc.finish()]);
                } else {
                    self.rt.queue.submit(Some(cmd));
                }
                return Ok(());
            }
        }

        let mut enc = self
            .rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fw-forward"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fw-pass"),
                timestamp_writes: None,
            });

            let run_mm = |pass: &mut wgpu::ComputePass<'_>, items: &[MatDispatch]| {
                for item in items {
                    let (pipe, wg_y) = match item.dtype {
                        TensorStorageDtype::Q4_0 => (&self.rt.p.matmul_q4, b_u32.div_ceil(8)),
                        TensorStorageDtype::F16 => (&self.rt.p.matmul_f16, b_u32.div_ceil(4)),
                        TensorStorageDtype::F32 => (&self.rt.p.matmul_f32, b_u32.div_ceil(4)),
                    };
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, &item.bg, &[]);
                    pass.dispatch_workgroups(item.wg_x, wg_y, 1);
                }
            };

            for emb in &ws.emb_bgs {
                let pipe = match emb.dtype {
                    TensorStorageDtype::Q4_0 => &self.rt.p.embed_q4,
                    TensorStorageDtype::F16 => &self.rt.p.embed_f16,
                    TensorStorageDtype::F32 => &self.rt.p.embed_f32,
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &emb.bg, &[]);
                pass.dispatch_workgroups(emb.wg_x, b_u32, 1);
            }

            let rope_wg = ((self.arch.n_heads.max(self.arch.n_kv_heads)
                * (self.arch.head_dim() / 2)) as u32)
                .div_ceil(64);
            let bias_q_wg = (self.arch.q_dim() as u32).div_ceil(64);
            let bias_kv_wg = (self.arch.kv_dim() as u32).div_ceil(64);
            let silu_wg = (b_u32 * (self.arch.hidden_dim as u32)).div_ceil(256);

            for l in &ws.layer_bgs {
                pass.set_pipeline(&self.rt.p.rms_norm);
                pass.set_bind_group(0, &l.attn_norm, &[]);
                pass.dispatch_workgroups(1, b_u32, 1);

                run_mm(&mut pass, &l.w_q);
                if let Some(bg) = &l.b_q {
                    pass.set_pipeline(&self.rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_q_wg, b_u32, 1);
                }
                run_mm(&mut pass, &l.w_k);
                if let Some(bg) = &l.b_k {
                    pass.set_pipeline(&self.rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, b_u32, 1);
                }
                run_mm(&mut pass, &l.w_v);
                if let Some(bg) = &l.b_v {
                    pass.set_pipeline(&self.rt.p.add_bias);
                    pass.set_bind_group(0, bg, &[]);
                    pass.dispatch_workgroups(bias_kv_wg, b_u32, 1);
                }

                pass.set_pipeline(&self.rt.p.rope_kv);
                pass.set_bind_group(0, &l.rope_kv, &[]);
                pass.dispatch_workgroups(rope_wg, b_u32, 1);

                pass.set_pipeline(&self.rt.p.gqa_attn);
                pass.set_bind_group(0, &l.attn, &[]);
                pass.dispatch_workgroups(self.arch.n_heads as u32, b_u32, 1);

                run_mm(&mut pass, &l.w_o);

                pass.set_pipeline(&self.rt.p.rms_norm);
                pass.set_bind_group(0, &l.ffn_norm, &[]);
                pass.dispatch_workgroups(1, b_u32, 1);

                run_mm(&mut pass, &l.w_gate);
                run_mm(&mut pass, &l.w_up);

                pass.set_pipeline(&self.rt.p.silu_mul);
                pass.set_bind_group(0, &l.silu_mul, &[]);
                pass.dispatch_workgroups(silu_wg, 1, 1);

                run_mm(&mut pass, &l.w_down);
            }

            if run_final_norm {
                pass.set_pipeline(&self.rt.p.rms_norm);
                pass.set_bind_group(0, &ws.score_norm_bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }

        if let Some((dst_buf, slot_idx)) = copy_to_slot {
            let byte_len = (self.arch.dim * 4) as u64;
            enc.copy_buffer_to_buffer(&ws.xn, 0, dst_buf, (slot_idx as u64) * byte_len, byte_len);
        }
        self.rt.queue.submit(Some(enc.finish()));
        Ok(())
    }

    /// Runs a chunk of `<= FW_GPU_MAX_BATCH` tokens through all causal layers at `base_pos`,
    /// optionally applying `score_norm` on the final token and reading back its `dim`-element vector.
    fn run_chunk(
        &self,
        ws: &FwWorkspace,
        base_pos: usize,
        tokens: &[u32],
        read_final_norm: bool,
    ) -> Result<Option<Vec<f32>>> {
        if tokens.is_empty() {
            return Ok(None);
        }
        if !read_final_norm {
            self.submit_chunk(ws, base_pos, tokens, false, None)?;
            return Ok(None);
        }
        self.submit_chunk(ws, base_pos, tokens, true, Some((&ws.readback, 0)))?;
        let d = self.arch.dim;
        let byte_len = (d * 4) as u64;
        let slice = ws.readback.slice(0..byte_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.rt.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| anyhow!("Firewater GPU readback error: {e}"))?
            .map_err(|e| anyhow!("Firewater GPU map error: {e:?}"))?;

        let view = slice
            .get_mapped_range()
            .map_err(|e| anyhow!("Firewater GPU mapped range error: {e:?}"))?;
        let mut out = Vec::with_capacity(d);
        for c in view.chunks_exact(4) {
            out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        drop(view);
        ws.readback.unmap();
        Ok(Some(out))
    }

    fn dot_score_head(&self, xn: &[f32]) -> (f64, f64) {
        let mut raw_logit = self.score_bias as f64;
        for (&w, &v) in self.score_weight.iter().zip(xn.iter()) {
            raw_logit += (w as f64) * (v as f64);
        }
        let tau = (self.arch.calibration_temperature as f64).max(1e-4);
        let cal_logit = (raw_logit + self.arch.calibration_bias as f64) / tau;
        (raw_logit, cal_logit)
    }

    /// Encodes `state_tokens` ONCE on GPU (reusing any matching causal KV prefix already in `ws.kv_cache`)
    /// and snapshots the active `0..s_len` KV prefix into an isolated `FirewaterGpuEncodedState`.
    pub fn encode_state_tokens(&self, state_tokens: &[u32]) -> Result<FirewaterGpuEncodedState> {
        let mut ws = self.ws.lock().unwrap();
        let s_len = state_tokens.len().min(ws.max_seq_len.saturating_sub(1));
        let common = ws
            .cached_kv_tokens
            .iter()
            .zip(state_tokens[..s_len].iter())
            .take_while(|(a, b)| a == b)
            .count();
        ws.cached_kv_tokens.truncate(common);

        let mut pos = common;
        while pos < s_len {
            let end = (pos + FW_GPU_MAX_BATCH).min(s_len);
            self.submit_chunk(&ws, pos, &state_tokens[pos..end], false, None)?;
            pos = end;
        }
        ws.cached_kv_tokens.clear();
        ws.cached_kv_tokens.extend_from_slice(&state_tokens[..s_len]);

        let kvd = self.arch.kv_dim();
        let active_bytes = ((s_len * kvd * 2 * 4).max(16)) as u64;
        let mut kv_copy = Vec::with_capacity(ws.kv_cache.len());
        let mut enc = self
            .rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fw-kv-snapshot"),
            });
        for src in &ws.kv_cache {
            let dst = self.rt.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("fw-kv-snap"),
                size: active_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(src, 0, &dst, 0, active_bytes);
            kv_copy.push(dst);
        }
        self.rt.queue.submit(Some(enc.finish()));
        Ok(FirewaterGpuEncodedState {
            seq_len: s_len,
            kv_cache: kv_copy,
        })
    }

    /// Scores one proposition's tokens against a previously snapshotted `FirewaterGpuEncodedState`.
    pub fn score_proposition_tokens(
        &self,
        state: &FirewaterGpuEncodedState,
        q_tokens: &[u32],
    ) -> Result<(f64, f64, u32)> {
        let mut ws = self.ws.lock().unwrap();
        ws.cached_kv_tokens.clear();
        let kvd = self.arch.kv_dim();
        let active_bytes = ((state.seq_len * kvd * 2 * 4).max(16)) as u64;
        let mut enc = self
            .rt
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fw-kv-restore"),
            });
        for (src, dst) in state.kv_cache.iter().zip(ws.kv_cache.iter()) {
            enc.copy_buffer_to_buffer(src, 0, dst, 0, active_bytes);
        }
        self.rt.queue.submit(Some(enc.finish()));

        let max_q = ws.max_seq_len.saturating_sub(state.seq_len).max(1);
        let q_slice = &q_tokens[..q_tokens.len().min(max_q)];
        let mut pos = 0usize;
        let mut final_xn = Vec::new();
        while pos < q_slice.len() {
            let end = (pos + FW_GPU_MAX_BATCH).min(q_slice.len());
            let is_last = end == q_slice.len();
            if let Some(xn) = self.run_chunk(&ws, state.seq_len + pos, &q_slice[pos..end], is_last)?
            {
                final_xn = xn;
            }
            pos = end;
        }
        let (raw, cal) = self.dot_score_head(&final_xn);
        Ok((raw, cal, q_slice.len() as u32))
    }

    /// Ultra-fast zero-copy path for `FirewaterModel::evaluate`:
    /// 1. Automatically reuses any matching causal KV prefix already resident in `ws.kv_cache`
    ///    (skips the 46-token hardened `v0.3.x` system prompt on every warm call, and skips the
    ///    entire JSON state on repeat calls — bit-for-bit identical!).
    /// 2. Automatically reuses shared proposition prefixes (`EVALUATE_PROPOSITION: ... => `)
    ///    across consecutive `noul` / `choice` / `score` propositions!
    /// 3. Pipelines ALL propositions back-to-back into `ws.batch_readback` with ONE single GPU
    ///    readback sync per batch of up to 64 propositions (eliminating per-proposition GPU stalls!).
    pub fn evaluate_state_and_propositions(
        &self,
        state_tokens: &[u32],
        prop_token_lists: &[Vec<u32>],
    ) -> Result<(u32, Vec<(f64, f64, u32)>)> {
        let mut ws = self.ws.lock().unwrap();
        let s_len = state_tokens.len().min(ws.max_seq_len.saturating_sub(1));

        // 1. Exact causal KV prefix reuse across requests (skips static system prompt & shared state!)
        let state_common = ws
            .cached_kv_tokens
            .iter()
            .zip(state_tokens[..s_len].iter())
            .take_while(|(a, b)| a == b)
            .count();

        let mut prev_prop: Vec<u32> = if state_common == s_len && ws.cached_kv_tokens.len() > s_len {
            ws.cached_kv_tokens[s_len..].to_vec()
        } else {
            Vec::new()
        };

        if state_common < s_len {
            ws.cached_kv_tokens.truncate(state_common);
            let mut pos = state_common;
            while pos < s_len {
                let end = (pos + FW_GPU_MAX_BATCH).min(s_len);
                self.submit_chunk(&ws, pos, &state_tokens[pos..end], false, None)?;
                pos = end;
            }
            ws.cached_kv_tokens.clear();
            ws.cached_kv_tokens.extend_from_slice(&state_tokens[..s_len]);
        }

        let max_q = ws.max_seq_len.saturating_sub(s_len).max(1);
        let d = self.arch.dim;
        let byte_len = (d * 4) as u64;
        let mut results = Vec::with_capacity(prop_token_lists.len());

        // 2. Process propositions in pipelined batches of up to FW_MAX_BATCH_READBACK (64)
        //    with ONE single map_async + wait_indefinitely() per batch!
        for batch_chunk in prop_token_lists.chunks(FW_MAX_BATCH_READBACK) {
            let mut q_lens = Vec::with_capacity(batch_chunk.len());
            for (slot_idx, q_tokens) in batch_chunk.iter().enumerate() {
                let q_slice = &q_tokens[..q_tokens.len().min(max_q)];
                q_lens.push(q_slice.len() as u32);
                // Reuse any matching proposition prefix already valid at `s_len..` in `ws.kv_cache`
                // (leaving >= 1 trailing token so `score_norm` produces the exact final hidden vector).
                let q_common = prev_prop
                    .iter()
                    .zip(q_slice.iter())
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(q_slice.len().saturating_sub(1));

                let mut qpos = q_common;
                while qpos < q_slice.len() {
                    let end = (qpos + FW_GPU_MAX_BATCH).min(q_slice.len());
                    let is_last = end == q_slice.len();
                    let copy_target = if is_last {
                        Some((&ws.batch_readback, slot_idx))
                    } else {
                        None
                    };
                    self.submit_chunk(
                        &ws,
                        s_len + qpos,
                        &q_slice[qpos..end],
                        is_last,
                        copy_target,
                    )?;
                    qpos = end;
                }
                prev_prop.clear();
                prev_prop.extend_from_slice(q_slice);
            }

            let total_read_bytes = (batch_chunk.len() as u64) * byte_len;
            let slice = ws.batch_readback.slice(0..total_read_bytes);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = self.rt.device.poll(wgpu::PollType::wait_indefinitely());
            rx.recv()
                .map_err(|e| anyhow!("Firewater GPU batch readback error: {e}"))?
                .map_err(|e| anyhow!("Firewater GPU batch map error: {e:?}"))?;

            let view = slice
                .get_mapped_range()
                .map_err(|e| anyhow!("Firewater GPU batch mapped range error: {e:?}"))?;
            let mut xn = vec![0.0_f32; d];
            for (slot_idx, &q_len) in q_lens.iter().enumerate() {
                let off = slot_idx * d * 4;
                for (i, c) in view[off..off + d * 4].chunks_exact(4).enumerate() {
                    xn[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
                let (raw, cal) = self.dot_score_head(&xn);
                results.push((raw, cal, q_len));
            }
            drop(view);
            ws.batch_readback.unmap();
        }

        // Preserve exact valid KV contents (`state_tokens ++ last_prop`) for the next call!
        ws.cached_kv_tokens.clear();
        ws.cached_kv_tokens.extend_from_slice(&state_tokens[..s_len]);
        ws.cached_kv_tokens.extend_from_slice(&prev_prop);

        Ok((s_len as u32, results))
    }
}
