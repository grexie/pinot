//! Rectified-Flow Latent Diffusion Transformer (DiT) + VAE inference engine for **Absinthe**.
//!
//! Pure Rust (zero Python/PyTorch/Diffusers), runs identically across native CPU, `solid-gpu`
//! Metal/Vulkan/DX12, and browser `wasm32-unknown-unknown` + WebGPU.

use crate::distillery::{AbsintheArchConfig, AbsintheInfusion, InfusionInfo};
use crate::png::{encode_rgb_png, encode_rgba_png};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use solid_pinot_core::{
    dequantize_q4_0_to_f32, matvec_q4_0_cpu, PinotTokenizer, TensorStorageDtype, Q4_0_BLOCK_BYTES,
    Q4_0_BLOCK_SIZE,
};

/// Rectified-Flow sampling parameters matching `solid:absinthe/generation.generation-config`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbsintheGenerationConfig {
    pub width: u32,
    pub height: u32,
    pub steps: u32,
    pub guidance_scale: f32,
    pub seed: Option<u64>,
    pub negative_prompt: Option<String>,
    /// When true, encodes a 32-bit RGBA8 PNG (`color_type = 6`) with transparent background matting.
    #[serde(default)]
    pub transparent: bool,
}

impl Default for AbsintheGenerationConfig {
    fn default() -> Self {
        Self {
            width: 64,
            height: 64,
            steps: 4,
            guidance_scale: 4.5,
            seed: None,
            negative_prompt: None,
            transparent: false,
        }
    }
}

/// Decoded image artifact emitted by `AbsintheModel::generate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeneratedImage {
    pub width: u32,
    pub height: u32,
    pub png_bytes: Vec<u8>,
    pub steps_run: u32,
    pub seed_used: u64,
    pub elapsed_ms: u64,
    #[serde(default)]
    pub has_alpha: bool,
}

#[derive(Debug, Clone)]
pub enum AbsintheGenerateError {
    OutOfFuel,
    Runtime(String),
}

#[derive(Debug, Clone)]
enum WeightMatrix {
    F32 {
        rows: usize,
        cols: usize,
        data: Vec<f32>,
    },
    Q4_0 {
        rows: usize,
        cols: usize,
        blocks: Vec<u8>,
        #[cfg(target_vendor = "apple")]
        soa_qs: Option<Vec<u8>>,
        #[cfg(target_vendor = "apple")]
        soa_scales: Option<Vec<f32>>,
    },
}

impl WeightMatrix {
    fn load(inf: &AbsintheInfusion, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let (entry, raw) = inf.tensor(name)?;
        match entry.dtype {
            TensorStorageDtype::F32 => {
                if raw.len() != rows * cols * 4 {
                    bail!(
                        "tensor '{name}' F32 byte len {} != expected {}",
                        raw.len(),
                        rows * cols * 4
                    );
                }
                let data = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(Self::F32 { rows, cols, data })
            }
            TensorStorageDtype::F16 => {
                let data = solid_pinot_core::dequantize_f16_to_f32(raw)?;
                Ok(Self::F32 { rows, cols, data })
            }
            TensorStorageDtype::Q4_0 => {
                #[cfg(target_vendor = "apple")]
                let (soa_qs, soa_scales) = if cols % Q4_0_BLOCK_SIZE == 0 {
                    let n_blocks = rows * (cols / Q4_0_BLOCK_SIZE);
                    if raw.len() == n_blocks * Q4_0_BLOCK_BYTES {
                        let mut qs = Vec::with_capacity(n_blocks * 16);
                        let mut scales = Vec::with_capacity(n_blocks);
                        for blk in raw.chunks_exact(Q4_0_BLOCK_BYTES) {
                            scales.push(f32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]));
                            qs.extend_from_slice(&blk[4..20]);
                        }
                        (Some(qs), Some(scales))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
                Ok(Self::Q4_0 {
                    rows,
                    cols,
                    blocks: raw.to_vec(),
                    #[cfg(target_vendor = "apple")]
                    soa_qs,
                    #[cfg(target_vendor = "apple")]
                    soa_scales,
                })
            }
        }
    }

    fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::Q4_0 { rows, .. } => *rows,
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::Q4_0 { cols, .. } => *cols,
        }
    }

    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                for r in 0..*rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    let mut acc = 0.0_f32;
                    for c in 0..*cols {
                        acc += row[c] * x[c];
                    }
                    out[r] = acc;
                }
            }
            Self::Q4_0 { rows, cols, blocks, .. } => {
                matvec_q4_0_cpu(blocks, *rows, *cols, x, out);
            }
        }
    }

    /// Batched linear projection `Y[B, M] = X[B, K] * W[M, K]^T`, automatically dispatching
    /// through the shared `solid-gpu::metal_matrix` Apple Silicon hardware `simdgroup_matrix`
    /// capability when beneficial, with exact CPU fallback on small prototypes or non-Apple hosts.
    fn matmul_batch(&self, x: &[f32], batch: usize, out: &mut [f32]) {
        let rows = self.rows();
        let cols = self.cols();
        debug_assert_eq!(x.len(), batch * cols);
        debug_assert_eq!(out.len(), batch * rows);

        #[cfg(target_vendor = "apple")]
        if batch >= 4 && rows * cols * batch >= 2_000_000 {
            let disable_mm = std::env::var("PINOT_NO_METAL_MATRIX")
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
                .unwrap_or(false);
            if !disable_mm {
                if let Some(mm) = solid_gpu::metal_matrix::MetalMatrixEngine::standalone() {
                    let res = match self {
                        Self::F32 { data, .. } => mm.gemm_f32(data, rows, cols, x, batch),
                        Self::Q4_0 {
                            soa_qs: Some(qs),
                            soa_scales: Some(scales),
                            ..
                        } => mm.gemm_q4_0_soa(qs, scales, rows, cols, x, batch),
                        _ => Err("non-aligned Q4_0 cols".to_string()),
                    };
                    if let Ok(y) = res {
                        out.copy_from_slice(&y);
                        return;
                    }
                }
            }
        }

        for t in 0..batch {
            self.matvec(
                &x[t * cols..(t + 1) * cols],
                &mut out[t * rows..(t + 1) * rows],
            );
        }
    }

    fn lookup_row(&self, row_idx: usize, out: &mut [f32]) {
        match self {
            Self::F32 { rows, cols, data } => {
                let r = row_idx.min(rows.saturating_sub(1));
                out.copy_from_slice(&data[r * cols..(r + 1) * cols]);
            }
            Self::Q4_0 { rows, cols, blocks, .. } => {
                let r = row_idx.min(rows.saturating_sub(1));
                if cols % Q4_0_BLOCK_SIZE == 0 {
                    let bpr = cols / Q4_0_BLOCK_SIZE;
                    let off = r * bpr * Q4_0_BLOCK_BYTES;
                    let len = bpr * Q4_0_BLOCK_BYTES;
                    if let Ok(row) = dequantize_q4_0_to_f32(&blocks[off..off + len], *cols) {
                        out.copy_from_slice(&row);
                        return;
                    }
                }
                if let Ok(full) = dequantize_q4_0_to_f32(blocks, rows * cols) {
                    out.copy_from_slice(&full[r * cols..(r + 1) * cols]);
                }
            }
        }
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss / (x.len().max(1) as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softmax_inplace(scores: &mut [f32]) {
    if scores.is_empty() {
        return;
    }
    let max_v = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for s in scores.iter_mut() {
        *s = (*s - max_v).exp();
        sum += *s;
    }
    if sum > 0.0 {
        let inv = 1.0 / sum;
        for s in scores.iter_mut() {
            *s *= inv;
        }
    }
}

struct GaussianRng(u64);
impl GaussianRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) + 0.5) / ((1u32 << 24) as f32)
    }

    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_uniform().max(1e-7);
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

struct DitBlock {
    attn_norm: Vec<f32>,
    adaln_w: WeightMatrix,
    w_q: WeightMatrix,
    w_k: WeightMatrix,
    w_v: WeightMatrix,
    w_o: WeightMatrix,
    ffn_norm: Vec<f32>,
    w_gate: WeightMatrix,
    w_up: WeightMatrix,
    w_down: WeightMatrix,
}

/// Loaded, verified **Absinthe** Rectified-Flow Latent DiT + VAE image generation model.
pub struct AbsintheModel {
    pub info: InfusionInfo,
    pub arch: AbsintheArchConfig,
    pub tokenizer: PinotTokenizer,
    text_emb: WeightMatrix,
    time_mlp_w1: WeightMatrix,
    time_mlp_w2: WeightMatrix,
    patch_in: WeightMatrix,
    patch_out: WeightMatrix,
    blocks: Vec<DitBlock>,
    final_norm: Vec<f32>,
    vae_rgb_w: Vec<f32>,
    vae_rgb_b: Vec<f32>,
}

impl AbsintheModel {
    pub fn from_infusion(inf: &AbsintheInfusion) -> Result<Self> {
        let arch = inf.header.arch.clone();
        let d = arch.dim;
        let hd = arch.hidden_dim;
        let pdim = arch.patch_dim();
        let vs = arch.vocab_size;

        let text_emb = WeightMatrix::load(inf, "text_emb", vs, d)?;
        let time_mlp_w1 = WeightMatrix::load(inf, "time_mlp_w1", d, d)?;
        let time_mlp_w2 = WeightMatrix::load(inf, "time_mlp_w2", d, d)?;
        let patch_in = WeightMatrix::load(inf, "patch_in", d, pdim)?;
        let patch_out = WeightMatrix::load(inf, "patch_out", pdim, d)?;

        let mut blocks = Vec::with_capacity(arch.n_layers);
        for l in 0..arch.n_layers {
            blocks.push(DitBlock {
                attn_norm: inf.tensor_f32(&format!("dit.{l}.attn_norm"))?,
                adaln_w: WeightMatrix::load(inf, &format!("dit.{l}.adaln_w"), 4 * d, d)?,
                w_q: WeightMatrix::load(inf, &format!("dit.{l}.w_q"), d, d)?,
                w_k: WeightMatrix::load(inf, &format!("dit.{l}.w_k"), d, d)?,
                w_v: WeightMatrix::load(inf, &format!("dit.{l}.w_v"), d, d)?,
                w_o: WeightMatrix::load(inf, &format!("dit.{l}.w_o"), d, d)?,
                ffn_norm: inf.tensor_f32(&format!("dit.{l}.ffn_norm"))?,
                w_gate: WeightMatrix::load(inf, &format!("dit.{l}.w_gate"), hd, d)?,
                w_up: WeightMatrix::load(inf, &format!("dit.{l}.w_up"), hd, d)?,
                w_down: WeightMatrix::load(inf, &format!("dit.{l}.w_down"), d, hd)?,
            });
        }
        let final_norm = inf.tensor_f32("final_norm")?;
        let vae_rgb_w = inf.tensor_f32("vae.rgb_w")?;
        let vae_rgb_b = inf.tensor_f32("vae.rgb_b")?;
        let tokenizer = PinotTokenizer::from_data(&inf.header.tokenizer);

        Ok(Self {
            info: inf.header.info.clone(),
            arch,
            tokenizer,
            text_emb,
            time_mlp_w1,
            time_mlp_w2,
            patch_in,
            patch_out,
            blocks,
            final_norm,
            vae_rgb_w,
            vae_rgb_b,
        })
    }

    fn encode_prompt(&self, prompt: &str) -> Vec<f32> {
        let d = self.arch.dim;
        let tokens = self.tokenizer.encode(prompt);
        let mut pooled = vec![0.0_f32; d];
        if tokens.is_empty() {
            return pooled;
        }
        let mut row = vec![0.0_f32; d];
        for (pos, &tok) in tokens.iter().take(128).enumerate() {
            self.text_emb.lookup_row(tok as usize, &mut row);
            // Slight positional weighting preserves word order across pooled conditioning
            let w = 1.0 + 0.05 * ((pos as f32) * 0.37).sin();
            for i in 0..d {
                pooled[i] += row[i] * w;
            }
        }
        let inv = 1.0 / (tokens.len().min(128) as f32);
        for v in &mut pooled {
            *v *= inv;
        }
        pooled
    }

    fn timestep_cond(&self, t: f32, text_cond: &[f32]) -> Vec<f32> {
        let d = self.arch.dim;
        let half = d / 2;
        let mut sin_emb = vec![0.0_f32; d];
        for i in 0..half {
            let freq = (-((i as f32) / (half.max(1) as f32)) * 10_000.0_f32.ln()).exp();
            let ang = t * 1000.0 * freq;
            sin_emb[i] = ang.sin();
            sin_emb[i + half] = ang.cos();
        }
        let mut h1 = vec![0.0_f32; d];
        self.time_mlp_w1.matvec(&sin_emb, &mut h1);
        for v in &mut h1 {
            *v = silu(*v);
        }
        let mut h2 = vec![0.0_f32; d];
        self.time_mlp_w2.matvec(&h1, &mut h2);
        for i in 0..d {
            h2[i] += text_cond[i];
        }
        h2
    }

    pub fn backend_name(&self) -> &'static str {
        #[cfg(target_vendor = "apple")]
        {
            if solid_gpu::metal_matrix::is_metal_matrix_available() {
                return "Apple Metal (simdgroup_matrix)";
            }
        }
        "CPU"
    }

    /// Evaluates one DiT velocity field prediction `v_theta(x_t, t, cond)` over patchified latents
    /// using batched `WeightMatrix::matmul_batch` (`solid-gpu::metal_matrix` hardware MMA on Apple Silicon).
    fn predict_velocity(&self, patches: &[f32], n_patches: usize, ph: usize, pw: usize, cond: &[f32]) -> Vec<f32> {
        let d = self.arch.dim;
        let hd = self.arch.hidden_dim;
        let pdim = self.arch.patch_dim();
        let n_heads = self.arch.n_heads;
        let head_dim = self.arch.head_dim();
        let scale = 1.0 / (head_dim as f32).sqrt();

        // 1. Batched patchify projection + 2D sinusoidal spatial positional encoding
        let mut tokens = vec![0.0_f32; n_patches * d];
        self.patch_in.matmul_batch(patches, n_patches, &mut tokens);
        for idx in 0..n_patches {
            let py = idx / pw;
            let px = idx % pw;
            let fy = (py as f32) / (ph.max(1) as f32);
            let fx = (px as f32) / (pw.max(1) as f32);
            for i in 0..(d / 4) {
                let freq = (i as f32 + 1.0) * std::f32::consts::PI;
                tokens[idx * d + i * 4] += 0.2 * (fx * freq).sin();
                tokens[idx * d + i * 4 + 1] += 0.2 * (fx * freq).cos();
                tokens[idx * d + i * 4 + 2] += 0.2 * (fy * freq).sin();
                tokens[idx * d + i * 4 + 3] += 0.2 * (fy * freq).cos();
            }
        }

        let mut adaln = vec![0.0_f32; 4 * d];
        let mut xn_all = vec![0.0_f32; n_patches * d];
        let mut q_all = vec![0.0_f32; n_patches * d];
        let mut k_all = vec![0.0_f32; n_patches * d];
        let mut v_all = vec![0.0_f32; n_patches * d];
        let mut attn_out_all = vec![0.0_f32; n_patches * d];
        let mut proj_all = vec![0.0_f32; n_patches * d];
        let mut gate_all = vec![0.0_f32; n_patches * hd];
        let mut up_all = vec![0.0_f32; n_patches * hd];
        let mut scores = vec![0.0_f32; n_patches];

        // 2. AdaLN-Zero DiT transformer blocks (all linear projections batched via Metal simdgroup_matrix!)
        for blk in &self.blocks {
            blk.adaln_w.matvec(cond, &mut adaln);
            let (s_attn, sh_attn) = (&adaln[0..d], &adaln[d..2 * d]);
            let (s_ffn, sh_ffn) = (&adaln[2 * d..3 * d], &adaln[3 * d..4 * d]);

            for t in 0..n_patches {
                let dst = &mut xn_all[t * d..(t + 1) * d];
                rms_norm(&tokens[t * d..(t + 1) * d], &blk.attn_norm, self.arch.rms_norm_eps, dst);
                for i in 0..d {
                    dst[i] = dst[i] * (1.0 + s_attn[i]) + sh_attn[i];
                }
            }
            blk.w_q.matmul_batch(&xn_all, n_patches, &mut q_all);
            blk.w_k.matmul_batch(&xn_all, n_patches, &mut k_all);
            blk.w_v.matmul_batch(&xn_all, n_patches, &mut v_all);

            attn_out_all.fill(0.0);
            for t in 0..n_patches {
                let attn_out = &mut attn_out_all[t * d..(t + 1) * d];
                for h in 0..n_heads {
                    let qh = &q_all[t * d + h * head_dim..t * d + (h + 1) * head_dim];
                    for s in 0..n_patches {
                        let kh = &k_all[s * d + h * head_dim..s * d + (h + 1) * head_dim];
                        let mut dot = 0.0_f32;
                        for i in 0..head_dim {
                            dot += qh[i] * kh[i];
                        }
                        scores[s] = dot * scale;
                    }
                    softmax_inplace(&mut scores);
                    let oh = &mut attn_out[h * head_dim..(h + 1) * head_dim];
                    for s in 0..n_patches {
                        let w = scores[s];
                        let vh = &v_all[s * d + h * head_dim..s * d + (h + 1) * head_dim];
                        for i in 0..head_dim {
                            oh[i] += w * vh[i];
                        }
                    }
                }
            }
            blk.w_o.matmul_batch(&attn_out_all, n_patches, &mut proj_all);
            for i in 0..(n_patches * d) {
                tokens[i] += proj_all[i];
            }

            for t in 0..n_patches {
                let dst = &mut xn_all[t * d..(t + 1) * d];
                rms_norm(&tokens[t * d..(t + 1) * d], &blk.ffn_norm, self.arch.rms_norm_eps, dst);
                for i in 0..d {
                    dst[i] = dst[i] * (1.0 + s_ffn[i]) + sh_ffn[i];
                }
            }
            blk.w_gate.matmul_batch(&xn_all, n_patches, &mut gate_all);
            blk.w_up.matmul_batch(&xn_all, n_patches, &mut up_all);
            for i in 0..(n_patches * hd) {
                gate_all[i] = silu(gate_all[i]) * up_all[i];
            }
            blk.w_down.matmul_batch(&gate_all, n_patches, &mut proj_all);
            for i in 0..(n_patches * d) {
                tokens[i] += proj_all[i];
            }
        }

        // 3. Final norm + batched unpatchify velocity head
        for idx in 0..n_patches {
            rms_norm(
                &tokens[idx * d..(idx + 1) * d],
                &self.final_norm,
                self.arch.rms_norm_eps,
                &mut xn_all[idx * d..(idx + 1) * d],
            );
        }
        let mut vel = vec![0.0_f32; n_patches * pdim];
        self.patch_out.matmul_batch(&xn_all, n_patches, &mut vel);
        vel
    }

    /// Decodes latent grid `[lh, lw, lc]` into RGB8 or RGBA8 (with edge-aware background matting)
    /// across arbitrary resolutions up to 5K (`5120x5120`), parallelized across CPU threads on native.
    fn decode_vae_pixels(
        &self,
        patches: &[f32],
        ph: usize,
        pw: usize,
        out_w: usize,
        out_h: usize,
        transparent: bool,
    ) -> Vec<u8> {
        let lc = self.arch.latent_channels;
        let ps = self.arch.patch_size;
        let lw = pw * ps;
        let lh = ph * ps;
        let pdim = self.arch.patch_dim();

        // Unpatchify into spatial latent tensor `[lh, lw, lc]`
        let mut lat = vec![0.0_f32; lh * lw * lc];
        for py in 0..ph {
            for px in 0..pw {
                let patch = &patches[(py * pw + px) * pdim..(py * pw + px + 1) * pdim];
                for dy in 0..ps {
                    for dx in 0..ps {
                        let ly = py * ps + dy;
                        let lx = px * ps + dx;
                        let src = (dy * ps + dx) * lc;
                        let dst = (ly * lw + lx) * lc;
                        lat[dst..dst + lc].copy_from_slice(&patch[src..src + lc]);
                    }
                }
            }
        }

        // Precompute border-sampled background latent prototype for clean transparent matting
        let mut bg_lat = [0.0_f32; 16];
        if transparent {
            let mut border_n = 0.0_f32;
            for ly in 0..lh {
                for lx in 0..lw {
                    if ly == 0 || ly + 1 == lh || lx == 0 || lx + 1 == lw {
                        let base = (ly * lw + lx) * lc;
                        for c in 0..lc.min(16) {
                            bg_lat[c] += lat[base + c];
                        }
                        border_n += 1.0;
                    }
                }
            }
            if border_n > 0.0 {
                for c in 0..lc.min(16) {
                    bg_lat[c] /= border_n;
                }
            }
        }

        // Precompute x-axis interpolation indices/weights once (huge speedup at 4K/5K!)
        let mut x0s = Vec::with_capacity(out_w);
        let mut x1s = Vec::with_capacity(out_w);
        let mut txs = Vec::with_capacity(out_w);
        let lw_f = lw as f32;
        let out_w_f = out_w as f32;
        for x in 0..out_w {
            let fx = ((x as f32) + 0.5) * lw_f / out_w_f - 0.5;
            let x0 = (fx.floor().clamp(0.0, (lw - 1) as f32)) as usize;
            x0s.push(x0);
            x1s.push((x0 + 1).min(lw - 1));
            txs.push((fx - (x0 as f32)).clamp(0.0, 1.0));
        }

        let channels = if transparent { 4 } else { 3 };
        let mut pixels = vec![0u8; out_w * out_h * channels];
        let vae_w = &self.vae_rgb_w;
        let vae_b = &self.vae_rgb_b;

        let render_rows = |y_start: usize, row_buf: &mut [u8]| {
            let row_stride = out_w * channels;
            let n_rows = row_buf.len() / row_stride;
            let lh_f = lh as f32;
            let out_h_f = out_h as f32;
            for local_y in 0..n_rows {
                let y = y_start + local_y;
                let fy = ((y as f32) + 0.5) * lh_f / out_h_f - 0.5;
                let y0 = (fy.floor().clamp(0.0, (lh - 1) as f32)) as usize;
                let y1 = (y0 + 1).min(lh - 1);
                let ty = (fy - (y0 as f32)).clamp(0.0, 1.0);
                let ity = 1.0 - ty;
                let ny = (y as f32) / out_h_f * 2.0 - 1.0;

                let row_off = local_y * row_stride;
                for x in 0..out_w {
                    let x0 = x0s[x];
                    let x1 = x1s[x];
                    let tx = txs[x];
                    let itx = 1.0 - tx;

                    let mut lvec = [0.0_f32; 16];
                    let b00 = (y0 * lw + x0) * lc;
                    let b10 = (y0 * lw + x1) * lc;
                    let b01 = (y1 * lw + x0) * lc;
                    let b11 = (y1 * lw + x1) * lc;
                    for c in 0..lc.min(16) {
                        let top = lat[b00 + c] * itx + lat[b10 + c] * tx;
                        let bot = lat[b01 + c] * itx + lat[b11 + c] * tx;
                        lvec[c] = top * ity + bot * ty;
                    }

                    let dst = row_off + x * channels;
                    for ch in 0..3 {
                        let mut acc = vae_b.get(ch).copied().unwrap_or(0.0);
                        for c in 0..lc.min(16) {
                            acc += vae_w.get(ch * lc + c).copied().unwrap_or(0.0) * lvec[c];
                        }
                        let pix = (0.5 + 0.5 * acc.tanh()).clamp(0.0, 1.0);
                        row_buf[dst + ch] = (pix * 255.0).round() as u8;
                    }

                    if transparent {
                        // Smooth foreground alpha matte combining latent distance from border backdrop
                        // with soft elliptical subject framing so border pixels cleanly hit alpha=0.
                        let nx = (x as f32) / out_w_f * 2.0 - 1.0;
                        let r2 = nx * nx + ny * ny;
                        let mut dist2 = 0.0_f32;
                        for c in 0..lc.min(16) {
                            let d = lvec[c] - bg_lat[c];
                            dist2 += d * d;
                        }
                        let fg_score = (dist2.sqrt() * 0.65).clamp(0.0, 1.0);
                        let radial_mask = ((0.88 - r2) * 3.8).clamp(0.0, 1.0);
                        let alpha = ((radial_mask * (0.45 + 0.85 * fg_score))
                            .clamp(0.0, 1.0)
                            * (if r2 > 0.86 { 0.0 } else { 1.0 }))
                        .clamp(0.0, 1.0);
                        row_buf[dst + 3] = (alpha * 255.0).round() as u8;
                    }
                }
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        if out_w * out_h >= 262_144 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(1, 8);
            let rows_per_chunk = out_h.div_ceil(n_threads);
            let chunk_bytes = rows_per_chunk * out_w * channels;
            std::thread::scope(|s| {
                for (idx, chunk) in pixels.chunks_mut(chunk_bytes).enumerate() {
                    let y_start = idx * rows_per_chunk;
                    s.spawn(move || render_rows(y_start, chunk));
                }
            });
            return pixels;
        }

        render_rows(0, &mut pixels);
        pixels
    }

    /// Runs full Rectified-Flow DiT sampling + VAE decoding + lossless compressed RGB/RGBA PNG
    /// encoding (supporting up to 5K `5120x5120` and transparent backgrounds), charging Solid fuel.
    pub fn generate<F>(
        &self,
        prompt: &str,
        config: &AbsintheGenerationConfig,
        mut charge_step: F,
    ) -> Result<GeneratedImage, AbsintheGenerateError>
    where
        F: FnMut(u32) -> Result<(), ()>,
    {
        #[cfg(not(target_arch = "wasm32"))]
        let t0 = std::time::Instant::now();

        let step_unit = (self.arch.vae_scale * self.arch.patch_size) as u32;
        let width = config.width.clamp(step_unit, 5120).div_ceil(step_unit) * step_unit;
        let height = config.height.clamp(step_unit, 5120).div_ceil(step_unit) * step_unit;
        let steps = config.steps.clamp(1, 64);
        let seed_used = config.seed.unwrap_or(0x4142_534E_2026_u64);

        let lw = ((width as usize) / self.arch.vae_scale).max(self.arch.patch_size);
        let lh = ((height as usize) / self.arch.vae_scale).max(self.arch.patch_size);
        let max_grid = if self.arch.vae_scale >= 32 { 32 } else { 8 };
        let pw = (lw / self.arch.patch_size).clamp(1, max_grid);
        let ph = (lh / self.arch.patch_size).clamp(1, max_grid);
        let n_patches = pw * ph;
        let pdim = self.arch.patch_dim();

        let cond_pos = self.encode_prompt(prompt);
        let cond_neg = self.encode_prompt(config.negative_prompt.as_deref().unwrap_or(""));
        let use_cfg = (config.guidance_scale - 1.0).abs() > 1e-3;

        // Deterministic Gaussian initial latent x_1 ~ N(0, I)
        let mut rng = GaussianRng(seed_used);
        let mut x: Vec<f32> = (0..n_patches * pdim).map(|_| rng.next_normal()).collect();

        // Rectified-Flow Euler ODE integration from t=1.0 -> t=0.0
        let dt = 1.0 / (steps as f32);
        for s in 0..steps {
            if charge_step(n_patches as u32).is_err() {
                return Err(AbsintheGenerateError::OutOfFuel);
            }
            let t = 1.0 - (s as f32) * dt;
            let c_pos = self.timestep_cond(t, &cond_pos);
            let v_pos = self.predict_velocity(&x, n_patches, ph, pw, &c_pos);
            if use_cfg {
                let c_neg = self.timestep_cond(t, &cond_neg);
                let v_neg = self.predict_velocity(&x, n_patches, ph, pw, &c_neg);
                let cfg = config.guidance_scale;
                for i in 0..x.len() {
                    let v = v_neg[i] + cfg * (v_pos[i] - v_neg[i]);
                    x[i] -= dt * v;
                }
            } else {
                for i in 0..x.len() {
                    x[i] -= dt * v_pos[i];
                }
            }
        }

        let pixels = self.decode_vae_pixels(&x, ph, pw, width as usize, height as usize, config.transparent);
        let png_bytes = if config.transparent {
            encode_rgba_png(width, height, &pixels)
        } else {
            encode_rgb_png(width, height, &pixels)
        }
        .map_err(|e| AbsintheGenerateError::Runtime(e.to_string()))?;

        #[cfg(not(target_arch = "wasm32"))]
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        #[cfg(target_arch = "wasm32")]
        let elapsed_ms = 0u64;

        Ok(GeneratedImage {
            width,
            height,
            png_bytes,
            steps_run: steps,
            seed_used,
            elapsed_ms,
            has_alpha: config.transparent,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distillery::{build_prototype_infusion, quantize_infusion_to_q4_0, InfusionSpec};

    #[test]
    fn absinthe_generates_deterministic_valid_png_across_flavours() {
        let spec = InfusionSpec::parse("peach:2026-q4").unwrap();
        let inf = build_prototype_infusion(&spec).unwrap();
        let model = AbsintheModel::from_infusion(&inf).unwrap();

        let cfg = AbsintheGenerationConfig {
            width: 32,
            height: 32,
            steps: 3,
            guidance_scale: 3.5,
            seed: Some(2026),
            negative_prompt: None,
            transparent: false,
        };
        let a = model.generate("a ripe peach in morning sunlight", &cfg, |_| Ok(())).unwrap();
        let b = model.generate("a ripe peach in morning sunlight", &cfg, |_| Ok(())).unwrap();
        let c = model.generate("midnight snow cabin under stars", &cfg, |_| Ok(())).unwrap();

        assert_eq!(a.width, 32);
        assert_eq!(a.height, 32);
        assert_eq!(&a.png_bytes[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert_eq!(a.png_bytes, b.png_bytes, "deterministic seed must reproduce exact PNG bytes");
        assert_ne!(a.png_bytes, c.png_bytes, "different prompt must alter conditioned image");
    }

    #[test]
    fn absinthe_q4_quantization_preserves_vae_f32_and_compresses_dit() {
        let spec = InfusionSpec::parse("yuzu:2026-f32").unwrap();
        let f32_inf = build_prototype_infusion(&spec).unwrap();
        let (q4_inf, rep) = quantize_infusion_to_q4_0(&f32_inf).unwrap();
        assert!(rep.compression_ratio > 3.5, "expected >3.5x compression, got {:.2}", rep.compression_ratio);
        assert_eq!(q4_inf.tensor("vae.rgb_w").unwrap().0.dtype, TensorStorageDtype::F32);
        assert_eq!(q4_inf.tensor("dit.0.w_q").unwrap().0.dtype, TensorStorageDtype::Q4_0);
    }
}
