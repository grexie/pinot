//! Portable WebGPU / WGSL compute shaders for **Absinthe** Rectified-Flow DiT & VAE kernels.
//!
//! Dispatched natively through `solid:gpu/compute@0.1.0` (`wgpu` Metal/Vulkan/DX12) and in
//! web browsers through `navigator.gpu` alongside `solid_pinot::WGSL_MATVEC_Q4_0`.

/// AdaLN-Zero residual modulation kernel: `out[i] = x[i] * (1.0 + scale[i]) + shift[i]`.
pub const WGSL_DIT_ADALN_MODULATE: &str = r#"
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read> scale_shift: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_out: array<f32>;

struct Params {
    n_tokens: u32,
    dim: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.n_tokens * params.dim;
    if (idx >= total) {
        return;
    }
    let d = idx % params.dim;
    let scale = scale_shift[d];
    let shift = scale_shift[params.dim + d];
    y_out[idx] = x_in[idx] * (1.0 + scale) + shift;
}
"#;

/// Rectified-Flow Euler ODE integration step with Classifier-Free Guidance (CFG):
/// `v = v_uncond + cfg * (v_cond - v_uncond); x_next = x - dt * v`.
pub const WGSL_EULER_FLOW_STEP: &str = r#"
@group(0) @binding(0) var<storage, read_write> x_latent: array<f32>;
@group(0) @binding(1) var<storage, read> v_cond: array<f32>;
@group(0) @binding(2) var<storage, read> v_uncond: array<f32>;

struct FlowParams {
    count: u32,
    dt: f32,
    guidance_scale: f32,
}
@group(0) @binding(3) var<uniform> params: FlowParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) {
        return;
    }
    let v = v_uncond[idx] + params.guidance_scale * (v_cond[idx] - v_uncond[idx]);
    x_latent[idx] = x_latent[idx] - params.dt * v;
}
"#;

/// Bilinear latent-to-RGB VAE decoder upsampling shader (`[lh, lw, 4] -> [H, W, 3]`).
pub const WGSL_VAE_UPSAMPLE_RGB: &str = r#"
@group(0) @binding(0) var<storage, read> latents: array<f32>;
@group(0) @binding(1) var<storage, read> rgb_weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> rgb_out: array<f32>;

struct VaeParams {
    lw: u32,
    lh: u32,
    out_w: u32,
    out_h: u32,
}
@group(0) @binding(3) var<uniform> params: VaeParams;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.out_w || gid.y >= params.out_h) {
        return;
    }
    let fx = (f32(gid.x) + 0.5) * f32(params.lw) / f32(params.out_w) - 0.5;
    let fy = (f32(gid.y) + 0.5) * f32(params.lh) / f32(params.out_h) - 0.5;
    let x0 = u32(clamp(floor(fx), 0.0, f32(params.lw - 1u)));
    let y0 = u32(clamp(floor(fy), 0.0, f32(params.lh - 1u)));
    let x1 = min(x0 + 1u, params.lw - 1u);
    let y1 = min(y0 + 1u, params.lh - 1u);
    let tx = clamp(fx - f32(x0), 0.0, 1.0);
    let ty = clamp(fy - f32(y0), 0.0, 1.0);

    var lvec: array<f32, 4>;
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        let p00 = latents[(y0 * params.lw + x0) * 4u + c];
        let p10 = latents[(y0 * params.lw + x1) * 4u + c];
        let p01 = latents[(y1 * params.lw + x0) * 4u + c];
        let p11 = latents[(y1 * params.lw + x1) * 4u + c];
        let top = mix(p00, p10, tx);
        let bot = mix(p01, p11, tx);
        lvec[c] = mix(top, bot, ty);
    }

    let base_out = (gid.y * params.out_w + gid.x) * 3u;
    for (var ch: u32 = 0u; ch < 3u; ch = ch + 1u) {
        var acc = rgb_weights[12u + ch];
        for (var c: u32 = 0u; c < 4u; c = c + 1u) {
            acc = acc + rgb_weights[ch * 4u + c] * lvec[c];
        }
        rgb_out[base_out + ch] = clamp(0.5 + 0.5 * tanh(acc), 0.0, 1.0);
    }
}
"#;
