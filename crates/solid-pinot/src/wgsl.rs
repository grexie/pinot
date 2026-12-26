//! Portable WebGPU / WGSL compute shaders for Pinot transformer inference.
//!
//! Designed to execute identically via `solid:gpu/compute@0.1.0` on native `wgpu`
//! (Metal / Vulkan / DX12) and in browsers via WebGPU.
//!
//! The `matvec_q4_0` kernel reads Pinot's packed 20-byte `Q4_0` blocks directly from VRAM
//! (5 x `u32` words per 32 weights: 1 `f32` scale + 4 packed nibble words) so model weights
//! stay 4-bit quantized inside GPU memory during decoding.

/// Fused Q4_0 dequantize + matrix-vector multiplication (`y[row] = dot(dequant(W[row]), x)`).
///
/// Bindings (`@group(0)`):
/// - `binding(0)`: `params` (`vec4<u32>`: `[rows, cols, blocks_per_row, 0]`)
/// - `binding(1)`: `w_q4` (`array<u32>` — 5 u32 words per 32-weight Q4_0 block)
/// - `binding(2)`: `x` (`array<f32>` — length `cols`)
/// - `binding(3)`: `y` (`array<f32>` — length `rows`, read_write)
pub const WGSL_MATVEC_Q4_0: &str = r#"
struct MatVecParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> w_q4: array<u32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn matvec_q4_0(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.rows) {
        return;
    }
    var acc: f32 = 0.0;
    let row_block_base = row * params.blocks_per_row;
    for (var b: u32 = 0u; b < params.blocks_per_row; b = b + 1u) {
        let word_base = (row_block_base + b) * 5u;
        let scale = bitcast<f32>(w_q4[word_base]);
        let col_base = b * 32u;

        for (var w: u32 = 0u; w < 4u; w = w + 1u) {
            let packed = w_q4[word_base + 1u + w];
            for (var byte_i: u32 = 0u; byte_i < 4u; byte_i = byte_i + 1u) {
                let j = w * 4u + byte_i;
                let byte_val = (packed >> (byte_i * 8u)) & 0xFFu;
                let q0 = f32(i32(byte_val & 0x0Fu) - 8);
                let q1 = f32(i32((byte_val >> 4u) & 0x0Fu) - 8);

                let c0 = col_base + j;
                if (c0 < params.cols) {
                    acc = acc + (q0 * scale) * x[c0];
                }
                let c1 = col_base + j + 16u;
                if (c1 < params.cols) {
                    acc = acc + (q1 * scale) * x[c1];
                }
            }
        }
    }
    y[row] = acc;
}
"#;

/// Dense F32 matrix-vector multiplication (`y[row] = dot(W[row], x)`).
pub const WGSL_MATVEC_F32: &str = r#"
struct MatVecParams {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: MatVecParams;
@group(0) @binding(1) var<storage, read> w: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(64)
fn matvec_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.rows) {
        return;
    }
    var acc: f32 = 0.0;
    let base = row * params.cols;
    for (var c: u32 = 0u; c < params.cols; c = c + 1u) {
        acc = acc + w[base + c] * x[c];
    }
    y[row] = acc;
}
"#;

/// RMSNorm compute shader (`out[i] = x[i] * inv_rms * weight[i]`).
pub const WGSL_RMS_NORM: &str = r#"
struct RmsParams {
    dim: u32,
    eps_bits: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: RmsParams;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn rms_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.dim) {
        return;
    }
    var ss: f32 = 0.0;
    for (var i: u32 = 0u; i < params.dim; i = i + 1u) {
        ss = ss + x[i] * x[i];
    }
    let eps = bitcast<f32>(params.eps_bits);
    let inv_rms = inverseSqrt(ss / f32(params.dim) + eps);
    out[idx] = x[idx] * inv_rms * weight[idx];
}
"#;

/// Fused SwiGLU elementwise activation (`out[i] = silu(gate[i]) * up[i]`).
pub const WGSL_SILU_MUL: &str = r#"
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&out)) {
        return;
    }
    let g = gate[i];
    let s = g / (1.0 + exp(-g));
    out[i] = s * up[i];
}
"#;

#[cfg(all(test, feature = "wgpu"))]
mod wgpu_tests {
    use super::*;
    use crate::cellar::{quantize_f32_to_q4_0, Q4_0_BLOCK_SIZE};
    use crate::engine::matvec_q4_0_cpu;
    use solid_gpu::{BufferBinding, BufferUsage, DispatchOp, GpuBackend, GpuBounds, WgpuGpuBackend};

    #[test]
    fn pinot_wgsl_q4_0_matvec_matches_cpu_on_hardware_gpu() {
        let Ok(gpu) = WgpuGpuBackend::try_new(&GpuBounds::default()) else {
            return; // Headless CI without GPU
        };
        let rows = 8usize;
        let cols = 64usize; // 2 Q4_0 blocks per row
        let weights_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.137).sin()) * 0.8)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.29).cos()) * 1.2).collect();

        // Quantize each row independently into packed Q4_0 blocks (exact bottle layout).
        let mut q4_bytes = Vec::new();
        for r in 0..rows {
            q4_bytes.extend_from_slice(&quantize_f32_to_q4_0(
                &weights_f32[r * cols..(r + 1) * cols],
            ));
        }

        let mut y_cpu = vec![0.0_f32; rows];
        matvec_q4_0_cpu(&q4_bytes, rows, cols, &x, &mut y_cpu);

        let params: [u32; 4] = [rows as u32, cols as u32, (cols / Q4_0_BLOCK_SIZE) as u32, 0];
        let params_bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

        let b_params = gpu
            .create_buffer_init(&params_bytes, BufferUsage::Uniform)
            .unwrap();
        let b_w = gpu
            .create_buffer_init(&q4_bytes, BufferUsage::StorageReadOnly)
            .unwrap();
        let b_x = gpu
            .create_buffer_init(&x_bytes, BufferUsage::StorageReadOnly)
            .unwrap();
        let b_y = gpu
            .create_buffer((rows * 4) as u64, BufferUsage::Storage)
            .unwrap();

        let shader = gpu.create_shader_module(WGSL_MATVEC_Q4_0).unwrap();
        let pipe = gpu.create_compute_pipeline(shader, "matvec_q4_0").unwrap();
        gpu.submit_batch(&[DispatchOp {
            pipeline_id: pipe,
            bindings: vec![
                BufferBinding { binding: 0, buffer_id: b_params },
                BufferBinding { binding: 1, buffer_id: b_w },
                BufferBinding { binding: 2, buffer_id: b_x },
                BufferBinding { binding: 3, buffer_id: b_y },
            ],
            workgroups_x: 1,
            workgroups_y: 1,
            workgroups_z: 1,
        }])
        .unwrap();

        let y_raw = gpu.read_buffer(b_y, 0, (rows * 4) as u64).unwrap();
        let y_gpu: Vec<f32> = y_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        for (r, (&c, &g)) in y_cpu.iter().zip(y_gpu.iter()).enumerate() {
            assert!(
                (c - g).abs() < 1e-4,
                "row {r} mismatch between CPU Q4_0 and Metal WGSL Q4_0: cpu={c}, gpu={g}"
            );
        }
    }
}
