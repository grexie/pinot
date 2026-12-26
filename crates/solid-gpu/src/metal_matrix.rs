//! Reusable Native Apple Metal Hardware Matrix Compute Capability (`simdgroup_matrix`).
//!
//! Provides Apple Silicon `simdgroup_multiply_accumulate` (`8x8` FP16->FP32 and FP32->FP32
//! hardware matrix coprocessor) kernels as a shared Solid compute capability consumed by:
//! - **Pinot** (`solid-pinot`): batched speculative verification (`B = 2..8`) & prefill (`B = 2..32`)
//! - **Pinot Sommelier** (`solid-pinot::sommelier_gpu`): batched slab-indexed MoE expert GEMM
//! - **Pinot Firewater** (`solid-firewater`): shared KV-prefix + batched proposition scoring
//! - **Absinthe** (`solid-absinthe`): Rectified-Flow DiT linear/MLP/AdaLN batch projections
//!
//! Zero-copy `wgpu` interop: attaches directly to any `wgpu::Device` on Apple platforms via
//! `wgpu::hal::api::Metal` (`raw_device()`, `Buffer::raw_handle()`, `CommandEncoder::raw_command_buffer()`),
//! operating on existing GPU-resident `wgpu::Buffer` weights with **zero weight duplication** and
//! **zero extra unified RAM**. Also supports standalone `MTLCreateSystemDefaultDevice()` execution
//! for host crates (such as Absinthe) that invoke matrix ops directly on CPU slices over Apple
//! Silicon shared unified memory (`MTLResourceStorageModeShared`).

#[cfg(target_vendor = "apple")]
mod imp {
    use objc2::rc::{autoreleasepool, Retained};
    use objc2::runtime::ProtocolObject;
    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
        MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
    };
    use std::ptr::NonNull;
    use std::sync::{Arc, OnceLock};

    /// Unified Apple Metal Shading Language (MSL 2.3+) hardware `simdgroup_matrix` + transformer/DiT library.
    ///
    /// - `solid_matmul_*_sgmm8`: `32 rows x 8 tokens x 32 cols` (`4` SIMDgroups, `3.2 KiB` SRAM,
    ///   optimized for speculative decoding verification `B = 2..8` -> `~1.15-1.35x` of `B=1`!).
    /// - `solid_matmul_*_sgmm32`: `32 rows x 32 tokens x 32 cols` (`4` SIMDgroups, `5.1 KiB` SRAM,
    ///   32x weight reuse + 32x activation reuse for prefill, Firewater, and Absinthe DiT!).
    /// - `solid_matmul_q4_0_slab_sgmm8`: slab-indexed MoE expert GEMM with per-token router weights
    ///   for Live Speculative Sommelier (`B = 1..8`).
    const SOLID_METAL_MATRIX_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MatmulParams {
    uint rows;
    uint cols;
    uint batch_size;
    uint out_offset;
    uint total_rows;
    uint add_residual;
    uint block_offset; // For slab-indexed MoE experts (0 for dense matrices)
    uint _pad;
};

struct EmbedBatchParams {
    uint dim;
    uint stride_per_row; // blocks_per_row (Q4) | words_per_row (F16) | dim (F32)
    uint chunk_row_start;
    uint chunk_rows;
    uint batch_size;
    uint _p1;
    uint _p2;
    uint _p3;
};

struct NormBatchParams {
    uint dim;
    uint eps_bits;
    uint batch_size;
    uint in_stride;
    uint out_stride;
    uint out_row_offset;
    uint _p2;
    uint _p3;
};

struct BiasBatchParams {
    uint len;
    uint batch_size;
};

struct HeadNormBatchParams {
    uint n_heads;
    uint head_dim;
    uint eps_bits;
    uint batch_size;
};

struct RopeBatchParams {
    uint base_pos;
    uint batch_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint theta_bits;
    uint half_split;
    uint rotary_dim; // 0 = full head_dim (backward-compatible); < head_dim = partial RoPE (Qwen3-Next)
};

struct AttnBatchParams {
    uint base_pos;
    uint batch_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint max_seq_len;
    uint prefix_len; // For Firewater shared prefix (0 for standard causal Pinot)
    uint _p7;
};

struct SiluBatchParams {
    uint len;
    uint batch_size;
};

struct ArgmaxBatchParams {
    uint vocab_size;
    uint batch_size;
};

struct AdalnParams {
    uint n_tokens;
    uint dim;
};

struct MoeGateUp1TokParams {
    uint rows;              // moe_intermediate_size (hd)
    uint cols;              // dim (d)
    uint gate_block_offset; // u32 offset in AoS slab pool
    uint up_block_offset;   // u32 offset in AoS slab pool
    uint tok_idx;           // active token row in x [0..batch-1]
    uint _p5;
    uint _p6;
    uint _p7;
};

struct MoeGateUpBatchParams {
    uint rows;              // moe_intermediate_size (hd)
    uint cols;              // dim (d)
    uint batch_size;        // B (2..=24)
    uint gate_block_offset; // u32 offset in AoS slab pool
    uint up_block_offset;   // u32 offset in AoS slab pool
    uint _p5;
    uint _p6;
    uint _p7;
};

struct MegaMoeParams {
    uint rows;       // hd (gate_up) or d (down)
    uint cols;       // d (gate_up) or hd (down)
    uint batch_size; // B (1..=8)
    uint n_experts;  // count of entries in descs (1..=32)
};

struct MegaExpertDesc {
    uint chunk_idx;  // 0..7 = persistent pool chunk, >=8 = scratch pool
    uint tier;       // 0 = Q4_0, 1 = Q3_G64, 2 = Q2_G64
    uint gate_off;   // u32 word offset
    uint up_off;     // u32 word offset
    uint down_off;   // u32 word offset
    uint slot_idx;   // slot index in mega_gate_buf (0..31)
    uint sole_tok;   // active token index (1tok)
    uint scale_bits; // f32 router weight bits (1tok)
};

// Sommelier v9 Progressive Bit-Plane 4-Bit (`PBP4_G64`) Mega-Batch Descriptors
struct Pbp4MegaParams {
    uint rows;          // output rows (hd for gate/up, d for down)
    uint cols;          // input cols (d for gate/up, hd for down)
    uint batch_size;    // B (1..=8)
    uint n_experts;     // 1..=32
    uint gamma_q2_bits; // f32 bits for Level 2 affine shrinkage (e.g. 0.90)
    uint gamma_q3_bits; // f32 bits for Level 3 affine shrinkage (e.g. 0.96)
    uint _p6;
    uint _p7;
};

struct Pbp4MegaExpertDesc {
    uint p2_chunk;    // 0..3 = pool_p2 chunk, >=4 = p2 scratch
    uint p3_chunk;    // 0..1 = pool_p3 chunk, >=2 = p3 scratch
    uint p4_chunk;    // 0..1 = pool_p4 chunk, >=2 = p4 scratch
    uint level;       // 2 = P2 (2.50bpp), 3 = P2+P3 (3.50bpp), 4 = P2+P3+P4 (4.50bpp)
    uint p2_gate_off; // u32 word offset in p2 chunk
    uint p2_up_off;
    uint p2_down_off;
    uint p3_gate_off; // u32 word offset in p3 chunk
    uint p3_up_off;
    uint p3_down_off;
    uint p4_gate_off; // u32 word offset in p4 chunk
    uint p4_up_off;
    uint p4_down_off;
    uint slot_idx;    // slot index in mega_gate_buf (0..31)
    uint sole_tok;    // active token index (1tok)
    uint scale_bits;  // f32 router weight bits (1tok)
};

inline device const uint* select_pbp4_p2(
    uint ci,
    device const uint* c0, device const uint* c1, device const uint* c2, device const uint* c3,
    device const uint* scr
) {
    switch (ci) {
        case 0u: return c0;
        case 1u: return c1;
        case 2u: return c2;
        case 3u: return c3;
        default: return scr;
    }
}

inline device const uint* select_pbp4_delta(
    uint ci,
    device const uint* c0, device const uint* c1,
    device const uint* scr
) {
    switch (ci) {
        case 0u: return c0;
        case 1u: return c1;
        default: return scr;
    }
}

inline device const uint* select_mega_chunk(
    uint ci,
    device const uint* c0, device const uint* c1, device const uint* c2, device const uint* c3,
    device const uint* c4, device const uint* c5, device const uint* c6, device const uint* c7,
    device const uint* c_scr
) {
    switch (ci) {
        case 0u: return c0;
        case 1u: return c1;
        case 2u: return c2;
        case 3u: return c3;
        case 4u: return c4;
        case 5u: return c5;
        case 6u: return c6;
        case 7u: return c7;
        default: return c_scr;
    }
}

struct SlabMv1TokParams {
    uint rows;         // output rows (d)
    uint cols;         // input cols (hd)
    uint block_offset; // block offset in AoS Q4_0 slab pool
    uint tok_idx;      // destination token row in out_y [0..batch-1]
    uint scale_bits;   // f32 router weight bits
    uint add_residual; // 1 = += residual, 0 = overwrite
    uint _p6;
    uint _p7;
};

struct DeltaConvParams {
    uint conv_dim;
    uint k_conv;
    uint tok_idx;
    uint _p3;
};

struct DeltaStepParams {
    uint nk;
    uint nv;
    uint dk;
    uint dv;
    uint tok_idx;
    uint eps_bits;
    uint _p6;
    uint _p7;
};

inline float dot_q4_word_f4(uint p, float4 xlo, float4 xhi) {
    float4 qlo = float4(
        float((p)       & 0xFu) - 8.0f,
        float((p >> 8)  & 0xFu) - 8.0f,
        float((p >> 16) & 0xFu) - 8.0f,
        float((p >> 24) & 0xFu) - 8.0f
    );
    float4 qhi = float4(
        float((p >> 4)  & 0xFu) - 8.0f,
        float((p >> 12) & 0xFu) - 8.0f,
        float((p >> 20) & 0xFu) - 8.0f,
        float((p >> 28) & 0xFu) - 8.0f
    );
    return dot(qlo, xlo) + dot(qhi, xhi);
}

inline float dot_q2_word_f4(uint p, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 q0 = float4(
        float((p)       & 3u),
        float((p >> 2u) & 3u),
        float((p >> 4u) & 3u),
        float((p >> 6u) & 3u)
    );
    float4 q1 = float4(
        float((p >> 8u)  & 3u),
        float((p >> 10u) & 3u),
        float((p >> 12u) & 3u),
        float((p >> 14u) & 3u)
    );
    float4 q2 = float4(
        float((p >> 16u) & 3u),
        float((p >> 18u) & 3u),
        float((p >> 20u) & 3u),
        float((p >> 22u) & 3u)
    );
    float4 q3 = float4(
        float((p >> 24u) & 3u),
        float((p >> 26u) & 3u),
        float((p >> 28u) & 3u),
        float((p >> 30u) & 3u)
    );
    return (dot(q0, x0) + dot(q1, x1)) + (dot(q2, x2) + dot(q3, x3));
}

inline float dot_1bit_word_f4(uint hi16, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 hs =
        select(float4(0.0f), x0, bool4((hi16 & 1u) != 0u, (hi16 & 2u) != 0u, (hi16 & 4u) != 0u, (hi16 & 8u) != 0u)) +
        select(float4(0.0f), x1, bool4((hi16 & 16u) != 0u, (hi16 & 32u) != 0u, (hi16 & 64u) != 0u, (hi16 & 128u) != 0u)) +
        select(float4(0.0f), x2, bool4((hi16 & 256u) != 0u, (hi16 & 512u) != 0u, (hi16 & 1024u) != 0u, (hi16 & 2048u) != 0u)) +
        select(float4(0.0f), x3, bool4((hi16 & 4096u) != 0u, (hi16 & 8192u) != 0u, (hi16 & 16384u) != 0u, (hi16 & 32768u) != 0u));
    return (hs.x + hs.y) + (hs.z + hs.w);
}

inline float dot_q3_word_f4(uint lo, uint hi16, float4 x0, float4 x1, float4 x2, float4 x3) {
    float lo_dot = dot_q2_word_f4(lo, x0, x1, x2, x3);
    return fma(4.0f, dot_1bit_word_f4(hi16, x0, x1, x2, x3), lo_dot);
}

constant uint SW_STRIDE_H = 40u; // 32 + 8 half padding -> bank-conflict-free on Apple GPU
constant uint SX_STRIDE_H = 40u;
constant uint SW_STRIDE_F = 36u; // 32 + 4 float padding -> bank-conflict-free
constant uint SX_STRIDE_F = 36u;

inline half clamp_half(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}

// ===========================================================================
// 1. Q4_0 SoA Hardware simdgroup_matrix GEMM (32x8x32 and 32x32x32)
// ===========================================================================

kernel void solid_matmul_q4_0_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uint*     qs_u32    [[buffer(1)]],
    device const float*    scales    [[buffer(2)]],
    device const float*    x         [[buffer(3)]],
    device float*          out_y     [[buffer(4)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 5u;
    const uint r_load = lid >> 2u;   // 0..31 (32 rows)
    const uint w_load = lid & 3u;    // 0..3  (4 uint32 words per Q4_0 block)
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;   // 0..7  (8 tokens)
    const uint c_pair = lid & 15u;   // 0..15 (16 float2 pairs = 32 cols)
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup half sw[32u * SW_STRIDE_H];
    threadgroup half sx[8u * SX_STRIDE_H];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        // Cooperative load X tile [8 toks x 32 cols] -> FP16 (2x SRAM occupancy + 2x AMX rate!)
        {
            uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
            if (t_valid) {
                uint xi = x_tok_base + (blk << 5u) + (c_pair << 1u);
                sx[dst]      = clamp_half(x[xi]);
                sx[dst + 1u] = clamp_half(x[xi + 1u]);
            } else {
                sx[dst]      = half(0.0h);
                sx[dst + 1u] = half(0.0h);
            }
        }
        // Cooperative dequant W tile [32 rows x 32 cols] -> FP16 (exact FP32 accumulation in mc!)
        {
            uint dst = r_load * SW_STRIDE_H + (w_load << 2u);
            if (r_valid) {
                uint bi = cfg.block_offset + row_blk_base + blk;
                uint p = qs_u32[(bi << 2u) + w_load];
                half sc = half(scales[bi]);
                sw[dst + 0u]  = (half((p)       & 0xFu) - 8.0h) * sc;
                sw[dst + 1u]  = (half((p >> 8)  & 0xFu) - 8.0h) * sc;
                sw[dst + 2u]  = (half((p >> 16) & 0xFu) - 8.0h) * sc;
                sw[dst + 3u]  = (half((p >> 24) & 0xFu) - 8.0h) * sc;
                sw[dst + 16u] = (half((p >> 4)  & 0xFu) - 8.0h) * sc;
                sw[dst + 17u] = (half((p >> 12) & 0xFu) - 8.0h) * sc;
                sw[dst + 18u] = (half((p >> 20) & 0xFu) - 8.0h) * sc;
                sw[dst + 19u] = (half((p >> 28) & 0xFu) - 8.0h) * sc;
            } else {
                sw[dst + 0u]  = 0.0h; sw[dst + 1u]  = 0.0h;
                sw[dst + 2u]  = 0.0h; sw[dst + 3u]  = 0.0h;
                sw[dst + 16u] = 0.0h; sw[dst + 17u] = 0.0h;
                sw[dst + 18u] = 0.0h; sw[dst + 19u] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_H;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma, mb;
            simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
            simdgroup_load(mb, &sx[kk], SX_STRIDE_H, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 128 threads cooperatively store 32x8 = 256 outputs (2 elements/thread)
    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            uint idx = t * cfg.total_rows + cfg.out_offset + r;
            if (cfg.add_residual != 0u) {
                out_y[idx] += sc_out[i];
            } else {
                out_y[idx] = sc_out[i];
            }
        }
    }
}

kernel void solid_matmul_q4_0_sgmm32(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uint*     qs_u32    [[buffer(1)]],
    device const float*    scales    [[buffer(2)]],
    device const float*    x         [[buffer(3)]],
    device float*          out_y     [[buffer(4)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 32u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 5u;
    const uint r_load = lid >> 2u;   // 0..31
    const uint w_load = lid & 3u;    // 0..3
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    // 128 threads load 32 toks x 32 cols = 1024 floats (8 floats = 2x float4 per thread)
    const uint tx_load = lid >> 2u;   // 0..31 tokens
    const uint xc_grp  = (lid & 3u) * 8u; // 0, 8, 16, 24
    const uint gtok_x  = t0 + tx_load;
    const bool tx_valid = gtok_x < cfg.batch_size;
    const uint x_tok_base = (tx_valid ? gtok_x : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[32u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 32u];

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        {
            uint dst = tx_load * SX_STRIDE_F + xc_grp;
            if (tx_valid) {
                uint xi = x_tok_base + (blk << 5u) + xc_grp;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    sx[dst + j] = x[xi + j];
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    sx[dst + j] = 0.0f;
                }
            }
        }
        {
            uint dst = r_load * SW_STRIDE_F + (w_load << 2u);
            if (r_valid) {
                uint bi = cfg.block_offset + row_blk_base + blk;
                uint p = qs_u32[(bi << 2u) + w_load];
                float sc = scales[bi];
                sw[dst + 0u]  = (float((p)       & 0xFu) - 8.0f) * sc;
                sw[dst + 1u]  = (float((p >> 8)  & 0xFu) - 8.0f) * sc;
                sw[dst + 2u]  = (float((p >> 16) & 0xFu) - 8.0f) * sc;
                sw[dst + 3u]  = (float((p >> 24) & 0xFu) - 8.0f) * sc;
                sw[dst + 16u] = (float((p >> 4)  & 0xFu) - 8.0f) * sc;
                sw[dst + 17u] = (float((p >> 12) & 0xFu) - 8.0f) * sc;
                sw[dst + 18u] = (float((p >> 20) & 0xFu) - 8.0f) * sc;
                sw[dst + 19u] = (float((p >> 28) & 0xFu) - 8.0f) * sc;
            } else {
                sw[dst + 0u]  = 0.0f; sw[dst + 1u]  = 0.0f;
                sw[dst + 2u]  = 0.0f; sw[dst + 3u]  = 0.0f;
                sw[dst + 16u] = 0.0f; sw[dst + 17u] = 0.0f;
                sw[dst + 18u] = 0.0f; sw[dst + 19u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb0, mb1, mb2, mb3;
            simdgroup_load(ma,  &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(mb0, &sx[0u  * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_load(mb1, &sx[8u  * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_load(mb2, &sx[16u * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_load(mb3, &sx[24u * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
            simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
            simdgroup_multiply_accumulate(mc2, ma, mb2, mc2);
            simdgroup_multiply_accumulate(mc3, ma, mb3, mc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_out_base = (sg_id * 8u) * 32u;
    simdgroup_store(mc0, &sc_out[sg_out_base + 0u],  32u, ulong2(0, 0), false);
    simdgroup_store(mc1, &sc_out[sg_out_base + 8u],  32u, ulong2(0, 0), false);
    simdgroup_store(mc2, &sc_out[sg_out_base + 16u], 32u, ulong2(0, 0), false);
    simdgroup_store(mc3, &sc_out[sg_out_base + 24u], 32u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 1024u; i += 128u) {
        uint lr = i >> 5u;
        uint lt = i & 31u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            uint idx = t * cfg.total_rows + cfg.out_offset + r;
            if (cfg.add_residual != 0u) {
                out_y[idx] += sc_out[i];
            } else {
                out_y[idx] = sc_out[i];
            }
        }
    }
}

// ===========================================================================
// 1B. Fast B=1 Q4_0 SoA Matvec (SIMD-reduction, full Apple M2 bandwidth!)
// ===========================================================================

kernel void solid_matvec_q4_0_soa(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uint4*    qs_u4     [[buffer(1)]],
    device const float*    scales    [[buffer(2)]],
    device const float4*   x_f4      [[buffer(3)]],
    device float*          out_y     [[buffer(4)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]]
) {
    const uint row_in_wg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint row = wg_id.x * 8u + row_in_wg;
    const uint bpr = cfg.cols >> 5u;
    float acc = 0.0f;
    if (row < cfg.rows) {
        const uint row_base = cfg.block_offset + row * bpr;
        for (uint b = lane; b < bpr; b += 16u) {
            uint bi = row_base + b;
            uint4 q4 = qs_u4[bi];
            float sc = scales[bi];
            uint xb4 = b << 3u;
            float bacc =
                dot_q4_word_f4(q4.x, x_f4[xb4],      x_f4[xb4 + 4u]) +
                dot_q4_word_f4(q4.y, x_f4[xb4 + 1u], x_f4[xb4 + 5u]) +
                dot_q4_word_f4(q4.z, x_f4[xb4 + 2u], x_f4[xb4 + 6u]) +
                dot_q4_word_f4(q4.w, x_f4[xb4 + 3u], x_f4[xb4 + 7u]);
            acc += bacc * sc;
        }
    }
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        uint idx = cfg.out_offset + row;
        if (cfg.add_residual != 0u) {
            out_y[idx] += acc;
        } else {
            out_y[idx] = acc;
        }
    }
}

// ===========================================================================
// 2. Q4_0 Slab-Indexed MoE Expert GEMM (SoA + Zero-Copy Unified-Memory AoS!)
// ===========================================================================

// Fused 1-token AoS Q4_0 MoE Gate + Up + SiLU*Up (reads x ONCE, reads raw 20B/block MTLBuffer!)
kernel void solid_moe_gate_up_silu_aos_1tok(
    constant MoeGateUp1TokParams& cfg [[buffer(0)]],
    device const uint*     slab_u32   [[buffer(1)]],
    device const float4*   x_f4       [[buffer(2)]],
    device float*          out_h      [[buffer(3)]],
    uint3 wg_id                       [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]]
) {
    const uint row_in_wg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint row = wg_id.x * 8u + row_in_wg;
    const uint bpr = cfg.cols >> 5u;
    const uint x_tok_f4 = (cfg.tok_idx * cfg.cols) >> 2u;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (row < cfg.rows) {
        const uint g_row_u32 = cfg.gate_block_offset + row * bpr * 5u;
        const uint u_row_u32 = cfg.up_block_offset + row * bpr * 5u;
        for (uint b = lane; b < bpr; b += 16u) {
            uint xb4 = x_tok_f4 + (b << 3u);
            float4 x0 = x_f4[xb4];      float4 x4 = x_f4[xb4 + 4u];
            float4 x1 = x_f4[xb4 + 1u]; float4 x5 = x_f4[xb4 + 5u];
            float4 x2 = x_f4[xb4 + 2u]; float4 x6 = x_f4[xb4 + 6u];
            float4 x3 = x_f4[xb4 + 3u]; float4 x7 = x_f4[xb4 + 7u];

            uint gb5 = g_row_u32 + b * 5u;
            float gsc = as_type<float>(slab_u32[gb5]);
            float gbacc =
                dot_q4_word_f4(slab_u32[gb5 + 1u], x0, x4) +
                dot_q4_word_f4(slab_u32[gb5 + 2u], x1, x5) +
                dot_q4_word_f4(slab_u32[gb5 + 3u], x2, x6) +
                dot_q4_word_f4(slab_u32[gb5 + 4u], x3, x7);
            g_acc += gbacc * gsc;

            uint ub5 = u_row_u32 + b * 5u;
            float usc = as_type<float>(slab_u32[ub5]);
            float ubacc =
                dot_q4_word_f4(slab_u32[ub5 + 1u], x0, x4) +
                dot_q4_word_f4(slab_u32[ub5 + 2u], x1, x5) +
                dot_q4_word_f4(slab_u32[ub5 + 3u], x2, x6) +
                dot_q4_word_f4(slab_u32[ub5 + 4u], x3, x7);
            u_acc += ubacc * usc;
        }
    }
    g_acc += simd_shuffle_xor(g_acc, 8u);
    g_acc += simd_shuffle_xor(g_acc, 4u);
    g_acc += simd_shuffle_xor(g_acc, 2u);
    g_acc += simd_shuffle_xor(g_acc, 1u);
    u_acc += simd_shuffle_xor(u_acc, 8u);
    u_acc += simd_shuffle_xor(u_acc, 4u);
    u_acc += simd_shuffle_xor(u_acc, 2u);
    u_acc += simd_shuffle_xor(u_acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        out_h[row] = (g_acc / (1.0f + exp(-g_acc))) * u_acc;
    }
}

// Fast 1-token AoS Q4_0 MoE Down Projection with router-weight scale + residual add
kernel void solid_matvec_q4_0_aos_slab(
    constant SlabMv1TokParams& cfg [[buffer(0)]],
    device const uint*     slab_u32 [[buffer(1)]],
    device const float4*   x_f4     [[buffer(2)]],
    device float*          out_y    [[buffer(3)]],
    uint3 wg_id                     [[threadgroup_position_in_grid]],
    uint  lid                       [[thread_index_in_threadgroup]]
) {
    const uint row_in_wg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint row = wg_id.x * 8u + row_in_wg;
    const uint bpr = cfg.cols >> 5u;
    float acc = 0.0f;
    if (row < cfg.rows) {
        const uint row_u32 = cfg.block_offset + row * bpr * 5u;
        for (uint b = lane; b < bpr; b += 16u) {
            uint b5 = row_u32 + b * 5u;
            float sc = as_type<float>(slab_u32[b5]);
            uint xb4 = b << 3u;
            float bacc =
                dot_q4_word_f4(slab_u32[b5 + 1u], x_f4[xb4],      x_f4[xb4 + 4u]) +
                dot_q4_word_f4(slab_u32[b5 + 2u], x_f4[xb4 + 1u], x_f4[xb4 + 5u]) +
                dot_q4_word_f4(slab_u32[b5 + 3u], x_f4[xb4 + 2u], x_f4[xb4 + 6u]) +
                dot_q4_word_f4(slab_u32[b5 + 4u], x_f4[xb4 + 3u], x_f4[xb4 + 7u]);
            acc += bacc * sc;
        }
    }
    acc += simd_shuffle_xor(acc, 8u);
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        float scaled = acc * as_type<float>(cfg.scale_bits);
        uint idx = cfg.tok_idx * cfg.rows + row;
        if (cfg.add_residual != 0u) {
            out_y[idx] += scaled;
        } else {
            out_y[idx] = scaled;
        }
    }
}

// Batched AoS Q4_0 Hardware simdgroup_matrix GEMM directly on raw 20B/block MTLBuffer slabs!
kernel void solid_matmul_q4_0_aos_slab_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uint*     slab_u32  [[buffer(1)]],
    device const float*    x         [[buffer(2)]],
    device float*          out_y     [[buffer(3)]],
    constant float*        tok_w     [[buffer(4)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 5u;
    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        {
            uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
            if (t_valid) {
                uint xi = x_tok_base + (blk << 5u) + (c_pair << 1u);
                sx[dst]      = x[xi];
                sx[dst + 1u] = x[xi + 1u];
            } else {
                sx[dst]      = 0.0f;
                sx[dst + 1u] = 0.0f;
            }
        }
        {
            uint dst = r_load * SW_STRIDE_F + (w_load << 2u);
            if (r_valid) {
                uint b5 = cfg.block_offset + (row_blk_base + blk) * 5u;
                float sc = as_type<float>(slab_u32[b5]);
                uint p = slab_u32[b5 + 1u + w_load];
                sw[dst + 0u]  = (float((p)       & 0xFu) - 8.0f) * sc;
                sw[dst + 1u]  = (float((p >> 8)  & 0xFu) - 8.0f) * sc;
                sw[dst + 2u]  = (float((p >> 16) & 0xFu) - 8.0f) * sc;
                sw[dst + 3u]  = (float((p >> 24) & 0xFu) - 8.0f) * sc;
                sw[dst + 16u] = (float((p >> 4)  & 0xFu) - 8.0f) * sc;
                sw[dst + 17u] = (float((p >> 12) & 0xFu) - 8.0f) * sc;
                sw[dst + 18u] = (float((p >> 20) & 0xFu) - 8.0f) * sc;
                sw[dst + 19u] = (float((p >> 28) & 0xFu) - 8.0f) * sc;
            } else {
                sw[dst + 0u]  = 0.0f; sw[dst + 1u]  = 0.0f;
                sw[dst + 2u]  = 0.0f; sw[dst + 3u]  = 0.0f;
                sw[dst + 16u] = 0.0f; sw[dst + 17u] = 0.0f;
                sw[dst + 18u] = 0.0f; sw[dst + 19u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(mb, &sx[kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            float rw = tok_w[t];
            if (rw != 0.0f) {
                uint idx = t * cfg.total_rows + cfg.out_offset + r;
                if (cfg.add_residual != 0u) {
                    out_y[idx] += sc_out[i] * rw;
                } else {
                    out_y[idx] = sc_out[i] * rw;
                }
            }
        }
    }
}

// Fused Batched AoS Q4_0 MoE Gate + Up + SiLU*Up (reads x ONCE, halves barriers & kernel launches!)
kernel void solid_moe_gate_up_silu_q4_sgmm8(
    constant MoeGateUpBatchParams& cfg [[buffer(0)]],
    device const uint*     slab_u32    [[buffer(1)]],
    device const float*    x           [[buffer(2)]],
    device float*          out_h       [[buffer(3)]],
    uint3 wg_id                        [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 5u;
    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw_g[32u * SW_STRIDE_F];
    threadgroup float sw_u[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];

    simdgroup_float8x8 mc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        {
            uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
            if (t_valid) {
                uint xi = x_tok_base + (blk << 5u) + (c_pair << 1u);
                sx[dst]      = x[xi];
                sx[dst + 1u] = x[xi + 1u];
            } else {
                sx[dst]      = 0.0f;
                sx[dst + 1u] = 0.0f;
            }
        }
        {
            uint dst = r_load * SW_STRIDE_F + (w_load << 2u);
            if (r_valid) {
                uint gb5 = cfg.gate_block_offset + (row_blk_base + blk) * 5u;
                float gsc = as_type<float>(slab_u32[gb5]);
                uint gp = slab_u32[gb5 + 1u + w_load];
                sw_g[dst + 0u]  = (float((gp)       & 0xFu) - 8.0f) * gsc;
                sw_g[dst + 1u]  = (float((gp >> 8)  & 0xFu) - 8.0f) * gsc;
                sw_g[dst + 2u]  = (float((gp >> 16) & 0xFu) - 8.0f) * gsc;
                sw_g[dst + 3u]  = (float((gp >> 24) & 0xFu) - 8.0f) * gsc;
                sw_g[dst + 16u] = (float((gp >> 4)  & 0xFu) - 8.0f) * gsc;
                sw_g[dst + 17u] = (float((gp >> 12) & 0xFu) - 8.0f) * gsc;
                sw_g[dst + 18u] = (float((gp >> 20) & 0xFu) - 8.0f) * gsc;
                sw_g[dst + 19u] = (float((gp >> 28) & 0xFu) - 8.0f) * gsc;

                uint ub5 = cfg.up_block_offset + (row_blk_base + blk) * 5u;
                float usc = as_type<float>(slab_u32[ub5]);
                uint up = slab_u32[ub5 + 1u + w_load];
                sw_u[dst + 0u]  = (float((up)       & 0xFu) - 8.0f) * usc;
                sw_u[dst + 1u]  = (float((up >> 8)  & 0xFu) - 8.0f) * usc;
                sw_u[dst + 2u]  = (float((up >> 16) & 0xFu) - 8.0f) * usc;
                sw_u[dst + 3u]  = (float((up >> 24) & 0xFu) - 8.0f) * usc;
                sw_u[dst + 16u] = (float((up >> 4)  & 0xFu) - 8.0f) * usc;
                sw_u[dst + 17u] = (float((up >> 12) & 0xFu) - 8.0f) * usc;
                sw_u[dst + 18u] = (float((up >> 20) & 0xFu) - 8.0f) * usc;
                sw_u[dst + 19u] = (float((up >> 28) & 0xFu) - 8.0f) * usc;
            } else {
                sw_g[dst + 0u]  = 0.0f; sw_g[dst + 1u]  = 0.0f;
                sw_g[dst + 2u]  = 0.0f; sw_g[dst + 3u]  = 0.0f;
                sw_g[dst + 16u] = 0.0f; sw_g[dst + 17u] = 0.0f;
                sw_g[dst + 18u] = 0.0f; sw_g[dst + 19u] = 0.0f;
                sw_u[dst + 0u]  = 0.0f; sw_u[dst + 1u]  = 0.0f;
                sw_u[dst + 2u]  = 0.0f; sw_u[dst + 3u]  = 0.0f;
                sw_u[dst + 16u] = 0.0f; sw_u[dst + 17u] = 0.0f;
                sw_u[dst + 18u] = 0.0f; sw_u[dst + 19u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma_g, ma_u, mb;
            simdgroup_load(mb,   &sx[kk],               SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_load(ma_g, &sw_g[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(ma_u, &sw_u[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(mc_g, ma_g, mb, mc_g);
            simdgroup_multiply_accumulate(mc_u, ma_u, mb, mc_u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc_g, &sw_g[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    simdgroup_store(mc_u, &sw_u[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            float gv = sw_g[i];
            float uv = sw_u[i];
            out_h[t * cfg.rows + r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// ===========================================================================
// 2B. Asymmetric Q2_G64 (64 weights / 20 bytes = 2.50 bpp) AoS Slab Kernels
// ===========================================================================

// Fused 1-token AoS Q2_G64 MoE Gate + Up + SiLU*Up (reads x ONCE, exact algebraic xsum factorization!)
kernel void solid_moe_gate_up_silu_q2_1tok(
    constant MoeGateUp1TokParams& cfg [[buffer(0)]],
    device const uint*     slab_u32   [[buffer(1)]],
    device const float4*   x_f4       [[buffer(2)]],
    device float*          out_h      [[buffer(3)]],
    uint3 wg_id                       [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]]
) {
    const uint row_in_wg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint row = wg_id.x * 8u + row_in_wg;
    const uint bpr = cfg.cols >> 6u;
    const uint x_tok_f4 = (cfg.tok_idx * cfg.cols) >> 2u;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (row < cfg.rows) {
        const uint g_row_u32 = cfg.gate_block_offset + row * bpr * 5u;
        const uint u_row_u32 = cfg.up_block_offset + row * bpr * 5u;
        for (uint b = lane; b < bpr; b += 16u) {
            uint xb4 = x_tok_f4 + (b << 4u);
            uint gb5 = g_row_u32 + b * 5u;
            uint ub5 = u_row_u32 + b * 5u;
            half2 gsm = as_type<half2>(slab_u32[gb5]);
            half2 usm = as_type<half2>(slab_u32[ub5]);
            float g_qdot = 0.0f;
            float u_qdot = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint base = xb4 + (w << 2u);
                float4 x0 = x_f4[base];
                float4 x1 = x_f4[base + 1u];
                float4 x2 = x_f4[base + 2u];
                float4 x3 = x_f4[base + 3u];
                float4 xs = (x0 + x1) + (x2 + x3);
                xsum += (xs.x + xs.y) + (xs.z + xs.w);
                g_qdot += dot_q2_word_f4(slab_u32[gb5 + 1u + w], x0, x1, x2, x3);
                u_qdot += dot_q2_word_f4(slab_u32[ub5 + 1u + w], x0, x1, x2, x3);
            }
            g_acc += g_qdot * float(gsm.x) + xsum * float(gsm.y);
            u_acc += u_qdot * float(usm.x) + xsum * float(usm.y);
        }
    }
    g_acc += simd_shuffle_xor(g_acc, 8u);
    g_acc += simd_shuffle_xor(g_acc, 4u);
    g_acc += simd_shuffle_xor(g_acc, 2u);
    g_acc += simd_shuffle_xor(g_acc, 1u);
    u_acc += simd_shuffle_xor(u_acc, 8u);
    u_acc += simd_shuffle_xor(u_acc, 4u);
    u_acc += simd_shuffle_xor(u_acc, 2u);
    u_acc += simd_shuffle_xor(u_acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        out_h[row] = (g_acc / (1.0f + exp(-g_acc))) * u_acc;
    }
}

// Fast 1-token AoS Q2_G64 MoE Down Projection (16 rows x 8 lanes = 100% SIMD util on bpr=8!)
kernel void solid_matvec_q2_0_aos_slab(
    constant SlabMv1TokParams& cfg [[buffer(0)]],
    device const uint*     slab_u32 [[buffer(1)]],
    device const float4*   x_f4     [[buffer(2)]],
    device float*          out_y    [[buffer(3)]],
    uint3 wg_id                     [[threadgroup_position_in_grid]],
    uint  lid                       [[thread_index_in_threadgroup]]
) {
    const uint row_in_wg = lid >> 3u;
    const uint lane = lid & 7u;
    const uint row = wg_id.x * 16u + row_in_wg;
    const uint bpr = cfg.cols >> 6u;
    float acc = 0.0f;
    if (row < cfg.rows) {
        const uint row_u32 = cfg.block_offset + row * bpr * 5u;
        for (uint b = lane; b < bpr; b += 8u) {
            uint b5 = row_u32 + b * 5u;
            half2 sm = as_type<half2>(slab_u32[b5]);
            uint xb4 = b << 4u;
            float qdot = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint base = xb4 + (w << 2u);
                float4 x0 = x_f4[base];
                float4 x1 = x_f4[base + 1u];
                float4 x2 = x_f4[base + 2u];
                float4 x3 = x_f4[base + 3u];
                float4 xs = (x0 + x1) + (x2 + x3);
                xsum += (xs.x + xs.y) + (xs.z + xs.w);
                qdot += dot_q2_word_f4(slab_u32[b5 + 1u + w], x0, x1, x2, x3);
            }
            acc += qdot * float(sm.x) + xsum * float(sm.y);
        }
    }
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        float scaled = acc * as_type<float>(cfg.scale_bits);
        uint idx = cfg.tok_idx * cfg.rows + row;
        if (cfg.add_residual != 0u) {
            out_y[idx] += scaled;
        } else {
            out_y[idx] = scaled;
        }
    }
}

// Batched AoS Q2_G64 Hardware simdgroup_matrix GEMM directly on raw 20B/64-wt MTLBuffer slabs!
kernel void solid_matmul_q2_0_aos_slab_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uint*     slab_u32  [[buffer(1)]],
    device const float*    x         [[buffer(2)]],
    device float*          out_y     [[buffer(3)]],
    constant float*        tok_w     [[buffer(4)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 6u;
    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        const uint b5 = cfg.block_offset + (row_blk_base + blk) * 5u;
        float sc = 0.0f;
        float mn = 0.0f;
        if (r_valid) {
            half2 sm = as_type<half2>(slab_u32[b5]);
            sc = float(sm.x);
            mn = float(sm.y);
        }
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            {
                uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
                if (t_valid) {
                    uint xi = x_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                    sx[dst]      = x[xi];
                    sx[dst + 1u] = x[xi + 1u];
                } else {
                    sx[dst]      = 0.0f;
                    sx[dst + 1u] = 0.0f;
                }
            }
            {
                uint dst = r_load * SW_STRIDE_F + (w_load << 3u);
                if (r_valid) {
                    uint word = slab_u32[b5 + 1u + (half_idx << 1u) + (w_load >> 1u)];
                    uint bits = word >> ((w_load & 1u) << 4u);
                    sw[dst + 0u] = float((bits)        & 3u) * sc + mn;
                    sw[dst + 1u] = float((bits >> 2u)  & 3u) * sc + mn;
                    sw[dst + 2u] = float((bits >> 4u)  & 3u) * sc + mn;
                    sw[dst + 3u] = float((bits >> 6u)  & 3u) * sc + mn;
                    sw[dst + 4u] = float((bits >> 8u)  & 3u) * sc + mn;
                    sw[dst + 5u] = float((bits >> 10u) & 3u) * sc + mn;
                    sw[dst + 6u] = float((bits >> 12u) & 3u) * sc + mn;
                    sw[dst + 7u] = float((bits >> 14u) & 3u) * sc + mn;
                } else {
                    sw[dst + 0u] = 0.0f; sw[dst + 1u] = 0.0f;
                    sw[dst + 2u] = 0.0f; sw[dst + 3u] = 0.0f;
                    sw[dst + 4u] = 0.0f; sw[dst + 5u] = 0.0f;
                    sw[dst + 6u] = 0.0f; sw[dst + 7u] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
                simdgroup_load(mb, &sx[kk], SX_STRIDE_F, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            float rw = tok_w[t];
            if (rw != 0.0f) {
                uint idx = t * cfg.total_rows + cfg.out_offset + r;
                if (cfg.add_residual != 0u) {
                    out_y[idx] += sc_out[i] * rw;
                } else {
                    out_y[idx] = sc_out[i] * rw;
                }
            }
        }
    }
}

// Fused Batched AoS Q2_G64 MoE Gate + Up + SiLU*Up (reads x ONCE, halves barriers & kernel launches!)
kernel void solid_moe_gate_up_silu_q2_sgmm8(
    constant MoeGateUpBatchParams& cfg [[buffer(0)]],
    device const uint*     slab_u32    [[buffer(1)]],
    device const float*    x           [[buffer(2)]],
    device float*          out_h       [[buffer(3)]],
    uint3 wg_id                        [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 6u;
    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw_g[32u * SW_STRIDE_F];
    threadgroup float sw_u[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];

    simdgroup_float8x8 mc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        const uint gb5 = cfg.gate_block_offset + (row_blk_base + blk) * 5u;
        const uint ub5 = cfg.up_block_offset + (row_blk_base + blk) * 5u;
        float gsc = 0.0f, gmn = 0.0f, usc = 0.0f, umn = 0.0f;
        if (r_valid) {
            half2 gsm = as_type<half2>(slab_u32[gb5]);
            half2 usm = as_type<half2>(slab_u32[ub5]);
            gsc = float(gsm.x); gmn = float(gsm.y);
            usc = float(usm.x); umn = float(usm.y);
        }
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            {
                uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
                if (t_valid) {
                    uint xi = x_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                    sx[dst]      = x[xi];
                    sx[dst + 1u] = x[xi + 1u];
                } else {
                    sx[dst]      = 0.0f;
                    sx[dst + 1u] = 0.0f;
                }
            }
            {
                uint dst = r_load * SW_STRIDE_F + (w_load << 3u);
                if (r_valid) {
                    uint w_off = 1u + (half_idx << 1u) + (w_load >> 1u);
                    uint sh = (w_load & 1u) << 4u;
                    uint gbits = slab_u32[gb5 + w_off] >> sh;
                    sw_g[dst + 0u] = float((gbits)        & 3u) * gsc + gmn;
                    sw_g[dst + 1u] = float((gbits >> 2u)  & 3u) * gsc + gmn;
                    sw_g[dst + 2u] = float((gbits >> 4u)  & 3u) * gsc + gmn;
                    sw_g[dst + 3u] = float((gbits >> 6u)  & 3u) * gsc + gmn;
                    sw_g[dst + 4u] = float((gbits >> 8u)  & 3u) * gsc + gmn;
                    sw_g[dst + 5u] = float((gbits >> 10u) & 3u) * gsc + gmn;
                    sw_g[dst + 6u] = float((gbits >> 12u) & 3u) * gsc + gmn;
                    sw_g[dst + 7u] = float((gbits >> 14u) & 3u) * gsc + gmn;

                    uint ubits = slab_u32[ub5 + w_off] >> sh;
                    sw_u[dst + 0u] = float((ubits)        & 3u) * usc + umn;
                    sw_u[dst + 1u] = float((ubits >> 2u)  & 3u) * usc + umn;
                    sw_u[dst + 2u] = float((ubits >> 4u)  & 3u) * usc + umn;
                    sw_u[dst + 3u] = float((ubits >> 6u)  & 3u) * usc + umn;
                    sw_u[dst + 4u] = float((ubits >> 8u)  & 3u) * usc + umn;
                    sw_u[dst + 5u] = float((ubits >> 10u) & 3u) * usc + umn;
                    sw_u[dst + 6u] = float((ubits >> 12u) & 3u) * usc + umn;
                    sw_u[dst + 7u] = float((ubits >> 14u) & 3u) * usc + umn;
                } else {
                    for (uint k = 0u; k < 8u; ++k) {
                        sw_g[dst + k] = 0.0f;
                        sw_u[dst + k] = 0.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 ma_g, ma_u, mb;
                simdgroup_load(mb,   &sx[kk],               SX_STRIDE_F, ulong2(0, 0), true);
                simdgroup_load(ma_g, &sw_g[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
                simdgroup_load(ma_u, &sw_u[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(mc_g, ma_g, mb, mc_g);
                simdgroup_multiply_accumulate(mc_u, ma_u, mb, mc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(mc_g, &sw_g[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    simdgroup_store(mc_u, &sw_u[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            float gv = sw_g[i];
            float uv = sw_u[i];
            out_h[t * cfg.rows + r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// ===========================================================================
// 2C. Asymmetric Q3_G64 (64 weights / 28 bytes = 3.50 bpp) AoS Slab Kernels
// ===========================================================================

// Fused 1-token AoS Q3_G64 MoE Gate + Up + SiLU*Up (bit-plane packed 7 x u32/block, reads x ONCE!)
kernel void solid_moe_gate_up_silu_q3_1tok(
    constant MoeGateUp1TokParams& cfg [[buffer(0)]],
    device const uint*     slab_u32   [[buffer(1)]],
    device const float4*   x_f4       [[buffer(2)]],
    device float*          out_h      [[buffer(3)]],
    uint3 wg_id                       [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]]
) {
    const uint row_in_wg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint row = wg_id.x * 8u + row_in_wg;
    const uint bpr = cfg.cols >> 6u;
    const uint x_tok_f4 = (cfg.tok_idx * cfg.cols) >> 2u;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (row < cfg.rows) {
        const uint g_row_u32 = cfg.gate_block_offset + row * bpr * 7u;
        const uint u_row_u32 = cfg.up_block_offset + row * bpr * 7u;
        for (uint b = lane; b < bpr; b += 16u) {
            uint xb4 = x_tok_f4 + (b << 4u);
            uint gb7 = g_row_u32 + b * 7u;
            uint ub7 = u_row_u32 + b * 7u;
            half2 gsm = as_type<half2>(slab_u32[gb7]);
            half2 usm = as_type<half2>(slab_u32[ub7]);
            uint ghi0 = slab_u32[gb7 + 5u];
            uint ghi1 = slab_u32[gb7 + 6u];
            uint uhi0 = slab_u32[ub7 + 5u];
            uint uhi1 = slab_u32[ub7 + 6u];
            float g_qdot = 0.0f;
            float u_qdot = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint base = xb4 + (w << 2u);
                float4 x0 = x_f4[base];
                float4 x1 = x_f4[base + 1u];
                float4 x2 = x_f4[base + 2u];
                float4 x3 = x_f4[base + 3u];
                float4 xs = (x0 + x1) + (x2 + x3);
                xsum += (xs.x + xs.y) + (xs.z + xs.w);
                uint sh = (w & 1u) << 4u;
                uint ghi16 = ((w < 2u) ? ghi0 : ghi1) >> sh;
                uint uhi16 = ((w < 2u) ? uhi0 : uhi1) >> sh;
                g_qdot += dot_q3_word_f4(slab_u32[gb7 + 1u + w], ghi16, x0, x1, x2, x3);
                u_qdot += dot_q3_word_f4(slab_u32[ub7 + 1u + w], uhi16, x0, x1, x2, x3);
            }
            g_acc += g_qdot * float(gsm.x) + xsum * float(gsm.y);
            u_acc += u_qdot * float(usm.x) + xsum * float(usm.y);
        }
    }
    g_acc += simd_shuffle_xor(g_acc, 8u);
    g_acc += simd_shuffle_xor(g_acc, 4u);
    g_acc += simd_shuffle_xor(g_acc, 2u);
    g_acc += simd_shuffle_xor(g_acc, 1u);
    u_acc += simd_shuffle_xor(u_acc, 8u);
    u_acc += simd_shuffle_xor(u_acc, 4u);
    u_acc += simd_shuffle_xor(u_acc, 2u);
    u_acc += simd_shuffle_xor(u_acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        out_h[row] = (g_acc / (1.0f + exp(-g_acc))) * u_acc;
    }
}

// Fast 1-token AoS Q3_G64 MoE Down Projection (16 rows x 8 lanes = 100% SIMD util on bpr=8!)
kernel void solid_matvec_q3_0_aos_slab(
    constant SlabMv1TokParams& cfg [[buffer(0)]],
    device const uint*     slab_u32 [[buffer(1)]],
    device const float4*   x_f4     [[buffer(2)]],
    device float*          out_y    [[buffer(3)]],
    uint3 wg_id                     [[threadgroup_position_in_grid]],
    uint  lid                       [[thread_index_in_threadgroup]]
) {
    const uint row_in_wg = lid >> 3u;
    const uint lane = lid & 7u;
    const uint row = wg_id.x * 16u + row_in_wg;
    const uint bpr = cfg.cols >> 6u;
    float acc = 0.0f;
    if (row < cfg.rows) {
        const uint row_u32 = cfg.block_offset + row * bpr * 7u;
        for (uint b = lane; b < bpr; b += 8u) {
            uint b7 = row_u32 + b * 7u;
            half2 sm = as_type<half2>(slab_u32[b7]);
            uint hi0 = slab_u32[b7 + 5u];
            uint hi1 = slab_u32[b7 + 6u];
            uint xb4 = b << 4u;
            float qdot = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint base = xb4 + (w << 2u);
                float4 x0 = x_f4[base];
                float4 x1 = x_f4[base + 1u];
                float4 x2 = x_f4[base + 2u];
                float4 x3 = x_f4[base + 3u];
                float4 xs = (x0 + x1) + (x2 + x3);
                xsum += (xs.x + xs.y) + (xs.z + xs.w);
                uint hi16 = ((w < 2u) ? hi0 : hi1) >> ((w & 1u) << 4u);
                qdot += dot_q3_word_f4(slab_u32[b7 + 1u + w], hi16, x0, x1, x2, x3);
            }
            acc += qdot * float(sm.x) + xsum * float(sm.y);
        }
    }
    acc += simd_shuffle_xor(acc, 4u);
    acc += simd_shuffle_xor(acc, 2u);
    acc += simd_shuffle_xor(acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        float scaled = acc * as_type<float>(cfg.scale_bits);
        uint idx = cfg.tok_idx * cfg.rows + row;
        if (cfg.add_residual != 0u) {
            out_y[idx] += scaled;
        } else {
            out_y[idx] = scaled;
        }
    }
}

// Batched AoS Q3_G64 Hardware simdgroup_matrix GEMM directly on raw 28B/64-wt MTLBuffer slabs!
kernel void solid_matmul_q3_0_aos_slab_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uint*     slab_u32  [[buffer(1)]],
    device const float*    x         [[buffer(2)]],
    device float*          out_y     [[buffer(3)]],
    constant float*        tok_w     [[buffer(4)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 6u;
    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        const uint b7 = cfg.block_offset + (row_blk_base + blk) * 7u;
        float sc = 0.0f;
        float mn = 0.0f;
        if (r_valid) {
            half2 sm = as_type<half2>(slab_u32[b7]);
            sc = float(sm.x);
            mn = float(sm.y);
        }
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            {
                uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
                if (t_valid) {
                    uint xi = x_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                    sx[dst]      = x[xi];
                    sx[dst + 1u] = x[xi + 1u];
                } else {
                    sx[dst]      = 0.0f;
                    sx[dst + 1u] = 0.0f;
                }
            }
            {
                uint dst = r_load * SW_STRIDE_F + (w_load << 3u);
                if (r_valid) {
                    uint lo_word = slab_u32[b7 + 1u + (half_idx << 1u) + (w_load >> 1u)];
                    uint lo16 = lo_word >> ((w_load & 1u) << 4u);
                    uint hi32 = slab_u32[b7 + 5u + half_idx];
                    uint hi8 = hi32 >> (w_load << 3u);
                    sw[dst + 0u] = float(((lo16)        & 3u) | (((hi8)       & 1u) << 2u)) * sc + mn;
                    sw[dst + 1u] = float(((lo16 >> 2u)  & 3u) | (((hi8 >> 1u) & 1u) << 2u)) * sc + mn;
                    sw[dst + 2u] = float(((lo16 >> 4u)  & 3u) | (((hi8 >> 2u) & 1u) << 2u)) * sc + mn;
                    sw[dst + 3u] = float(((lo16 >> 6u)  & 3u) | (((hi8 >> 3u) & 1u) << 2u)) * sc + mn;
                    sw[dst + 4u] = float(((lo16 >> 8u)  & 3u) | (((hi8 >> 4u) & 1u) << 2u)) * sc + mn;
                    sw[dst + 5u] = float(((lo16 >> 10u) & 3u) | (((hi8 >> 5u) & 1u) << 2u)) * sc + mn;
                    sw[dst + 6u] = float(((lo16 >> 12u) & 3u) | (((hi8 >> 6u) & 1u) << 2u)) * sc + mn;
                    sw[dst + 7u] = float(((lo16 >> 14u) & 3u) | (((hi8 >> 7u) & 1u) << 2u)) * sc + mn;
                } else {
                    sw[dst + 0u] = 0.0f; sw[dst + 1u] = 0.0f;
                    sw[dst + 2u] = 0.0f; sw[dst + 3u] = 0.0f;
                    sw[dst + 4u] = 0.0f; sw[dst + 5u] = 0.0f;
                    sw[dst + 6u] = 0.0f; sw[dst + 7u] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 ma, mb;
                simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
                simdgroup_load(mb, &sx[kk], SX_STRIDE_F, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            float rw = tok_w[t];
            if (rw != 0.0f) {
                uint idx = t * cfg.total_rows + cfg.out_offset + r;
                if (cfg.add_residual != 0u) {
                    out_y[idx] += sc_out[i] * rw;
                } else {
                    out_y[idx] = sc_out[i] * rw;
                }
            }
        }
    }
}

// Fused Batched AoS Q3_G64 MoE Gate + Up + SiLU*Up (reads x ONCE, halves barriers & kernel launches!)
kernel void solid_moe_gate_up_silu_q3_sgmm8(
    constant MoeGateUpBatchParams& cfg [[buffer(0)]],
    device const uint*     slab_u32    [[buffer(1)]],
    device const float*    x           [[buffer(2)]],
    device float*          out_h       [[buffer(3)]],
    uint3 wg_id                        [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 6u;
    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw_g[32u * SW_STRIDE_F];
    threadgroup float sw_u[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];

    simdgroup_float8x8 mc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        const uint gb7 = cfg.gate_block_offset + (row_blk_base + blk) * 7u;
        const uint ub7 = cfg.up_block_offset + (row_blk_base + blk) * 7u;
        float gsc = 0.0f, gmn = 0.0f, usc = 0.0f, umn = 0.0f;
        if (r_valid) {
            half2 gsm = as_type<half2>(slab_u32[gb7]);
            half2 usm = as_type<half2>(slab_u32[ub7]);
            gsc = float(gsm.x); gmn = float(gsm.y);
            usc = float(usm.x); umn = float(usm.y);
        }
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            {
                uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
                if (t_valid) {
                    uint xi = x_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                    sx[dst]      = x[xi];
                    sx[dst + 1u] = x[xi + 1u];
                } else {
                    sx[dst]      = 0.0f;
                    sx[dst + 1u] = 0.0f;
                }
            }
            {
                uint dst = r_load * SW_STRIDE_F + (w_load << 3u);
                if (r_valid) {
                    uint w_off = 1u + (half_idx << 1u) + (w_load >> 1u);
                    uint lo_sh = (w_load & 1u) << 4u;
                    uint hi_sh = w_load << 3u;

                    uint glo16 = slab_u32[gb7 + w_off] >> lo_sh;
                    uint ghi8  = slab_u32[gb7 + 5u + half_idx] >> hi_sh;
                    sw_g[dst + 0u] = float(((glo16)        & 3u) | (((ghi8)       & 1u) << 2u)) * gsc + gmn;
                    sw_g[dst + 1u] = float(((glo16 >> 2u)  & 3u) | (((ghi8 >> 1u) & 1u) << 2u)) * gsc + gmn;
                    sw_g[dst + 2u] = float(((glo16 >> 4u)  & 3u) | (((ghi8 >> 2u) & 1u) << 2u)) * gsc + gmn;
                    sw_g[dst + 3u] = float(((glo16 >> 6u)  & 3u) | (((ghi8 >> 3u) & 1u) << 2u)) * gsc + gmn;
                    sw_g[dst + 4u] = float(((glo16 >> 8u)  & 3u) | (((ghi8 >> 4u) & 1u) << 2u)) * gsc + gmn;
                    sw_g[dst + 5u] = float(((glo16 >> 10u) & 3u) | (((ghi8 >> 5u) & 1u) << 2u)) * gsc + gmn;
                    sw_g[dst + 6u] = float(((glo16 >> 12u) & 3u) | (((ghi8 >> 6u) & 1u) << 2u)) * gsc + gmn;
                    sw_g[dst + 7u] = float(((glo16 >> 14u) & 3u) | (((ghi8 >> 7u) & 1u) << 2u)) * gsc + gmn;

                    uint ulo16 = slab_u32[ub7 + w_off] >> lo_sh;
                    uint uhi8  = slab_u32[ub7 + 5u + half_idx] >> hi_sh;
                    sw_u[dst + 0u] = float(((ulo16)        & 3u) | (((uhi8)       & 1u) << 2u)) * usc + umn;
                    sw_u[dst + 1u] = float(((ulo16 >> 2u)  & 3u) | (((uhi8 >> 1u) & 1u) << 2u)) * usc + umn;
                    sw_u[dst + 2u] = float(((ulo16 >> 4u)  & 3u) | (((uhi8 >> 2u) & 1u) << 2u)) * usc + umn;
                    sw_u[dst + 3u] = float(((ulo16 >> 6u)  & 3u) | (((uhi8 >> 3u) & 1u) << 2u)) * usc + umn;
                    sw_u[dst + 4u] = float(((ulo16 >> 8u)  & 3u) | (((uhi8 >> 4u) & 1u) << 2u)) * usc + umn;
                    sw_u[dst + 5u] = float(((ulo16 >> 10u) & 3u) | (((uhi8 >> 5u) & 1u) << 2u)) * usc + umn;
                    sw_u[dst + 6u] = float(((ulo16 >> 12u) & 3u) | (((uhi8 >> 6u) & 1u) << 2u)) * usc + umn;
                    sw_u[dst + 7u] = float(((ulo16 >> 14u) & 3u) | (((uhi8 >> 7u) & 1u) << 2u)) * usc + umn;
                } else {
                    for (uint k = 0u; k < 8u; ++k) {
                        sw_g[dst + k] = 0.0f;
                        sw_u[dst + k] = 0.0f;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 ma_g, ma_u, mb;
                simdgroup_load(mb,   &sx[kk],               SX_STRIDE_F, ulong2(0, 0), true);
                simdgroup_load(ma_g, &sw_g[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
                simdgroup_load(ma_u, &sw_u[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(mc_g, ma_g, mb, mc_g);
                simdgroup_multiply_accumulate(mc_u, ma_u, mb, mc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(mc_g, &sw_g[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    simdgroup_store(mc_u, &sw_u[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            float gv = sw_g[i];
            float uv = sw_u[i];
            out_h[t * cfg.rows + r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

// ===========================================================================
// 2D. Mega-Batched Multi-Expert MoE Kernels (ALL chunks + ALL tiers in 1 launch!)
//     Eliminates 20x-30x serial Metal pipeline barriers on Amarone B=1 & B=2..8!
// ===========================================================================

kernel void solid_moe_mega_gate_up_silu_1tok(
    constant MegaMoeParams& cfg    [[buffer(0)]],
    constant MegaExpertDesc* descs [[buffer(1)]],
    device const float4*   x_f4    [[buffer(2)]],
    device float*          out_h   [[buffer(3)]],
    device const uint*     c0      [[buffer(4)]],
    device const uint*     c1      [[buffer(5)]],
    device const uint*     c2      [[buffer(6)]],
    device const uint*     c3      [[buffer(7)]],
    device const uint*     c4      [[buffer(8)]],
    device const uint*     c5      [[buffer(9)]],
    device const uint*     c6      [[buffer(10)]],
    device const uint*     c7      [[buffer(11)]],
    device const uint*     c_scr   [[buffer(12)]],
    uint3 wg_id                    [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]]
) {
    const uint e = wg_id.z;
    if (e >= cfg.n_experts) return;
    const MegaExpertDesc dsc = descs[e];
    device const uint* slab_u32 = select_mega_chunk(dsc.chunk_idx, c0, c1, c2, c3, c4, c5, c6, c7, c_scr);

    const uint row_in_wg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint row = wg_id.x * 8u + row_in_wg;
    const uint x_tok_f4 = (dsc.sole_tok * cfg.cols) >> 2u;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (row < cfg.rows) {
        if (dsc.tier == 0u) {
            const uint bpr = cfg.cols >> 5u;
            const uint g_row = dsc.gate_off + row * bpr * 5u;
            const uint u_row = dsc.up_off + row * bpr * 5u;
            for (uint b = lane; b < bpr; b += 16u) {
                uint xb4 = x_tok_f4 + (b << 3u);
                float4 x0 = x_f4[xb4];      float4 x4 = x_f4[xb4 + 4u];
                float4 x1 = x_f4[xb4 + 1u]; float4 x5 = x_f4[xb4 + 5u];
                float4 x2 = x_f4[xb4 + 2u]; float4 x6 = x_f4[xb4 + 6u];
                float4 x3 = x_f4[xb4 + 3u]; float4 x7 = x_f4[xb4 + 7u];
                uint gb5 = g_row + b * 5u;
                float gsc = as_type<float>(slab_u32[gb5]);
                g_acc += (dot_q4_word_f4(slab_u32[gb5 + 1u], x0, x4) +
                          dot_q4_word_f4(slab_u32[gb5 + 2u], x1, x5) +
                          dot_q4_word_f4(slab_u32[gb5 + 3u], x2, x6) +
                          dot_q4_word_f4(slab_u32[gb5 + 4u], x3, x7)) * gsc;
                uint ub5 = u_row + b * 5u;
                float usc = as_type<float>(slab_u32[ub5]);
                u_acc += (dot_q4_word_f4(slab_u32[ub5 + 1u], x0, x4) +
                          dot_q4_word_f4(slab_u32[ub5 + 2u], x1, x5) +
                          dot_q4_word_f4(slab_u32[ub5 + 3u], x2, x6) +
                          dot_q4_word_f4(slab_u32[ub5 + 4u], x3, x7)) * usc;
            }
        } else if (dsc.tier == 1u) {
            const uint bpr = cfg.cols >> 6u;
            const uint g_row = dsc.gate_off + row * bpr * 7u;
            const uint u_row = dsc.up_off + row * bpr * 7u;
            for (uint b = lane; b < bpr; b += 16u) {
                uint xb4 = x_tok_f4 + (b << 4u);
                uint gb7 = g_row + b * 7u;
                uint ub7 = u_row + b * 7u;
                half2 gsm = as_type<half2>(slab_u32[gb7]);
                half2 usm = as_type<half2>(slab_u32[ub7]);
                uint ghi0 = slab_u32[gb7 + 5u], ghi1 = slab_u32[gb7 + 6u];
                uint uhi0 = slab_u32[ub7 + 5u], uhi1 = slab_u32[ub7 + 6u];
                float g_qdot = 0.0f, u_qdot = 0.0f, xsum = 0.0f;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint base = xb4 + (w << 2u);
                    float4 x0 = x_f4[base], x1 = x_f4[base + 1u], x2 = x_f4[base + 2u], x3 = x_f4[base + 3u];
                    float4 xs = (x0 + x1) + (x2 + x3);
                    xsum += (xs.x + xs.y) + (xs.z + xs.w);
                    uint sh = (w & 1u) << 4u;
                    g_qdot += dot_q3_word_f4(slab_u32[gb7 + 1u + w], ((w < 2u) ? ghi0 : ghi1) >> sh, x0, x1, x2, x3);
                    u_qdot += dot_q3_word_f4(slab_u32[ub7 + 1u + w], ((w < 2u) ? uhi0 : uhi1) >> sh, x0, x1, x2, x3);
                }
                g_acc += g_qdot * float(gsm.x) + xsum * float(gsm.y);
                u_acc += u_qdot * float(usm.x) + xsum * float(usm.y);
            }
        } else {
            const uint bpr = cfg.cols >> 6u;
            const uint g_row = dsc.gate_off + row * bpr * 5u;
            const uint u_row = dsc.up_off + row * bpr * 5u;
            for (uint b = lane; b < bpr; b += 16u) {
                uint xb4 = x_tok_f4 + (b << 4u);
                uint gb5 = g_row + b * 5u;
                uint ub5 = u_row + b * 5u;
                half2 gsm = as_type<half2>(slab_u32[gb5]);
                half2 usm = as_type<half2>(slab_u32[ub5]);
                float g_qdot = 0.0f, u_qdot = 0.0f, xsum = 0.0f;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint base = xb4 + (w << 2u);
                    float4 x0 = x_f4[base], x1 = x_f4[base + 1u], x2 = x_f4[base + 2u], x3 = x_f4[base + 3u];
                    float4 xs = (x0 + x1) + (x2 + x3);
                    xsum += (xs.x + xs.y) + (xs.z + xs.w);
                    g_qdot += dot_q2_word_f4(slab_u32[gb5 + 1u + w], x0, x1, x2, x3);
                    u_qdot += dot_q2_word_f4(slab_u32[ub5 + 1u + w], x0, x1, x2, x3);
                }
                g_acc += g_qdot * float(gsm.x) + xsum * float(gsm.y);
                u_acc += u_qdot * float(usm.x) + xsum * float(usm.y);
            }
        }
    }
    g_acc += simd_shuffle_xor(g_acc, 8u);
    g_acc += simd_shuffle_xor(g_acc, 4u);
    g_acc += simd_shuffle_xor(g_acc, 2u);
    g_acc += simd_shuffle_xor(g_acc, 1u);
    u_acc += simd_shuffle_xor(u_acc, 8u);
    u_acc += simd_shuffle_xor(u_acc, 4u);
    u_acc += simd_shuffle_xor(u_acc, 2u);
    u_acc += simd_shuffle_xor(u_acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        out_h[dsc.slot_idx * cfg.rows + row] = (g_acc / (1.0f + exp(-g_acc))) * u_acc;
    }
}

kernel void solid_moe_mega_down_reduce_1tok(
    constant MegaMoeParams& cfg    [[buffer(0)]],
    constant MegaExpertDesc* descs [[buffer(1)]],
    device const float4*   h_f4    [[buffer(2)]],
    device float*          out_y   [[buffer(3)]],
    device const uint*     c0      [[buffer(4)]],
    device const uint*     c1      [[buffer(5)]],
    device const uint*     c2      [[buffer(6)]],
    device const uint*     c3      [[buffer(7)]],
    device const uint*     c4      [[buffer(8)]],
    device const uint*     c5      [[buffer(9)]],
    device const uint*     c6      [[buffer(10)]],
    device const uint*     c7      [[buffer(11)]],
    device const uint*     c_scr   [[buffer(12)]],
    uint3 wg_id                    [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]]
) {
    const uint tok = wg_id.y;
    if (tok >= cfg.batch_size) return;
    const uint row_in_wg = lid >> 3u;
    const uint lane = lid & 7u;
    const uint row = wg_id.x * 16u + row_in_wg;
    float total_acc = 0.0f;
    if (row < cfg.rows) {
        for (uint e = 0u; e < cfg.n_experts; ++e) {
            const MegaExpertDesc dsc = descs[e];
            if (dsc.sole_tok != tok) continue;
            device const uint* slab_u32 = select_mega_chunk(dsc.chunk_idx, c0, c1, c2, c3, c4, c5, c6, c7, c_scr);
            const uint h_base4 = (dsc.slot_idx * cfg.cols) >> 2u;
            float acc = 0.0f;
            if (dsc.tier == 0u) {
                const uint bpr = cfg.cols >> 5u;
                const uint row_u32 = dsc.down_off + row * bpr * 5u;
                for (uint b = lane; b < bpr; b += 8u) {
                    uint b5 = row_u32 + b * 5u;
                    float sc = as_type<float>(slab_u32[b5]);
                    uint xb4 = h_base4 + (b << 3u);
                    acc += (dot_q4_word_f4(slab_u32[b5 + 1u], h_f4[xb4],      h_f4[xb4 + 4u]) +
                            dot_q4_word_f4(slab_u32[b5 + 2u], h_f4[xb4 + 1u], h_f4[xb4 + 5u]) +
                            dot_q4_word_f4(slab_u32[b5 + 3u], h_f4[xb4 + 2u], h_f4[xb4 + 6u]) +
                            dot_q4_word_f4(slab_u32[b5 + 4u], h_f4[xb4 + 3u], h_f4[xb4 + 7u])) * sc;
                }
            } else if (dsc.tier == 1u) {
                const uint bpr = cfg.cols >> 6u;
                const uint row_u32 = dsc.down_off + row * bpr * 7u;
                for (uint b = lane; b < bpr; b += 8u) {
                    uint b7 = row_u32 + b * 7u;
                    half2 sm = as_type<half2>(slab_u32[b7]);
                    uint hi0 = slab_u32[b7 + 5u], hi1 = slab_u32[b7 + 6u];
                    uint xb4 = h_base4 + (b << 4u);
                    float qdot = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (uint w = 0u; w < 4u; ++w) {
                        uint base = xb4 + (w << 2u);
                        float4 x0 = h_f4[base], x1 = h_f4[base + 1u], x2 = h_f4[base + 2u], x3 = h_f4[base + 3u];
                        float4 xs = (x0 + x1) + (x2 + x3);
                        xsum += (xs.x + xs.y) + (xs.z + xs.w);
                        qdot += dot_q3_word_f4(slab_u32[b7 + 1u + w], ((w < 2u) ? hi0 : hi1) >> ((w & 1u) << 4u), x0, x1, x2, x3);
                    }
                    acc += qdot * float(sm.x) + xsum * float(sm.y);
                }
            } else {
                const uint bpr = cfg.cols >> 6u;
                const uint row_u32 = dsc.down_off + row * bpr * 5u;
                for (uint b = lane; b < bpr; b += 8u) {
                    uint b5 = row_u32 + b * 5u;
                    half2 sm = as_type<half2>(slab_u32[b5]);
                    uint xb4 = h_base4 + (b << 4u);
                    float qdot = 0.0f, xsum = 0.0f;
                    #pragma unroll
                    for (uint w = 0u; w < 4u; ++w) {
                        uint base = xb4 + (w << 2u);
                        float4 x0 = h_f4[base], x1 = h_f4[base + 1u], x2 = h_f4[base + 2u], x3 = h_f4[base + 3u];
                        float4 xs = (x0 + x1) + (x2 + x3);
                        xsum += (xs.x + xs.y) + (xs.z + xs.w);
                        qdot += dot_q2_word_f4(slab_u32[b5 + 1u + w], x0, x1, x2, x3);
                    }
                    acc += qdot * float(sm.x) + xsum * float(sm.y);
                }
            }
            total_acc += acc * as_type<float>(dsc.scale_bits);
        }
    }
    total_acc += simd_shuffle_xor(total_acc, 4u);
    total_acc += simd_shuffle_xor(total_acc, 2u);
    total_acc += simd_shuffle_xor(total_acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        out_y[tok * cfg.rows + row] += total_acc;
    }
}

kernel void solid_moe_mega_gate_up_silu_sgmm8(
    constant MegaMoeParams& cfg    [[buffer(0)]],
    constant MegaExpertDesc* descs [[buffer(1)]],
    device const float*    x       [[buffer(2)]],
    device float*          out_h   [[buffer(3)]],
    device const uint*     c0      [[buffer(4)]],
    device const uint*     c1      [[buffer(5)]],
    device const uint*     c2      [[buffer(6)]],
    device const uint*     c3      [[buffer(7)]],
    device const uint*     c4      [[buffer(8)]],
    device const uint*     c5      [[buffer(9)]],
    device const uint*     c6      [[buffer(10)]],
    device const uint*     c7      [[buffer(11)]],
    device const uint*     c_scr   [[buffer(12)]],
    uint3 wg_id                    [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]],
    uint  sg_id                    [[simdgroup_index_in_threadgroup]]
) {
    const uint e = wg_id.z;
    if (e >= cfg.n_experts) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;
    const MegaExpertDesc dsc = descs[e];
    device const uint* slab_u32 = select_mega_chunk(dsc.chunk_idx, c0, c1, c2, c3, c4, c5, c6, c7, c_scr);

    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const bool t_valid = t_load < cfg.batch_size;
    const uint x_tok_base = (t_valid ? t_load : 0u) * cfg.cols;

    threadgroup half sw_g[32u * SW_STRIDE_H];
    threadgroup half sw_u[32u * SW_STRIDE_H];
    threadgroup half sx[8u * SX_STRIDE_H];
    threadgroup float sc_g[32u * 8u];
    threadgroup float sc_u[32u * 8u];

    simdgroup_float8x8 mc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_H;

    if (dsc.tier == 0u) {
        const uint bpr = cfg.cols >> 5u;
        const uint row_blk_base = (r_valid ? grow : 0u) * bpr;
        for (uint blk = 0u; blk < bpr; ++blk) {
            {
                uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                if (t_valid) {
                    uint xi = x_tok_base + (blk << 5u) + (c_pair << 1u);
                    sx[dst] = clamp_half(x[xi]); sx[dst + 1u] = clamp_half(x[xi + 1u]);
                } else {
                    sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                }
            }
            {
                uint dst = r_load * SW_STRIDE_H + (w_load << 2u);
                if (r_valid) {
                    uint gb5 = dsc.gate_off + (row_blk_base + blk) * 5u;
                    half gsc = half(as_type<float>(slab_u32[gb5]));
                    uint gp = slab_u32[gb5 + 1u + w_load];
                    sw_g[dst + 0u]  = (half((gp)       & 0xFu) - 8.0h) * gsc;
                    sw_g[dst + 1u]  = (half((gp >> 8)  & 0xFu) - 8.0h) * gsc;
                    sw_g[dst + 2u]  = (half((gp >> 16) & 0xFu) - 8.0h) * gsc;
                    sw_g[dst + 3u]  = (half((gp >> 24) & 0xFu) - 8.0h) * gsc;
                    sw_g[dst + 16u] = (half((gp >> 4)  & 0xFu) - 8.0h) * gsc;
                    sw_g[dst + 17u] = (half((gp >> 12) & 0xFu) - 8.0h) * gsc;
                    sw_g[dst + 18u] = (half((gp >> 20) & 0xFu) - 8.0h) * gsc;
                    sw_g[dst + 19u] = (half((gp >> 28) & 0xFu) - 8.0h) * gsc;
                    uint ub5 = dsc.up_off + (row_blk_base + blk) * 5u;
                    half usc = half(as_type<float>(slab_u32[ub5]));
                    uint up = slab_u32[ub5 + 1u + w_load];
                    sw_u[dst + 0u]  = (half((up)       & 0xFu) - 8.0h) * usc;
                    sw_u[dst + 1u]  = (half((up >> 8)  & 0xFu) - 8.0h) * usc;
                    sw_u[dst + 2u]  = (half((up >> 16) & 0xFu) - 8.0h) * usc;
                    sw_u[dst + 3u]  = (half((up >> 24) & 0xFu) - 8.0h) * usc;
                    sw_u[dst + 16u] = (half((up >> 4)  & 0xFu) - 8.0h) * usc;
                    sw_u[dst + 17u] = (half((up >> 12) & 0xFu) - 8.0h) * usc;
                    sw_u[dst + 18u] = (half((up >> 20) & 0xFu) - 8.0h) * usc;
                    sw_u[dst + 19u] = (half((up >> 28) & 0xFu) - 8.0h) * usc;
                } else {
                    sw_g[dst] = 0.0h; sw_g[dst+1u] = 0.0h; sw_g[dst+2u] = 0.0h; sw_g[dst+3u] = 0.0h;
                    sw_g[dst+16u] = 0.0h; sw_g[dst+17u] = 0.0h; sw_g[dst+18u] = 0.0h; sw_g[dst+19u] = 0.0h;
                    sw_u[dst] = 0.0h; sw_u[dst+1u] = 0.0h; sw_u[dst+2u] = 0.0h; sw_u[dst+3u] = 0.0h;
                    sw_u[dst+16u] = 0.0h; sw_u[dst+17u] = 0.0h; sw_u[dst+18u] = 0.0h; sw_u[dst+19u] = 0.0h;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ma_g, ma_u, mb;
                simdgroup_load(mb,   &sx[kk],                SX_STRIDE_H, ulong2(0, 0), true);
                simdgroup_load(ma_g, &sw_g[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(ma_u, &sw_u[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(mc_g, ma_g, mb, mc_g);
                simdgroup_multiply_accumulate(mc_u, ma_u, mb, mc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (dsc.tier == 1u) {
        const uint bpr = cfg.cols >> 6u;
        const uint row_blk_base = (r_valid ? grow : 0u) * bpr;
        for (uint blk = 0u; blk < bpr; ++blk) {
            const uint gb7 = dsc.gate_off + (row_blk_base + blk) * 7u;
            const uint ub7 = dsc.up_off + (row_blk_base + blk) * 7u;
            half gsc = 0.0h, gmn = 0.0h, usc = 0.0h, umn = 0.0h;
            if (r_valid) {
                half2 gsm = as_type<half2>(slab_u32[gb7]);
                half2 usm = as_type<half2>(slab_u32[ub7]);
                gsc = gsm.x; gmn = gsm.y;
                usc = usm.x; umn = usm.y;
            }
            #pragma unroll
            for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                {
                    uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                    if (t_valid) {
                        uint xi = x_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                        sx[dst] = clamp_half(x[xi]); sx[dst + 1u] = clamp_half(x[xi + 1u]);
                    } else {
                        sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                    }
                }
                {
                    uint dst = r_load * SW_STRIDE_H + (w_load << 3u);
                    if (r_valid) {
                        uint w_off = 1u + (half_idx << 1u) + (w_load >> 1u);
                        uint lo_sh = (w_load & 1u) << 4u;
                        uint hi_sh = w_load << 3u;
                        uint glo16 = slab_u32[gb7 + w_off] >> lo_sh;
                        uint ghi8  = slab_u32[gb7 + 5u + half_idx] >> hi_sh;
                        sw_g[dst + 0u] = fma(half(((glo16)        & 3u) | (((ghi8)       & 1u) << 2u)), gsc, gmn);
                        sw_g[dst + 1u] = fma(half(((glo16 >> 2u)  & 3u) | (((ghi8 >> 1u) & 1u) << 2u)), gsc, gmn);
                        sw_g[dst + 2u] = fma(half(((glo16 >> 4u)  & 3u) | (((ghi8 >> 2u) & 1u) << 2u)), gsc, gmn);
                        sw_g[dst + 3u] = fma(half(((glo16 >> 6u)  & 3u) | (((ghi8 >> 3u) & 1u) << 2u)), gsc, gmn);
                        sw_g[dst + 4u] = fma(half(((glo16 >> 8u)  & 3u) | (((ghi8 >> 4u) & 1u) << 2u)), gsc, gmn);
                        sw_g[dst + 5u] = fma(half(((glo16 >> 10u) & 3u) | (((ghi8 >> 5u) & 1u) << 2u)), gsc, gmn);
                        sw_g[dst + 6u] = fma(half(((glo16 >> 12u) & 3u) | (((ghi8 >> 6u) & 1u) << 2u)), gsc, gmn);
                        sw_g[dst + 7u] = fma(half(((glo16 >> 14u) & 3u) | (((ghi8 >> 7u) & 1u) << 2u)), gsc, gmn);
                        uint ulo16 = slab_u32[ub7 + w_off] >> lo_sh;
                        uint uhi8  = slab_u32[ub7 + 5u + half_idx] >> hi_sh;
                        sw_u[dst + 0u] = fma(half(((ulo16)        & 3u) | (((uhi8)       & 1u) << 2u)), usc, umn);
                        sw_u[dst + 1u] = fma(half(((ulo16 >> 2u)  & 3u) | (((uhi8 >> 1u) & 1u) << 2u)), usc, umn);
                        sw_u[dst + 2u] = fma(half(((ulo16 >> 4u)  & 3u) | (((uhi8 >> 2u) & 1u) << 2u)), usc, umn);
                        sw_u[dst + 3u] = fma(half(((ulo16 >> 6u)  & 3u) | (((uhi8 >> 3u) & 1u) << 2u)), usc, umn);
                        sw_u[dst + 4u] = fma(half(((ulo16 >> 8u)  & 3u) | (((uhi8 >> 4u) & 1u) << 2u)), usc, umn);
                        sw_u[dst + 5u] = fma(half(((ulo16 >> 10u) & 3u) | (((uhi8 >> 5u) & 1u) << 2u)), usc, umn);
                        sw_u[dst + 6u] = fma(half(((ulo16 >> 12u) & 3u) | (((uhi8 >> 6u) & 1u) << 2u)), usc, umn);
                        sw_u[dst + 7u] = fma(half(((ulo16 >> 14u) & 3u) | (((uhi8 >> 7u) & 1u) << 2u)), usc, umn);
                    } else {
                        for (uint k = 0u; k < 8u; ++k) { sw_g[dst + k] = 0.0h; sw_u[dst + k] = 0.0h; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 ma_g, ma_u, mb;
                    simdgroup_load(mb,   &sx[kk],                SX_STRIDE_H, ulong2(0, 0), true);
                    simdgroup_load(ma_g, &sw_g[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                    simdgroup_load(ma_u, &sw_u[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(mc_g, ma_g, mb, mc_g);
                    simdgroup_multiply_accumulate(mc_u, ma_u, mb, mc_u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const uint bpr = cfg.cols >> 6u;
        const uint row_blk_base = (r_valid ? grow : 0u) * bpr;
        for (uint blk = 0u; blk < bpr; ++blk) {
            const uint gb5 = dsc.gate_off + (row_blk_base + blk) * 5u;
            const uint ub5 = dsc.up_off + (row_blk_base + blk) * 5u;
            half gsc = 0.0h, gmn = 0.0h, usc = 0.0h, umn = 0.0h;
            if (r_valid) {
                half2 gsm = as_type<half2>(slab_u32[gb5]);
                half2 usm = as_type<half2>(slab_u32[ub5]);
                gsc = gsm.x; gmn = gsm.y;
                usc = usm.x; umn = usm.y;
            }
            #pragma unroll
            for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                {
                    uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                    if (t_valid) {
                        uint xi = x_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                        sx[dst] = clamp_half(x[xi]); sx[dst + 1u] = clamp_half(x[xi + 1u]);
                    } else {
                        sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                    }
                }
                {
                    uint dst = r_load * SW_STRIDE_H + (w_load << 3u);
                    if (r_valid) {
                        uint w_off = 1u + (half_idx << 1u) + (w_load >> 1u);
                        uint sh = (w_load & 1u) << 4u;
                        uint gbits = slab_u32[gb5 + w_off] >> sh;
                        sw_g[dst + 0u] = fma(half((gbits)        & 3u), gsc, gmn);
                        sw_g[dst + 1u] = fma(half((gbits >> 2u)  & 3u), gsc, gmn);
                        sw_g[dst + 2u] = fma(half((gbits >> 4u)  & 3u), gsc, gmn);
                        sw_g[dst + 3u] = fma(half((gbits >> 6u)  & 3u), gsc, gmn);
                        sw_g[dst + 4u] = fma(half((gbits >> 8u)  & 3u), gsc, gmn);
                        sw_g[dst + 5u] = fma(half((gbits >> 10u) & 3u), gsc, gmn);
                        sw_g[dst + 6u] = fma(half((gbits >> 12u) & 3u), gsc, gmn);
                        sw_g[dst + 7u] = fma(half((gbits >> 14u) & 3u), gsc, gmn);
                        uint ubits = slab_u32[ub5 + w_off] >> sh;
                        sw_u[dst + 0u] = fma(half((ubits)        & 3u), usc, umn);
                        sw_u[dst + 1u] = fma(half((ubits >> 2u)  & 3u), usc, umn);
                        sw_u[dst + 2u] = fma(half((ubits >> 4u)  & 3u), usc, umn);
                        sw_u[dst + 3u] = fma(half((ubits >> 6u)  & 3u), usc, umn);
                        sw_u[dst + 4u] = fma(half((ubits >> 8u)  & 3u), usc, umn);
                        sw_u[dst + 5u] = fma(half((ubits >> 10u) & 3u), usc, umn);
                        sw_u[dst + 6u] = fma(half((ubits >> 12u) & 3u), usc, umn);
                        sw_u[dst + 7u] = fma(half((ubits >> 14u) & 3u), usc, umn);
                    } else {
                        for (uint k = 0u; k < 8u; ++k) { sw_g[dst + k] = 0.0h; sw_u[dst + k] = 0.0h; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 ma_g, ma_u, mb;
                    simdgroup_load(mb,   &sx[kk],                SX_STRIDE_H, ulong2(0, 0), true);
                    simdgroup_load(ma_g, &sw_g[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                    simdgroup_load(ma_u, &sw_u[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(mc_g, ma_g, mb, mc_g);
                    simdgroup_multiply_accumulate(mc_u, ma_u, mb, mc_u);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(mc_g, &sc_g[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    simdgroup_store(mc_u, &sc_u[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot_base = dsc.slot_idx * cfg.batch_size * cfg.rows;
    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        if (r < cfg.rows && lt < cfg.batch_size) {
            float gv = sc_g[i];
            float uv = sc_u[i];
            out_h[slot_base + lt * cfg.rows + r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

kernel void solid_moe_mega_down_reduce_sgmm8(
    constant MegaMoeParams& cfg    [[buffer(0)]],
    constant MegaExpertDesc* descs [[buffer(1)]],
    device const float*    h_in    [[buffer(2)]],
    device float*          out_y   [[buffer(3)]],
    device const uint*     c0      [[buffer(4)]],
    device const uint*     c1      [[buffer(5)]],
    device const uint*     c2      [[buffer(6)]],
    device const uint*     c3      [[buffer(7)]],
    device const uint*     c4      [[buffer(8)]],
    device const uint*     c5      [[buffer(9)]],
    device const uint*     c6      [[buffer(10)]],
    device const uint*     c7      [[buffer(11)]],
    device const uint*     c_scr   [[buffer(12)]],
    constant float*        tok_w   [[buffer(13)]],
    uint3 wg_id                    [[threadgroup_position_in_grid]],
    uint  lid                      [[thread_index_in_threadgroup]],
    uint  sg_id                    [[simdgroup_index_in_threadgroup]]
) {
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const bool t_valid = t_load < cfg.batch_size;

    threadgroup half sw[32u * SW_STRIDE_H];
    threadgroup half sx[8u * SX_STRIDE_H];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_H;

    for (uint e = 0u; e < cfg.n_experts; ++e) {
        const MegaExpertDesc dsc = descs[e];
        device const uint* slab_u32 = select_mega_chunk(dsc.chunk_idx, c0, c1, c2, c3, c4, c5, c6, c7, c_scr);
        const float rw = t_valid ? tok_w[e * 8u + t_load] : 0.0f;
        const uint h_tok_base = (dsc.slot_idx * cfg.batch_size + (t_valid ? t_load : 0u)) * cfg.cols;

        if (dsc.tier == 0u) {
            const uint bpr = cfg.cols >> 5u;
            const uint row_blk_base = (r_valid ? grow : 0u) * bpr;
            for (uint blk = 0u; blk < bpr; ++blk) {
                {
                    uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                    if (rw != 0.0f) {
                        uint xi = h_tok_base + (blk << 5u) + (c_pair << 1u);
                        sx[dst] = clamp_half(h_in[xi] * rw);
                        sx[dst + 1u] = clamp_half(h_in[xi + 1u] * rw);
                    } else {
                        sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                    }
                }
                {
                    uint dst = r_load * SW_STRIDE_H + (w_load << 2u);
                    if (r_valid) {
                        uint b5 = dsc.down_off + (row_blk_base + blk) * 5u;
                        half sc = half(as_type<float>(slab_u32[b5]));
                        uint p = slab_u32[b5 + 1u + w_load];
                        sw[dst + 0u]  = (half((p)       & 0xFu) - 8.0h) * sc;
                        sw[dst + 1u]  = (half((p >> 8)  & 0xFu) - 8.0h) * sc;
                        sw[dst + 2u]  = (half((p >> 16) & 0xFu) - 8.0h) * sc;
                        sw[dst + 3u]  = (half((p >> 24) & 0xFu) - 8.0h) * sc;
                        sw[dst + 16u] = (half((p >> 4)  & 0xFu) - 8.0h) * sc;
                        sw[dst + 17u] = (half((p >> 12) & 0xFu) - 8.0h) * sc;
                        sw[dst + 18u] = (half((p >> 20) & 0xFu) - 8.0h) * sc;
                        sw[dst + 19u] = (half((p >> 28) & 0xFu) - 8.0h) * sc;
                    } else {
                        sw[dst] = 0.0h; sw[dst+1u] = 0.0h; sw[dst+2u] = 0.0h; sw[dst+3u] = 0.0h;
                        sw[dst+16u] = 0.0h; sw[dst+17u] = 0.0h; sw[dst+18u] = 0.0h; sw[dst+19u] = 0.0h;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 ma, mb;
                    simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                    simdgroup_load(mb, &sx[kk],              SX_STRIDE_H, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(mc, ma, mb, mc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else if (dsc.tier == 1u) {
            const uint bpr = cfg.cols >> 6u;
            const uint row_blk_base = (r_valid ? grow : 0u) * bpr;
            for (uint blk = 0u; blk < bpr; ++blk) {
                const uint b7 = dsc.down_off + (row_blk_base + blk) * 7u;
                half sc = 0.0h, mn = 0.0h;
                if (r_valid) {
                    half2 sm = as_type<half2>(slab_u32[b7]);
                    sc = sm.x; mn = sm.y;
                }
                #pragma unroll
                for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                    {
                        uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                        if (rw != 0.0f) {
                            uint xi = h_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                            sx[dst] = clamp_half(h_in[xi] * rw);
                            sx[dst + 1u] = clamp_half(h_in[xi + 1u] * rw);
                        } else {
                            sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                        }
                    }
                    {
                        uint dst = r_load * SW_STRIDE_H + (w_load << 3u);
                        if (r_valid) {
                            uint lo16 = slab_u32[b7 + 1u + (half_idx << 1u) + (w_load >> 1u)] >> ((w_load & 1u) << 4u);
                            uint hi8  = slab_u32[b7 + 5u + half_idx] >> (w_load << 3u);
                            sw[dst + 0u] = fma(half(((lo16)        & 3u) | (((hi8)       & 1u) << 2u)), sc, mn);
                            sw[dst + 1u] = fma(half(((lo16 >> 2u)  & 3u) | (((hi8 >> 1u) & 1u) << 2u)), sc, mn);
                            sw[dst + 2u] = fma(half(((lo16 >> 4u)  & 3u) | (((hi8 >> 2u) & 1u) << 2u)), sc, mn);
                            sw[dst + 3u] = fma(half(((lo16 >> 6u)  & 3u) | (((hi8 >> 3u) & 1u) << 2u)), sc, mn);
                            sw[dst + 4u] = fma(half(((lo16 >> 8u)  & 3u) | (((hi8 >> 4u) & 1u) << 2u)), sc, mn);
                            sw[dst + 5u] = fma(half(((lo16 >> 10u) & 3u) | (((hi8 >> 5u) & 1u) << 2u)), sc, mn);
                            sw[dst + 6u] = fma(half(((lo16 >> 12u) & 3u) | (((hi8 >> 6u) & 1u) << 2u)), sc, mn);
                            sw[dst + 7u] = fma(half(((lo16 >> 14u) & 3u) | (((hi8 >> 7u) & 1u) << 2u)), sc, mn);
                        } else {
                            for (uint k = 0u; k < 8u; ++k) sw[dst + k] = 0.0h;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 ma, mb;
                        simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                        simdgroup_load(mb, &sx[kk],              SX_STRIDE_H, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mc, ma, mb, mc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        } else {
            const uint bpr = cfg.cols >> 6u;
            const uint row_blk_base = (r_valid ? grow : 0u) * bpr;
            for (uint blk = 0u; blk < bpr; ++blk) {
                const uint b5 = dsc.down_off + (row_blk_base + blk) * 5u;
                half sc = 0.0h, mn = 0.0h;
                if (r_valid) {
                    half2 sm = as_type<half2>(slab_u32[b5]);
                    sc = sm.x; mn = sm.y;
                }
                #pragma unroll
                for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                    {
                        uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                        if (rw != 0.0f) {
                            uint xi = h_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                            sx[dst] = clamp_half(h_in[xi] * rw);
                            sx[dst + 1u] = clamp_half(h_in[xi + 1u] * rw);
                        } else {
                            sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                        }
                    }
                    {
                        uint dst = r_load * SW_STRIDE_H + (w_load << 3u);
                        if (r_valid) {
                            uint bits = slab_u32[b5 + 1u + (half_idx << 1u) + (w_load >> 1u)] >> ((w_load & 1u) << 4u);
                            sw[dst + 0u] = fma(half((bits)        & 3u), sc, mn);
                            sw[dst + 1u] = fma(half((bits >> 2u)  & 3u), sc, mn);
                            sw[dst + 2u] = fma(half((bits >> 4u)  & 3u), sc, mn);
                            sw[dst + 3u] = fma(half((bits >> 6u)  & 3u), sc, mn);
                            sw[dst + 4u] = fma(half((bits >> 8u)  & 3u), sc, mn);
                            sw[dst + 5u] = fma(half((bits >> 10u) & 3u), sc, mn);
                            sw[dst + 6u] = fma(half((bits >> 12u) & 3u), sc, mn);
                            sw[dst + 7u] = fma(half((bits >> 14u) & 3u), sc, mn);
                        } else {
                            for (uint k = 0u; k < 8u; ++k) sw[dst + k] = 0.0h;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma unroll
                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        simdgroup_half8x8 ma, mb;
                        simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                        simdgroup_load(mb, &sx[kk],              SX_STRIDE_H, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(mc, ma, mb, mc);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        if (r < cfg.rows && lt < cfg.batch_size) {
            out_y[lt * cfg.rows + r] += sc_out[i];
        }
    }
}

// ===========================================================================
// 2E. Sommelier v9 Progressive Bit-Plane (`PBP4_G64`) Mega-Batched MoE Kernels
//     Executes mixed Level-2 (2.50bpp), Level-3 (3.50bpp), and Level-4 (4.50bpp)
//     experts from separate O(1) plane pools (zero-copy promote & zero-I/O demote!).
// ===========================================================================

kernel void solid_moe_pbp4_mega_gate_up_silu_1tok(
    constant Pbp4MegaParams& cfg       [[buffer(0)]],
    constant Pbp4MegaExpertDesc* descs [[buffer(1)]],
    device const float4*   x_f4        [[buffer(2)]],
    device float*          out_h       [[buffer(3)]],
    device const uint*     p2_c0       [[buffer(4)]],
    device const uint*     p2_c1       [[buffer(5)]],
    device const uint*     p2_c2       [[buffer(6)]],
    device const uint*     p2_c3       [[buffer(7)]],
    device const uint*     p2_scr      [[buffer(8)]],
    device const uint*     p3_c0       [[buffer(9)]],
    device const uint*     p3_c1       [[buffer(10)]],
    device const uint*     p3_scr      [[buffer(11)]],
    device const uint*     p4_c0       [[buffer(12)]],
    device const uint*     p4_c1       [[buffer(13)]],
    device const uint*     p4_scr      [[buffer(14)]],
    uint3 wg_id                        [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]]
) {
    const uint e = wg_id.z;
    if (e >= cfg.n_experts) return;
    const Pbp4MegaExpertDesc dsc = descs[e];
    device const uint* p2 = select_pbp4_p2(dsc.p2_chunk, p2_c0, p2_c1, p2_c2, p2_c3, p2_scr);
    device const uint* p3 = select_pbp4_delta(dsc.p3_chunk, p3_c0, p3_c1, p3_scr);
    device const uint* p4 = select_pbp4_delta(dsc.p4_chunk, p4_c0, p4_c1, p4_scr);
    const float g2 = as_type<float>(cfg.gamma_q2_bits);
    const float g3 = as_type<float>(cfg.gamma_q3_bits);

    const uint row_in_wg = lid >> 4u;
    const uint lane = lid & 15u;
    const uint row = wg_id.x * 8u + row_in_wg;
    const uint bpr = cfg.cols >> 6u;
    const uint x_tok_f4 = (dsc.sole_tok * cfg.cols) >> 2u;
    float g_acc = 0.0f;
    float u_acc = 0.0f;
    if (row < cfg.rows) {
        const uint rb = row * bpr;
        const uint g2_row = dsc.p2_gate_off + rb * 5u;
        const uint u2_row = dsc.p2_up_off   + rb * 5u;
        const uint g3_row = dsc.p3_gate_off + rb * 2u;
        const uint u3_row = dsc.p3_up_off   + rb * 2u;
        const uint g4_row = dsc.p4_gate_off + rb * 2u;
        const uint u4_row = dsc.p4_up_off   + rb * 2u;

        for (uint b = lane; b < bpr; b += 16u) {
            uint xb4 = x_tok_f4 + (b << 4u);
            uint gb5 = g2_row + b * 5u;
            uint ub5 = u2_row + b * 5u;
            half2 gsm = as_type<half2>(p2[gb5]);
            half2 usm = as_type<half2>(p2[ub5]);
            float gsc = float(gsm.x), gmn = float(gsm.y);
            float usc = float(usm.x), umn = float(usm.y);

            uint gb1_0 = 0u, gb1_1 = 0u, ub1_0 = 0u, ub1_1 = 0u;
            if (dsc.level >= 3u) {
                gb1_0 = p3[g3_row + b * 2u]; gb1_1 = p3[g3_row + b * 2u + 1u];
                ub1_0 = p3[u3_row + b * 2u]; ub1_1 = p3[u3_row + b * 2u + 1u];
            }
            uint gb0_0 = 0u, gb0_1 = 0u, ub0_0 = 0u, ub0_1 = 0u;
            if (dsc.level >= 4u) {
                gb0_0 = p4[g4_row + b * 2u]; gb0_1 = p4[g4_row + b * 2u + 1u];
                ub0_0 = p4[u4_row + b * 2u]; ub0_1 = p4[u4_row + b * 2u + 1u];
            }

            float g_msb = 0.0f, u_msb = 0.0f;
            float g_b1 = 0.0f, u_b1 = 0.0f;
            float g_b0 = 0.0f, u_b0 = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                uint base = xb4 + (w << 2u);
                float4 x0 = x_f4[base], x1 = x_f4[base + 1u], x2 = x_f4[base + 2u], x3 = x_f4[base + 3u];
                float4 xs = (x0 + x1) + (x2 + x3);
                xsum += (xs.x + xs.y) + (xs.z + xs.w);
                g_msb += dot_q2_word_f4(p2[gb5 + 1u + w], x0, x1, x2, x3);
                u_msb += dot_q2_word_f4(p2[ub5 + 1u + w], x0, x1, x2, x3);
                if (dsc.level >= 3u) {
                    uint sh = (w & 1u) << 4u;
                    g_b1 += dot_1bit_word_f4(((w < 2u) ? gb1_0 : gb1_1) >> sh, x0, x1, x2, x3);
                    u_b1 += dot_1bit_word_f4(((w < 2u) ? ub1_0 : ub1_1) >> sh, x0, x1, x2, x3);
                    if (dsc.level >= 4u) {
                        g_b0 += dot_1bit_word_f4(((w < 2u) ? gb0_0 : gb0_1) >> sh, x0, x1, x2, x3);
                        u_b0 += dot_1bit_word_f4(((w < 2u) ? ub0_0 : ub0_1) >> sh, x0, x1, x2, x3);
                    }
                }
            }
            if (dsc.level <= 2u) {
                g_acc += (4.0f * g2 * gsc) * g_msb + (gmn + gsc * (7.5f - 6.0f * g2)) * xsum;
                u_acc += (4.0f * g2 * usc) * u_msb + (umn + usc * (7.5f - 6.0f * g2)) * xsum;
            } else if (dsc.level == 3u) {
                g_acc += (g3 * gsc) * (4.0f * g_msb + 2.0f * g_b1) + (gmn + gsc * (7.5f - 7.0f * g3)) * xsum;
                u_acc += (g3 * usc) * (4.0f * u_msb + 2.0f * u_b1) + (umn + usc * (7.5f - 7.0f * g3)) * xsum;
            } else {
                g_acc += gsc * (4.0f * g_msb + 2.0f * g_b1 + g_b0) + gmn * xsum;
                u_acc += usc * (4.0f * u_msb + 2.0f * u_b1 + u_b0) + umn * xsum;
            }
        }
    }
    g_acc += simd_shuffle_xor(g_acc, 8u);
    g_acc += simd_shuffle_xor(g_acc, 4u);
    g_acc += simd_shuffle_xor(g_acc, 2u);
    g_acc += simd_shuffle_xor(g_acc, 1u);
    u_acc += simd_shuffle_xor(u_acc, 8u);
    u_acc += simd_shuffle_xor(u_acc, 4u);
    u_acc += simd_shuffle_xor(u_acc, 2u);
    u_acc += simd_shuffle_xor(u_acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        out_h[dsc.slot_idx * cfg.rows + row] = (g_acc / (1.0f + exp(-g_acc))) * u_acc;
    }
}

kernel void solid_moe_pbp4_mega_down_reduce_1tok(
    constant Pbp4MegaParams& cfg       [[buffer(0)]],
    constant Pbp4MegaExpertDesc* descs [[buffer(1)]],
    device const float4*   h_f4        [[buffer(2)]],
    device float*          out_y       [[buffer(3)]],
    device const uint*     p2_c0       [[buffer(4)]],
    device const uint*     p2_c1       [[buffer(5)]],
    device const uint*     p2_c2       [[buffer(6)]],
    device const uint*     p2_c3       [[buffer(7)]],
    device const uint*     p2_scr      [[buffer(8)]],
    device const uint*     p3_c0       [[buffer(9)]],
    device const uint*     p3_c1       [[buffer(10)]],
    device const uint*     p3_scr      [[buffer(11)]],
    device const uint*     p4_c0       [[buffer(12)]],
    device const uint*     p4_c1       [[buffer(13)]],
    device const uint*     p4_scr      [[buffer(14)]],
    uint3 wg_id                        [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]]
) {
    const uint tok = wg_id.y;
    if (tok >= cfg.batch_size) return;
    const uint row_in_wg = lid >> 3u;
    const uint lane = lid & 7u;
    const uint row = wg_id.x * 16u + row_in_wg;
    const uint bpr = cfg.cols >> 6u;
    const float g2 = as_type<float>(cfg.gamma_q2_bits);
    const float g3 = as_type<float>(cfg.gamma_q3_bits);
    float total_acc = 0.0f;
    if (row < cfg.rows) {
        const uint rb = row * bpr;
        for (uint e = 0u; e < cfg.n_experts; ++e) {
            const Pbp4MegaExpertDesc dsc = descs[e];
            if (dsc.sole_tok != tok) continue;
            device const uint* p2 = select_pbp4_p2(dsc.p2_chunk, p2_c0, p2_c1, p2_c2, p2_c3, p2_scr);
            device const uint* p3 = select_pbp4_delta(dsc.p3_chunk, p3_c0, p3_c1, p3_scr);
            device const uint* p4 = select_pbp4_delta(dsc.p4_chunk, p4_c0, p4_c1, p4_scr);
            const uint h_base4 = (dsc.slot_idx * cfg.cols) >> 2u;
            const uint r2 = dsc.p2_down_off + rb * 5u;
            const uint r3 = dsc.p3_down_off + rb * 2u;
            const uint r4 = dsc.p4_down_off + rb * 2u;
            float acc = 0.0f;
            for (uint b = lane; b < bpr; b += 8u) {
                uint b5 = r2 + b * 5u;
                half2 sm = as_type<half2>(p2[b5]);
                float sc = float(sm.x), mn = float(sm.y);
                uint b1_0 = 0u, b1_1 = 0u, b0_0 = 0u, b0_1 = 0u;
                if (dsc.level >= 3u) {
                    b1_0 = p3[r3 + b * 2u]; b1_1 = p3[r3 + b * 2u + 1u];
                    if (dsc.level >= 4u) {
                        b0_0 = p4[r4 + b * 2u]; b0_1 = p4[r4 + b * 2u + 1u];
                    }
                }
                uint xb4 = h_base4 + (b << 4u);
                float q_msb = 0.0f, q_b1 = 0.0f, q_b0 = 0.0f, xsum = 0.0f;
                #pragma unroll
                for (uint w = 0u; w < 4u; ++w) {
                    uint base = xb4 + (w << 2u);
                    float4 x0 = h_f4[base], x1 = h_f4[base + 1u], x2 = h_f4[base + 2u], x3 = h_f4[base + 3u];
                    float4 xs = (x0 + x1) + (x2 + x3);
                    xsum += (xs.x + xs.y) + (xs.z + xs.w);
                    q_msb += dot_q2_word_f4(p2[b5 + 1u + w], x0, x1, x2, x3);
                    if (dsc.level >= 3u) {
                        uint sh = (w & 1u) << 4u;
                        q_b1 += dot_1bit_word_f4(((w < 2u) ? b1_0 : b1_1) >> sh, x0, x1, x2, x3);
                        if (dsc.level >= 4u) {
                            q_b0 += dot_1bit_word_f4(((w < 2u) ? b0_0 : b0_1) >> sh, x0, x1, x2, x3);
                        }
                    }
                }
                if (dsc.level <= 2u) {
                    acc += (4.0f * g2 * sc) * q_msb + (mn + sc * (7.5f - 6.0f * g2)) * xsum;
                } else if (dsc.level == 3u) {
                    acc += (g3 * sc) * (4.0f * q_msb + 2.0f * q_b1) + (mn + sc * (7.5f - 7.0f * g3)) * xsum;
                } else {
                    acc += sc * (4.0f * q_msb + 2.0f * q_b1 + q_b0) + mn * xsum;
                }
            }
            total_acc += acc * as_type<float>(dsc.scale_bits);
        }
    }
    total_acc += simd_shuffle_xor(total_acc, 4u);
    total_acc += simd_shuffle_xor(total_acc, 2u);
    total_acc += simd_shuffle_xor(total_acc, 1u);
    if (lane == 0u && row < cfg.rows) {
        out_y[tok * cfg.rows + row] += total_acc;
    }
}

kernel void solid_moe_pbp4_mega_gate_up_silu_sgmm8(
    constant Pbp4MegaParams& cfg       [[buffer(0)]],
    constant Pbp4MegaExpertDesc* descs [[buffer(1)]],
    device const float*    x           [[buffer(2)]],
    device float*          out_h       [[buffer(3)]],
    device const uint*     p2_c0       [[buffer(4)]],
    device const uint*     p2_c1       [[buffer(5)]],
    device const uint*     p2_c2       [[buffer(6)]],
    device const uint*     p2_c3       [[buffer(7)]],
    device const uint*     p2_scr      [[buffer(8)]],
    device const uint*     p3_c0       [[buffer(9)]],
    device const uint*     p3_c1       [[buffer(10)]],
    device const uint*     p3_scr      [[buffer(11)]],
    device const uint*     p4_c0       [[buffer(12)]],
    device const uint*     p4_c1       [[buffer(13)]],
    device const uint*     p4_scr      [[buffer(14)]],
    uint3 wg_id                        [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]]
) {
    const uint e = wg_id.z;
    if (e >= cfg.n_experts) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;
    const Pbp4MegaExpertDesc dsc = descs[e];
    device const uint* p2 = select_pbp4_p2(dsc.p2_chunk, p2_c0, p2_c1, p2_c2, p2_c3, p2_scr);
    device const uint* p3 = select_pbp4_delta(dsc.p3_chunk, p3_c0, p3_c1, p3_scr);
    device const uint* p4 = select_pbp4_delta(dsc.p4_chunk, p4_c0, p4_c1, p4_scr);
    const float g2 = as_type<float>(cfg.gamma_q2_bits);
    const float g3 = as_type<float>(cfg.gamma_q3_bits);

    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const bool t_valid = t_load < cfg.batch_size;
    const uint x_tok_base = (t_valid ? t_load : 0u) * cfg.cols;

    threadgroup half sw_g[32u * SW_STRIDE_H];
    threadgroup half sw_u[32u * SW_STRIDE_H];
    threadgroup half sx[8u * SX_STRIDE_H];
    threadgroup float sc_g[32u * 8u];
    threadgroup float sc_u[32u * 8u];

    simdgroup_float8x8 mc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_H;
    const uint bpr = cfg.cols >> 6u;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    for (uint blk = 0u; blk < bpr; ++blk) {
        const uint bi = row_blk_base + blk;
        const uint gb5 = dsc.p2_gate_off + bi * 5u;
        const uint ub5 = dsc.p2_up_off   + bi * 5u;
        const uint gb2_3 = dsc.p3_gate_off + bi * 2u;
        const uint ub2_3 = dsc.p3_up_off   + bi * 2u;
        const uint gb2_4 = dsc.p4_gate_off + bi * 2u;
        const uint ub2_4 = dsc.p4_up_off   + bi * 2u;
        float gs_eff = 0.0f, gm_eff = 0.0f, us_eff = 0.0f, um_eff = 0.0f;
        if (r_valid) {
            half2 gsm = as_type<half2>(p2[gb5]);
            half2 usm = as_type<half2>(p2[ub5]);
            float gsc = float(gsm.x), gmn = float(gsm.y);
            float usc = float(usm.x), umn = float(usm.y);
            if (dsc.level <= 2u) {
                gs_eff = 4.0f * g2 * gsc; gm_eff = gmn + gsc * (7.5f - 6.0f * g2);
                us_eff = 4.0f * g2 * usc; um_eff = umn + usc * (7.5f - 6.0f * g2);
            } else if (dsc.level == 3u) {
                gs_eff = g3 * gsc; gm_eff = gmn + gsc * (7.5f - 7.0f * g3);
                us_eff = g3 * usc; um_eff = umn + usc * (7.5f - 7.0f * g3);
            } else {
                gs_eff = gsc; gm_eff = gmn;
                us_eff = usc; um_eff = umn;
            }
        }
        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            {
                uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                if (t_valid) {
                    uint xi = x_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                    sx[dst] = clamp_half(x[xi]); sx[dst + 1u] = clamp_half(x[xi + 1u]);
                } else {
                    sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                }
            }
            {
                uint dst = r_load * SW_STRIDE_H + (w_load << 3u);
                if (r_valid) {
                    uint w_off = 1u + (half_idx << 1u) + (w_load >> 1u);
                    uint lo_sh = (w_load & 1u) << 4u;
                    uint hi_sh = w_load << 3u;
                    uint gmsb = p2[gb5 + w_off] >> lo_sh;
                    uint umsb = p2[ub5 + w_off] >> lo_sh;
                    if (dsc.level <= 2u) {
                        #pragma unroll
                        for (uint k = 0u; k < 8u; ++k) {
                            sw_g[dst + k] = half(fma(float((gmsb >> (k << 1u)) & 3u), gs_eff, gm_eff));
                            sw_u[dst + k] = half(fma(float((umsb >> (k << 1u)) & 3u), us_eff, um_eff));
                        }
                    } else if (dsc.level == 3u) {
                        uint gb1 = p3[gb2_3 + half_idx] >> hi_sh;
                        uint ub1 = p3[ub2_3 + half_idx] >> hi_sh;
                        #pragma unroll
                        for (uint k = 0u; k < 8u; ++k) {
                            uint gq = (((gmsb >> (k << 1u)) & 3u) << 2u) | (((gb1 >> k) & 1u) << 1u);
                            uint uq = (((umsb >> (k << 1u)) & 3u) << 2u) | (((ub1 >> k) & 1u) << 1u);
                            sw_g[dst + k] = half(fma(float(gq), gs_eff, gm_eff));
                            sw_u[dst + k] = half(fma(float(uq), us_eff, um_eff));
                        }
                    } else {
                        uint gb1 = p3[gb2_3 + half_idx] >> hi_sh;
                        uint ub1 = p3[ub2_3 + half_idx] >> hi_sh;
                        uint gb0 = p4[gb2_4 + half_idx] >> hi_sh;
                        uint ub0 = p4[ub2_4 + half_idx] >> hi_sh;
                        #pragma unroll
                        for (uint k = 0u; k < 8u; ++k) {
                            uint gq = (((gmsb >> (k << 1u)) & 3u) << 2u) | (((gb1 >> k) & 1u) << 1u) | ((gb0 >> k) & 1u);
                            uint uq = (((umsb >> (k << 1u)) & 3u) << 2u) | (((ub1 >> k) & 1u) << 1u) | ((ub0 >> k) & 1u);
                            sw_g[dst + k] = half(fma(float(gq), gs_eff, gm_eff));
                            sw_u[dst + k] = half(fma(float(uq), us_eff, um_eff));
                        }
                    }
                } else {
                    for (uint k = 0u; k < 8u; ++k) { sw_g[dst + k] = 0.0h; sw_u[dst + k] = 0.0h; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ma_g, ma_u, mb;
                simdgroup_load(mb,   &sx[kk],                SX_STRIDE_H, ulong2(0, 0), true);
                simdgroup_load(ma_g, &sw_g[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                simdgroup_load(ma_u, &sw_u[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(mc_g, ma_g, mb, mc_g);
                simdgroup_multiply_accumulate(mc_u, ma_u, mb, mc_u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(mc_g, &sc_g[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    simdgroup_store(mc_u, &sc_u[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint slot_base = dsc.slot_idx * cfg.batch_size * cfg.rows;
    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        if (r < cfg.rows && lt < cfg.batch_size) {
            float gv = sc_g[i];
            float uv = sc_u[i];
            out_h[slot_base + lt * cfg.rows + r] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

kernel void solid_moe_pbp4_mega_down_reduce_sgmm8(
    constant Pbp4MegaParams& cfg       [[buffer(0)]],
    constant Pbp4MegaExpertDesc* descs [[buffer(1)]],
    device const float*    h_in        [[buffer(2)]],
    device float*          out_y       [[buffer(3)]],
    device const uint*     p2_c0       [[buffer(4)]],
    device const uint*     p2_c1       [[buffer(5)]],
    device const uint*     p2_c2       [[buffer(6)]],
    device const uint*     p2_c3       [[buffer(7)]],
    device const uint*     p2_scr      [[buffer(8)]],
    device const uint*     p3_c0       [[buffer(9)]],
    device const uint*     p3_c1       [[buffer(10)]],
    device const uint*     p3_scr      [[buffer(11)]],
    device const uint*     p4_c0       [[buffer(12)]],
    device const uint*     p4_c1       [[buffer(13)]],
    device const uint*     p4_scr      [[buffer(14)]],
    constant float*        tok_w       [[buffer(15)]],
    uint3 wg_id                        [[threadgroup_position_in_grid]],
    uint  lid                          [[thread_index_in_threadgroup]],
    uint  sg_id                        [[simdgroup_index_in_threadgroup]]
) {
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;
    const float g2 = as_type<float>(cfg.gamma_q2_bits);
    const float g3 = as_type<float>(cfg.gamma_q3_bits);

    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const bool t_valid = t_load < cfg.batch_size;

    threadgroup half sw[32u * SW_STRIDE_H];
    threadgroup half sx[8u * SX_STRIDE_H];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_H;
    const uint bpr = cfg.cols >> 6u;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    for (uint e = 0u; e < cfg.n_experts; ++e) {
        const Pbp4MegaExpertDesc dsc = descs[e];
        device const uint* p2 = select_pbp4_p2(dsc.p2_chunk, p2_c0, p2_c1, p2_c2, p2_c3, p2_scr);
        device const uint* p3 = select_pbp4_delta(dsc.p3_chunk, p3_c0, p3_c1, p3_scr);
        device const uint* p4 = select_pbp4_delta(dsc.p4_chunk, p4_c0, p4_c1, p4_scr);
        const float rw = t_valid ? tok_w[e * 8u + t_load] : 0.0f;
        const uint h_tok_base = (dsc.slot_idx * cfg.batch_size + (t_valid ? t_load : 0u)) * cfg.cols;

        for (uint blk = 0u; blk < bpr; ++blk) {
            const uint bi = row_blk_base + blk;
            const uint b5 = dsc.p2_down_off + bi * 5u;
            const uint b2_3 = dsc.p3_down_off + bi * 2u;
            const uint b2_4 = dsc.p4_down_off + bi * 2u;
            float s_eff = 0.0f, m_eff = 0.0f;
            if (r_valid) {
                half2 sm = as_type<half2>(p2[b5]);
                float sc = float(sm.x), mn = float(sm.y);
                if (dsc.level <= 2u) {
                    s_eff = 4.0f * g2 * sc; m_eff = mn + sc * (7.5f - 6.0f * g2);
                } else if (dsc.level == 3u) {
                    s_eff = g3 * sc; m_eff = mn + sc * (7.5f - 7.0f * g3);
                } else {
                    s_eff = sc; m_eff = mn;
                }
            }
            #pragma unroll
            for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                {
                    uint dst = t_load * SX_STRIDE_H + (c_pair << 1u);
                    if (rw != 0.0f) {
                        uint xi = h_tok_base + (blk << 6u) + (half_idx << 5u) + (c_pair << 1u);
                        sx[dst] = clamp_half(h_in[xi] * rw);
                        sx[dst + 1u] = clamp_half(h_in[xi + 1u] * rw);
                    } else {
                        sx[dst] = 0.0h; sx[dst + 1u] = 0.0h;
                    }
                }
                {
                    uint dst = r_load * SW_STRIDE_H + (w_load << 3u);
                    if (r_valid) {
                        uint w_off = 1u + (half_idx << 1u) + (w_load >> 1u);
                        uint lo_sh = (w_load & 1u) << 4u;
                        uint hi_sh = w_load << 3u;
                        uint msb = p2[b5 + w_off] >> lo_sh;
                        if (dsc.level <= 2u) {
                            #pragma unroll
                            for (uint k = 0u; k < 8u; ++k) {
                                sw[dst + k] = half(fma(float((msb >> (k << 1u)) & 3u), s_eff, m_eff));
                            }
                        } else if (dsc.level == 3u) {
                            uint b1 = p3[b2_3 + half_idx] >> hi_sh;
                            #pragma unroll
                            for (uint k = 0u; k < 8u; ++k) {
                                uint q = (((msb >> (k << 1u)) & 3u) << 2u) | (((b1 >> k) & 1u) << 1u);
                                sw[dst + k] = half(fma(float(q), s_eff, m_eff));
                            }
                        } else {
                            uint b1 = p3[b2_3 + half_idx] >> hi_sh;
                            uint b0 = p4[b2_4 + half_idx] >> hi_sh;
                            #pragma unroll
                            for (uint k = 0u; k < 8u; ++k) {
                                uint q = (((msb >> (k << 1u)) & 3u) << 2u) | (((b1 >> k) & 1u) << 1u) | ((b0 >> k) & 1u);
                                sw[dst + k] = half(fma(float(q), s_eff, m_eff));
                            }
                        }
                    } else {
                        for (uint k = 0u; k < 8u; ++k) sw[dst + k] = 0.0h;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_half8x8 ma, mb;
                    simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_H, ulong2(0, 0), false);
                    simdgroup_load(mb, &sx[kk],              SX_STRIDE_H, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(mc, ma, mb, mc);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        if (r < cfg.rows && lt < cfg.batch_size) {
            out_y[lt * cfg.rows + r] += sc_out[i];
        }
    }
}

kernel void solid_matmul_q4_0_slab_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uint*     qs_u32    [[buffer(1)]],
    device const float*    scales    [[buffer(2)]],
    device const float*    x         [[buffer(3)]],
    device float*          out_y     [[buffer(4)]],
    device const float*    tok_w     [[buffer(5)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 5u;
    const uint r_load = lid >> 2u;
    const uint w_load = lid & 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        {
            uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
            if (t_valid) {
                uint xi = x_tok_base + (blk << 5u) + (c_pair << 1u);
                sx[dst]      = x[xi];
                sx[dst + 1u] = x[xi + 1u];
            } else {
                sx[dst]      = 0.0f;
                sx[dst + 1u] = 0.0f;
            }
        }
        {
            uint dst = r_load * SW_STRIDE_F + (w_load << 2u);
            if (r_valid) {
                uint bi = cfg.block_offset + row_blk_base + blk;
                uint p = qs_u32[(bi << 2u) + w_load];
                float sc = scales[bi];
                sw[dst + 0u]  = (float((p)       & 0xFu) - 8.0f) * sc;
                sw[dst + 1u]  = (float((p >> 8)  & 0xFu) - 8.0f) * sc;
                sw[dst + 2u]  = (float((p >> 16) & 0xFu) - 8.0f) * sc;
                sw[dst + 3u]  = (float((p >> 24) & 0xFu) - 8.0f) * sc;
                sw[dst + 16u] = (float((p >> 4)  & 0xFu) - 8.0f) * sc;
                sw[dst + 17u] = (float((p >> 12) & 0xFu) - 8.0f) * sc;
                sw[dst + 18u] = (float((p >> 20) & 0xFu) - 8.0f) * sc;
                sw[dst + 19u] = (float((p >> 28) & 0xFu) - 8.0f) * sc;
            } else {
                sw[dst + 0u]  = 0.0f; sw[dst + 1u]  = 0.0f;
                sw[dst + 2u]  = 0.0f; sw[dst + 3u]  = 0.0f;
                sw[dst + 16u] = 0.0f; sw[dst + 17u] = 0.0f;
                sw[dst + 18u] = 0.0f; sw[dst + 19u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(mb, &sx[kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            float rw = tok_w[t];
            if (rw != 0.0f) {
                uint idx = t * cfg.total_rows + cfg.out_offset + r;
                if (cfg.add_residual != 0u) {
                    out_y[idx] += sc_out[i] * rw;
                } else {
                    out_y[idx] = sc_out[i] * rw;
                }
            }
        }
    }
}

// ===========================================================================
// 3. Q8_0 SoA Hardware simdgroup_matrix GEMM (LM Head / Q8 layers, 32x8 & 32x32)
// ===========================================================================

kernel void solid_matmul_q8_0_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const uchar*    qs_u8     [[buffer(1)]],
    device const float*    scales    [[buffer(2)]],
    device const float*    x         [[buffer(3)]],
    device float*          out_y     [[buffer(4)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint bpr = cfg.cols >> 5u;
    const uint r_load = lid >> 2u;        // 0..31
    const uint c_grp  = (lid & 3u) << 3u; // 0, 8, 16, 24
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint row_blk_base = (r_valid ? grow : 0u) * bpr;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0u; blk < bpr; ++blk) {
        {
            uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
            if (t_valid) {
                uint xi = x_tok_base + (blk << 5u) + (c_pair << 1u);
                sx[dst]      = x[xi];
                sx[dst + 1u] = x[xi + 1u];
            } else {
                sx[dst]      = 0.0f;
                sx[dst + 1u] = 0.0f;
            }
        }
        {
            uint dst = r_load * SW_STRIDE_F + c_grp;
            if (r_valid) {
                uint bi = row_blk_base + blk;
                float sc = scales[bi];
                uint qbase = (bi << 5u) + c_grp;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    sw[dst + j] = (float(qs_u8[qbase + j]) - 128.0f) * sc;
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    sw[dst + j] = 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(mb, &sx[kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            uint idx = t * cfg.total_rows + cfg.out_offset + r;
            if (cfg.add_residual != 0u) {
                out_y[idx] += sc_out[i];
            } else {
                out_y[idx] = sc_out[i];
            }
        }
    }
}

// ===========================================================================
// 4. F16 Hardware simdgroup_matrix GEMM (32x8x32 and 32x32x32)
// ===========================================================================

kernel void solid_matmul_f16_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const half*     w         [[buffer(1)]],
    device const float*    x         [[buffer(2)]],
    device float*          out_y     [[buffer(3)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint r_load = lid >> 2u;
    const uint c_grp  = (lid & 3u) << 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint w_row_base = (r_valid ? grow : 0u) * cfg.cols;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < cfg.cols; k_base += 32u) {
        {
            uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
            uint col = k_base + (c_pair << 1u);
            if (t_valid && col + 1u < cfg.cols) {
                sx[dst]      = x[x_tok_base + col];
                sx[dst + 1u] = x[x_tok_base + col + 1u];
            } else if (t_valid && col < cfg.cols) {
                sx[dst]      = x[x_tok_base + col];
                sx[dst + 1u] = 0.0f;
            } else {
                sx[dst]      = 0.0f;
                sx[dst + 1u] = 0.0f;
            }
        }
        {
            uint dst = r_load * SW_STRIDE_F + c_grp;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint col = k_base + c_grp + j;
                sw[dst + j] = (r_valid && col < cfg.cols) ? float(w[w_row_base + col]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(mb, &sx[kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            uint idx = t * cfg.total_rows + cfg.out_offset + r;
            if (cfg.add_residual != 0u) {
                out_y[idx] += sc_out[i];
            } else {
                out_y[idx] = sc_out[i];
            }
        }
    }
}

// ===========================================================================
// 5. F32 Hardware simdgroup_matrix GEMM (32x8x32 and 32x32x32 — Exact FP32!)
// ===========================================================================

kernel void solid_matmul_f32_sgmm8(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const float*    w         [[buffer(1)]],
    device const float*    x         [[buffer(2)]],
    device float*          out_y     [[buffer(3)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 8u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint r_load = lid >> 2u;
    const uint c_grp  = (lid & 3u) << 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint w_row_base = (r_valid ? grow : 0u) * cfg.cols;

    const uint t_load = lid >> 4u;
    const uint c_pair = lid & 15u;
    const uint gtok = t0 + t_load;
    const bool t_valid = gtok < cfg.batch_size;
    const uint x_tok_base = (t_valid ? gtok : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[8u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 8u];

    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < cfg.cols; k_base += 32u) {
        {
            uint dst = t_load * SX_STRIDE_F + (c_pair << 1u);
            uint col = k_base + (c_pair << 1u);
            sx[dst]      = (t_valid && col < cfg.cols) ? x[x_tok_base + col] : 0.0f;
            sx[dst + 1u] = (t_valid && col + 1u < cfg.cols) ? x[x_tok_base + col + 1u] : 0.0f;
        }
        {
            uint dst = r_load * SW_STRIDE_F + c_grp;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint col = k_base + c_grp + j;
                sw[dst + j] = (r_valid && col < cfg.cols) ? w[w_row_base + col] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb;
            simdgroup_load(ma, &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(mb, &sx[kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc, ma, mb, mc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(mc, &sc_out[(sg_id * 8u) * 8u], 8u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 256u; i += 128u) {
        uint lr = i >> 3u;
        uint lt = i & 7u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            uint idx = t * cfg.total_rows + cfg.out_offset + r;
            if (cfg.add_residual != 0u) {
                out_y[idx] += sc_out[i];
            } else {
                out_y[idx] = sc_out[i];
            }
        }
    }
}

kernel void solid_matmul_f32_sgmm32(
    constant MatmulParams& cfg       [[buffer(0)]],
    device const float*    w         [[buffer(1)]],
    device const float*    x         [[buffer(2)]],
    device float*          out_y     [[buffer(3)]],
    uint3 wg_id                      [[threadgroup_position_in_grid]],
    uint  lid                        [[thread_index_in_threadgroup]],
    uint  sg_id                      [[simdgroup_index_in_threadgroup]]
) {
    const uint t0 = wg_id.y * 32u;
    if (t0 >= cfg.batch_size) return;
    const uint row_base_wg = wg_id.x * 32u;
    if (row_base_wg >= cfg.rows) return;

    const uint r_load = lid >> 2u;
    const uint c_grp  = (lid & 3u) << 3u;
    const uint grow = row_base_wg + r_load;
    const bool r_valid = grow < cfg.rows;
    const uint w_row_base = (r_valid ? grow : 0u) * cfg.cols;

    const uint tx_load = lid >> 2u;
    const uint gtok_x  = t0 + tx_load;
    const bool tx_valid = gtok_x < cfg.batch_size;
    const uint x_tok_base = (tx_valid ? gtok_x : 0u) * cfg.cols;

    threadgroup float sw[32u * SW_STRIDE_F];
    threadgroup float sx[32u * SX_STRIDE_F];
    threadgroup float sc_out[32u * 32u];

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_base = 0u; k_base < cfg.cols; k_base += 32u) {
        {
            uint dst = tx_load * SX_STRIDE_F + c_grp;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint col = k_base + c_grp + j;
                sx[dst + j] = (tx_valid && col < cfg.cols) ? x[x_tok_base + col] : 0.0f;
            }
        }
        {
            uint dst = r_load * SW_STRIDE_F + c_grp;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                uint col = k_base + c_grp + j;
                sw[dst + j] = (r_valid && col < cfg.cols) ? w[w_row_base + col] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint sg_row_off = (sg_id * 8u) * SW_STRIDE_F;
        #pragma unroll
        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 ma, mb0, mb1, mb2, mb3;
            simdgroup_load(ma,  &sw[sg_row_off + kk], SW_STRIDE_F, ulong2(0, 0), false);
            simdgroup_load(mb0, &sx[0u  * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_load(mb1, &sx[8u  * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_load(mb2, &sx[16u * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_load(mb3, &sx[24u * SX_STRIDE_F + kk], SX_STRIDE_F, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(mc0, ma, mb0, mc0);
            simdgroup_multiply_accumulate(mc1, ma, mb1, mc1);
            simdgroup_multiply_accumulate(mc2, ma, mb2, mc2);
            simdgroup_multiply_accumulate(mc3, ma, mb3, mc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint sg_out_base = (sg_id * 8u) * 32u;
    simdgroup_store(mc0, &sc_out[sg_out_base + 0u],  32u, ulong2(0, 0), false);
    simdgroup_store(mc1, &sc_out[sg_out_base + 8u],  32u, ulong2(0, 0), false);
    simdgroup_store(mc2, &sc_out[sg_out_base + 16u], 32u, ulong2(0, 0), false);
    simdgroup_store(mc3, &sc_out[sg_out_base + 24u], 32u, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lid; i < 1024u; i += 128u) {
        uint lr = i >> 5u;
        uint lt = i & 31u;
        uint r = row_base_wg + lr;
        uint t = t0 + lt;
        if (r < cfg.rows && t < cfg.batch_size) {
            uint idx = t * cfg.total_rows + cfg.out_offset + r;
            if (cfg.add_residual != 0u) {
                out_y[idx] += sc_out[i];
            } else {
                out_y[idx] = sc_out[i];
            }
        }
    }
}

// ===========================================================================
// 6. Supporting Transformer / Firewater / Absinthe Batch Kernels
//    (Enables encoding an ENTIRE forward pass in ONE MTLComputeCommandEncoder!)
// ===========================================================================

kernel void solid_embed_batch_q4_0(
    constant EmbedBatchParams& cfg [[buffer(0)]],
    device const uint*   tokens    [[buffer(1)]],
    device const uint4*  qs        [[buffer(2)]],
    device const float*  scales    [[buffer(3)]],
    device float*        out_x     [[buffer(4)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    uint b = gid.x;
    uint t = gid.y;
    if (b >= cfg.stride_per_row || t >= cfg.batch_size) return;
    uint tok_id = tokens[t];
    if (tok_id < cfg.chunk_row_start || tok_id >= cfg.chunk_row_start + cfg.chunk_rows) return;
    uint local_row = tok_id - cfg.chunk_row_start;
    uint bi = local_row * cfg.stride_per_row + b;
    float sc = scales[bi];
    uint4 q4 = qs[bi];
    uint xb = t * cfg.dim + (b << 5u);
    uint words[4] = { q4.x, q4.y, q4.z, q4.w };
    for (uint k = 0u; k < 4u; ++k) {
        uint p = words[k];
        uint j = k << 2u;
        out_x[xb + j]       = (float((p)       & 0xFu) - 8.0f) * sc;
        out_x[xb + j + 16u] = (float((p >> 4)  & 0xFu) - 8.0f) * sc;
        out_x[xb + j + 1u]  = (float((p >> 8)  & 0xFu) - 8.0f) * sc;
        out_x[xb + j + 17u] = (float((p >> 12) & 0xFu) - 8.0f) * sc;
        out_x[xb + j + 2u]  = (float((p >> 16) & 0xFu) - 8.0f) * sc;
        out_x[xb + j + 18u] = (float((p >> 20) & 0xFu) - 8.0f) * sc;
        out_x[xb + j + 3u]  = (float((p >> 24) & 0xFu) - 8.0f) * sc;
        out_x[xb + j + 19u] = (float((p >> 28) & 0xFu) - 8.0f) * sc;
    }
}

kernel void solid_embed_batch_f16(
    constant EmbedBatchParams& cfg [[buffer(0)]],
    device const uint*  tokens     [[buffer(1)]],
    device const half*  weights    [[buffer(2)]],
    device float*       out_x      [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    uint wi = gid.x;
    uint t = gid.y;
    if (wi >= cfg.stride_per_row || t >= cfg.batch_size) return;
    uint tok_id = tokens[t];
    if (tok_id < cfg.chunk_row_start || tok_id >= cfg.chunk_row_start + cfg.chunk_rows) return;
    uint local_row = tok_id - cfg.chunk_row_start;
    uint src = local_row * cfg.dim + (wi << 1u);
    uint dst = t * cfg.dim + (wi << 1u);
    out_x[dst]      = float(weights[src]);
    out_x[dst + 1u] = float(weights[src + 1u]);
}

kernel void solid_embed_batch_f32(
    constant EmbedBatchParams& cfg [[buffer(0)]],
    device const uint*  tokens     [[buffer(1)]],
    device const float* weights    [[buffer(2)]],
    device float*       out_x      [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    if (c >= cfg.dim || t >= cfg.batch_size) return;
    uint tok_id = tokens[t];
    if (tok_id < cfg.chunk_row_start || tok_id >= cfg.chunk_row_start + cfg.chunk_rows) return;
    uint local_row = tok_id - cfg.chunk_row_start;
    out_x[t * cfg.dim + c] = weights[local_row * cfg.dim + c];
}

kernel void solid_rms_norm_batch(
    constant NormBatchParams& cfg [[buffer(0)]],
    device const float* x         [[buffer(1)]],
    device const float* weight    [[buffer(2)]],
    device float*       out_y     [[buffer(3)]],
    uint3 wg_id                   [[threadgroup_position_in_grid]],
    uint  lid                     [[thread_index_in_threadgroup]],
    uint  sg_lane                 [[thread_index_in_simdgroup]],
    uint  sg_id                   [[simdgroup_index_in_threadgroup]]
) {
    uint t = wg_id.y;
    if (t >= cfg.batch_size) return;
    uint in_row = cfg.out_row_offset == 0xFFFFFFFFu ? (cfg.batch_size - 1u) : t;
    uint in_base = in_row * cfg.in_stride;
    uint out_base = (cfg.out_row_offset == 0xFFFFFFFFu ? 0u : t) * cfg.out_stride;

    float acc = 0.0f;
    for (uint i = lid; i < cfg.dim; i += 256u) {
        float v = x[in_base + i];
        acc += v * v;
    }
    acc = simd_sum(acc);
    threadgroup float sg_sums[8];
    threadgroup float inv_rms_shared;
    if (sg_lane == 0u) sg_sums[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (lid < 8u) ? sg_sums[lid] : 0.0f;
    total = simd_sum(total);
    if (lid == 0u) {
        inv_rms_shared = rsqrt(total / float(cfg.dim) + as_type<float>(cfg.eps_bits));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = inv_rms_shared;
    for (uint i = lid; i < cfg.dim; i += 256u) {
        out_y[out_base + i] = x[in_base + i] * inv_rms * weight[i];
    }
}

kernel void solid_add_bias_batch(
    constant BiasBatchParams& cfg [[buffer(0)]],
    device const float* bias      [[buffer(1)]],
    device float*       out_v     [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    if (gid.x < cfg.len && gid.y < cfg.batch_size) {
        out_v[gid.y * cfg.len + gid.x] += bias[gid.x];
    }
}

kernel void solid_head_rms_norm_batch(
    constant HeadNormBatchParams& cfg [[buffer(0)]],
    device const float* w             [[buffer(1)]],
    device float*       out_v         [[buffer(2)]],
    uint3 wg_id                       [[threadgroup_position_in_grid]],
    uint  lid                         [[thread_index_in_threadgroup]],
    uint  sg_lane                     [[thread_index_in_simdgroup]],
    uint  sg_id                       [[simdgroup_index_in_threadgroup]]
) {
    uint h = wg_id.x;
    uint t = wg_id.y;
    if (h >= cfg.n_heads || t >= cfg.batch_size) return;
    uint base = (t * cfg.n_heads + h) * cfg.head_dim;
    float acc = 0.0f;
    for (uint i = lid; i < cfg.head_dim; i += 64u) {
        float v = out_v[base + i];
        acc += v * v;
    }
    acc = simd_sum(acc);
    threadgroup float s[2];
    if (sg_lane == 0u) s[sg_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s[0] + s[1]) / float(cfg.head_dim) + as_type<float>(cfg.eps_bits));
    for (uint i = lid; i < cfg.head_dim; i += 64u) {
        out_v[base + i] = out_v[base + i] * inv * w[i];
    }
}

kernel void solid_rope_kv_batch(
    constant RopeBatchParams& cfg [[buffer(0)]],
    device float*       q         [[buffer(1)]],
    device float*       k         [[buffer(2)]],
    device const float* v         [[buffer(3)]],
    device float*       kv_cache  [[buffer(4)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    uint idx = gid.x;
    uint t = gid.y;
    if (t >= cfg.batch_size) return;
    uint half_d = cfg.head_dim >> 1u;
    uint rot_dim = (cfg.rotary_dim > 0u && cfg.rotary_dim <= cfg.head_dim) ? cfg.rotary_dim : cfg.head_dim;
    uint half_rot = rot_dim >> 1u;
    uint pos_t = cfg.base_pos + t;
    float pos_f = float(pos_t);
    float theta = as_type<float>(cfg.theta_bits);
    uint q_dim = cfg.n_heads * cfg.head_dim;
    uint kv_dim = cfg.n_kv_heads * cfg.head_dim;
    uint q_tok_off = t * q_dim;
    uint kv_tok_off = t * kv_dim;

    if (idx < cfg.n_heads * half_d) {
        uint h = idx / half_d;
        uint i = idx - h * half_d;
        if (i < half_rot) {
            uint base = h * cfg.head_dim;
            float ang = pos_f / pow(theta, float(2u * i) / float(rot_dim));
            float c = cos(ang);
            float s = sin(ang);
            uint i0 = cfg.half_split != 0u ? (base + i) : (base + 2u * i);
            uint i1 = cfg.half_split != 0u ? (base + i + half_rot) : (base + 2u * i + 1u);
            float v0 = q[q_tok_off + i0];
            float v1 = q[q_tok_off + i1];
            q[q_tok_off + i0] = v0 * c - v1 * s;
            q[q_tok_off + i1] = v1 * c + v0 * s;
        }
    }
    if (idx < cfg.n_kv_heads * half_d) {
        uint h = idx / half_d;
        uint i = idx - h * half_d;
        uint base = h * cfg.head_dim;
        uint k_base = pos_t * (kv_dim * 2u);
        uint v_base = k_base + kv_dim;
        if (i < half_rot) {
            float ang = pos_f / pow(theta, float(2u * i) / float(rot_dim));
            float c = cos(ang);
            float s = sin(ang);
            uint i0 = cfg.half_split != 0u ? (base + i) : (base + 2u * i);
            uint i1 = cfg.half_split != 0u ? (base + i + half_rot) : (base + 2u * i + 1u);
            float k0 = k[kv_tok_off + i0];
            float k1 = k[kv_tok_off + i1];
            float rk0 = k0 * c - k1 * s;
            float rk1 = k1 * c + k0 * s;
            k[kv_tok_off + i0] = rk0;
            k[kv_tok_off + i1] = rk1;
            kv_cache[k_base + i0] = rk0;
            kv_cache[k_base + i1] = rk1;
            kv_cache[v_base + i0] = v[kv_tok_off + i0];
            kv_cache[v_base + i1] = v[kv_tok_off + i1];
        } else {
            // Unrotated tail dims [rot_dim .. head_dim): preserve K & V into KV cache unchanged!
            uint j0 = base + rot_dim + 2u * (i - half_rot);
            uint j1 = j0 + 1u;
            kv_cache[k_base + j0] = k[kv_tok_off + j0];
            kv_cache[k_base + j1] = k[kv_tok_off + j1];
            kv_cache[v_base + j0] = v[kv_tok_off + j0];
            kv_cache[v_base + j1] = v[kv_tok_off + j1];
        }
    }
}

kernel void solid_gqa_attn_batch(
    constant AttnBatchParams& cfg [[buffer(0)]],
    device const float* q         [[buffer(1)]],
    device const float* kv_cache  [[buffer(2)]],
    device float*       scores    [[buffer(3)]],
    device float*       attn_out  [[buffer(4)]],
    uint3 wg_id                   [[threadgroup_position_in_grid]],
    uint  lid                     [[thread_index_in_threadgroup]],
    uint  sg_lane                 [[thread_index_in_simdgroup]],
    uint  sg_id                   [[simdgroup_index_in_threadgroup]]
) {
    uint h = wg_id.x;
    uint t = wg_id.y;
    if (h >= cfg.n_heads || t >= cfg.batch_size) return;
    uint kv_mul = cfg.n_heads / cfg.n_kv_heads;
    uint kv_h = h / kv_mul;
    uint hd = cfg.head_dim;
    uint kv_dim = cfg.n_kv_heads * hd;
    uint kv_stride = kv_dim * 2u;
    uint q_base = (t * cfg.n_heads + h) * hd;
    uint s_base = (t * cfg.n_heads + h) * cfg.max_seq_len;
    float scale = rsqrt(float(hd));
    uint seq_len = cfg.base_pos + t + 1u;

    float lmax = -3.402823e38f;
    for (uint s = lid; s < seq_len; s += 64u) {
        uint k_base = s * kv_stride + kv_h * hd;
        float dot_acc = 0.0f;
        for (uint i = 0u; i < hd; ++i) {
            dot_acc += q[q_base + i] * kv_cache[k_base + i];
        }
        float sc = dot_acc * scale;
        scores[s_base + s] = sc;
        lmax = max(lmax, sc);
    }
    lmax = simd_max(lmax);
    threadgroup float sm_max[2];
    threadgroup float sm_sum[2];
    if (sg_lane == 0u) sm_max[sg_id] = lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmax = max(sm_max[0], sm_max[1]);

    float lsum = 0.0f;
    for (uint s = lid; s < seq_len; s += 64u) {
        float e = exp(scores[s_base + s] - gmax);
        scores[s_base + s] = e;
        lsum += e;
    }
    lsum = simd_sum(lsum);
    if (sg_lane == 0u) sm_sum[sg_id] = lsum;
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    float tot = sm_sum[0] + sm_sum[1];
    float inv_sum = (tot > 0.0f) ? (1.0f / tot) : 0.0f;

    for (uint i = lid; i < hd; i += 64u) {
        float acc = 0.0f;
        for (uint s = 0u; s < seq_len; ++s) {
            acc += (scores[s_base + s] * inv_sum) * kv_cache[s * kv_stride + kv_dim + kv_h * hd + i];
        }
        attn_out[q_base + i] = acc;
    }
}

kernel void solid_silu_mul_batch(
    constant SiluBatchParams& cfg [[buffer(0)]],
    device float*       gate      [[buffer(1)]],
    device const float* up        [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid < cfg.batch_size * cfg.len) {
        float g = gate[gid];
        gate[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}

kernel void solid_argmax_stage1(
    constant ArgmaxBatchParams& cfg [[buffer(0)]],
    device const float* logits      [[buffer(1)]],
    device float*       part_val    [[buffer(2)]],
    device uint*        part_idx    [[buffer(3)]],
    uint3 wg_id                     [[threadgroup_position_in_grid]],
    uint  lid                       [[thread_index_in_threadgroup]]
) {
    uint blk = wg_id.x;
    uint t = wg_id.y;
    if (t >= cfg.batch_size) return;
    uint base = t * cfg.vocab_size;
    float best_v = -3.402823e38f;
    uint best_i = 0u;
    for (uint i = blk * 256u + lid; i < cfg.vocab_size; i += 64u * 256u) {
        float v = logits[base + i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    threadgroup float sv[256];
    threadgroup uint si[256];
    sv[lid] = best_v;
    si[lid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 128u; st > 0u; st >>= 1u) {
        if (lid < st) {
            float ov = sv[lid + st];
            uint oi = si[lid + st];
            if (ov > sv[lid] || (ov == sv[lid] && oi < si[lid])) {
                sv[lid] = ov;
                si[lid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        part_val[t * 64u + blk] = sv[0];
        part_idx[t * 64u + blk] = si[0];
    }
}

kernel void solid_argmax_stage2(
    constant ArgmaxBatchParams& cfg [[buffer(0)]],
    device const float* part_val    [[buffer(1)]],
    device const uint*  part_idx    [[buffer(2)]],
    device uint*        out_tok     [[buffer(3)]],
    uint3 wg_id                     [[threadgroup_position_in_grid]],
    uint  lid                       [[thread_index_in_threadgroup]]
) {
    uint t = wg_id.y;
    if (t >= cfg.batch_size) return;
    threadgroup float sv[64];
    threadgroup uint si[64];
    sv[lid] = part_val[t * 64u + lid];
    si[lid] = part_idx[t * 64u + lid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 32u; st > 0u; st >>= 1u) {
        if (lid < st) {
            float ov = sv[lid + st];
            uint oi = si[lid + st];
            if (ov > sv[lid] || (ov == sv[lid] && oi < si[lid])) {
                sv[lid] = ov;
                si[lid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) {
        out_tok[t] = si[0];
    }
}

kernel void solid_adaln_modulate(
    constant AdalnParams& cfg     [[buffer(0)]],
    device const float* x_in      [[buffer(1)]],
    device const float* scale_sh  [[buffer(2)]],
    device float*       y_out     [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint total = cfg.n_tokens * cfg.dim;
    if (gid >= total) return;
    uint d = gid % cfg.dim;
    y_out[gid] = x_in[gid] * (1.0f + scale_sh[d]) + scale_sh[cfg.dim + d];
}

// ===========================================================================
// 7. Qwen3-Next / Amarone 80B Hybrid Kernels (Gated Attention, Shared Expert,
//    Causal Conv1d + SiLU, Fused Gated DeltaNet Recurrence + Gated RMSNorm)
// ===========================================================================

kernel void solid_sigmoid_mul_batch(
    constant SiluBatchParams& cfg [[buffer(0)]],
    device float*       y_io      [[buffer(1)]],
    device const float* gate_in   [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid < cfg.batch_size * cfg.len) {
        float g = gate_in[gid];
        y_io[gid] *= (1.0f / (1.0f + exp(-g)));
    }
}

kernel void solid_sigmoid_gated_add_batch(
    constant SiluBatchParams& cfg [[buffer(0)]],
    device float*       x_io      [[buffer(1)]],
    device const float* shared_in [[buffer(2)]],
    device const float* scalar_g  [[buffer(3)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid < cfg.batch_size * cfg.len) {
        uint t = gid / cfg.len;
        float g = scalar_g[t];
        float s = 1.0f / (1.0f + exp(-g));
        x_io[gid] += s * shared_in[gid];
    }
}

kernel void solid_deltanet_conv1d_silu(
    constant DeltaConvParams& cfg [[buffer(0)]],
    device const float* qkv_in    [[buffer(1)]],
    device const float* conv_w    [[buffer(2)]],
    device float*       conv_st   [[buffer(3)]],
    device float*       qkv_out   [[buffer(4)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= cfg.conv_dim) return;
    uint k = cfg.k_conv;
    uint km1 = k - 1u;
    uint st_base = gid * km1;
    uint w_base = gid * k;
    float acc = 0.0f;
    for (uint j = 0u; j < km1; ++j) {
        acc += conv_st[st_base + j] * conv_w[w_base + j];
    }
    float cur = qkv_in[cfg.tok_idx * cfg.conv_dim + gid];
    acc += cur * conv_w[w_base + km1];
    // Shift rolling causal history state left by 1
    for (uint j = 0u; j + 1u < km1; ++j) {
        conv_st[st_base + j] = conv_st[st_base + j + 1u];
    }
    if (km1 > 0u) {
        conv_st[st_base + km1 - 1u] = cur;
    }
    qkv_out[gid] = acc / (1.0f + exp(-acc));
}

kernel void solid_deltanet_step_gated_norm(
    constant DeltaStepParams& cfg [[buffer(0)]],
    device const float* qkv_act   [[buffer(1)]],
    device const float* z_in      [[buffer(2)]],
    device const float* b_in      [[buffer(3)]],
    device const float* a_in      [[buffer(4)]],
    device const float* a_log     [[buffer(5)]],
    device const float* dt_bias   [[buffer(6)]],
    device const float* lin_norm  [[buffer(7)]],
    device float*       rec_state [[buffer(8)]],
    device float*       lin_out   [[buffer(9)]],
    uint3 wg_id                   [[threadgroup_position_in_grid]],
    uint  lid                     [[thread_index_in_threadgroup]],
    uint  sg_lane                 [[thread_index_in_simdgroup]],
    uint  sg_id                   [[simdgroup_index_in_threadgroup]]
) {
    uint vh = wg_id.x;
    if (vh >= cfg.nv) return;
    uint dk = cfg.dk;
    uint dv = cfg.dv;
    uint nk = cfg.nk;
    uint v_per_k = cfg.nv / nk;
    uint kh = vh / v_per_k;
    uint key_dim = nk * dk;
    uint val_dim = cfg.nv * dv;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float sout[256];
    threadgroup float red_q[4];
    threadgroup float red_k[4];
    threadgroup float red_o[4];

    // 1. Load q_h, k_h and compute exact L2 norm (eps = 1e-6) + q scale (1 / sqrt(dk))
    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (uint i = lid; i < dk; i += 128u) {
        float qv = qkv_act[kh * dk + i];
        float kv = qkv_act[key_dim + kh * dk + i];
        sq[i] = qv;
        sk[i] = kv;
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    q_ss = simd_sum(q_ss);
    k_ss = simd_sum(k_ss);
    if (sg_lane == 0u) {
        red_q[sg_id] = q_ss;
        red_k[sg_id] = k_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_q = red_q[0] + red_q[1] + red_q[2] + red_q[3];
    float tot_k = red_k[0] + red_k[1] + red_k[2] + red_k[3];
    float q_sc = rsqrt(tot_q + 1e-6f) * rsqrt(float(dk));
    float k_sc = rsqrt(tot_k + 1e-6f);
    for (uint i = lid; i < dk; i += 128u) {
        sq[i] *= q_sc;
        sk[i] *= k_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Per-head beta & exponential decay gate
    float b_val = b_in[cfg.tok_idx * cfg.nv + vh];
    float a_val = a_in[cfg.tok_idx * cfg.nv + vh];
    float beta = 1.0f / (1.0f + exp(-b_val));
    float u = a_val + dt_bias[vh];
    float sp = (u > 20.0f) ? u : log(1.0f + exp(u));
    float decay = exp(-exp(a_log[vh]) * sp);

    // 3. Gated Delta Rule recurrence on S[vh, dk, dv] (coalesced across j = 0..dv-1!)
    uint s_base = vh * dk * dv;
    uint v_base = 2u * key_dim + vh * dv;
    float o_ss = 0.0f;
    for (uint j = lid; j < dv; j += 128u) {
        float kv_mem = 0.0f;
        for (uint i = 0u; i < dk; ++i) {
            kv_mem += (rec_state[s_base + i * dv + j] * decay) * sk[i];
        }
        float delta_j = (qkv_act[v_base + j] - kv_mem) * beta;
        float out_j = 0.0f;
        for (uint i = 0u; i < dk; ++i) {
            uint s_idx = s_base + i * dv + j;
            float s_new = rec_state[s_idx] * decay + sk[i] * delta_j;
            rec_state[s_idx] = s_new;
            out_j += s_new * sq[i];
        }
        sout[j] = out_j;
        o_ss += out_j * out_j;
    }

    // 4. Qwen3NextRMSNormGated(out, z) = (out * inv_rms * lin_norm) * silu(z)
    o_ss = simd_sum(o_ss);
    if (sg_lane == 0u) red_o[sg_id] = o_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_o = red_o[0] + red_o[1] + red_o[2] + red_o[3];
    float inv_rms = rsqrt(tot_o / float(dv) + as_type<float>(cfg.eps_bits));
    uint out_base = cfg.tok_idx * val_dim + vh * dv;
    for (uint j = lid; j < dv; j += 128u) {
        float z_j = z_in[out_base + j];
        float z_silu = z_j / (1.0f + exp(-z_j));
        lin_out[out_base + j] = sout[j] * inv_rms * lin_norm[j] * z_silu;
    }
}

// Inline-checkpointed Gated DeltaNet Conv1D + SiLU (writes ckpt_conv[slot] in same Metal pass -> ZERO extra CBs!)
kernel void solid_deltanet_conv1d_silu_ckpt(
    constant DeltaConvParams& cfg [[buffer(0)]],
    device const float* qkv_in    [[buffer(1)]],
    device const float* conv_w    [[buffer(2)]],
    device float*       conv_st   [[buffer(3)]],
    device float*       qkv_out   [[buffer(4)]],
    device float*       ckpt_conv [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= cfg.conv_dim) return;
    uint k = cfg.k_conv;
    uint km1 = k - 1u;
    uint st_base = gid * km1;
    uint w_base = gid * k;
    float acc = 0.0f;
    for (uint j = 0u; j < km1; ++j) {
        acc += conv_st[st_base + j] * conv_w[w_base + j];
    }
    float cur = qkv_in[cfg.tok_idx * cfg.conv_dim + gid];
    acc += cur * conv_w[w_base + km1];
    for (uint j = 0u; j + 1u < km1; ++j) {
        conv_st[st_base + j] = conv_st[st_base + j + 1u];
    }
    if (km1 > 0u) {
        conv_st[st_base + km1 - 1u] = cur;
    }
    if (cfg._p3 != 0xFFFFFFFFu && km1 > 0u) {
        uint ckpt_base = cfg._p3 * (cfg.conv_dim * km1) + st_base;
        for (uint j = 0u; j < km1; ++j) {
            ckpt_conv[ckpt_base + j] = conv_st[st_base + j];
        }
    }
    qkv_out[gid] = acc / (1.0f + exp(-acc));
}

// Inline-checkpointed Gated DeltaNet Step + RMSNormGated (writes ckpt_rec[slot] directly from register!)
kernel void solid_deltanet_step_gated_norm_ckpt(
    constant DeltaStepParams& cfg [[buffer(0)]],
    device const float* qkv_act   [[buffer(1)]],
    device const float* z_in      [[buffer(2)]],
    device const float* b_in      [[buffer(3)]],
    device const float* a_in      [[buffer(4)]],
    device const float* a_log     [[buffer(5)]],
    device const float* dt_bias   [[buffer(6)]],
    device const float* lin_norm  [[buffer(7)]],
    device float*       rec_state [[buffer(8)]],
    device float*       lin_out   [[buffer(9)]],
    device float*       ckpt_rec  [[buffer(10)]],
    uint3 wg_id                   [[threadgroup_position_in_grid]],
    uint  lid                     [[thread_index_in_threadgroup]],
    uint  sg_lane                 [[thread_index_in_simdgroup]],
    uint  sg_id                   [[simdgroup_index_in_threadgroup]]
) {
    uint vh = wg_id.x;
    if (vh >= cfg.nv) return;
    uint dk = cfg.dk;
    uint dv = cfg.dv;
    uint nk = cfg.nk;
    uint v_per_k = cfg.nv / nk;
    uint kh = vh / v_per_k;
    uint key_dim = nk * dk;
    uint val_dim = cfg.nv * dv;

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float sout[256];
    threadgroup float red_q[4];
    threadgroup float red_k[4];
    threadgroup float red_o[4];

    float q_ss = 0.0f;
    float k_ss = 0.0f;
    for (uint i = lid; i < dk; i += 128u) {
        float qv = qkv_act[kh * dk + i];
        float kv = qkv_act[key_dim + kh * dk + i];
        sq[i] = qv;
        sk[i] = kv;
        q_ss += qv * qv;
        k_ss += kv * kv;
    }
    q_ss = simd_sum(q_ss);
    k_ss = simd_sum(k_ss);
    if (sg_lane == 0u) {
        red_q[sg_id] = q_ss;
        red_k[sg_id] = k_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_q = red_q[0] + red_q[1] + red_q[2] + red_q[3];
    float tot_k = red_k[0] + red_k[1] + red_k[2] + red_k[3];
    float q_sc = rsqrt(tot_q + 1e-6f) * rsqrt(float(dk));
    float k_sc = rsqrt(tot_k + 1e-6f);
    for (uint i = lid; i < dk; i += 128u) {
        sq[i] *= q_sc;
        sk[i] *= k_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float b_val = b_in[cfg.tok_idx * cfg.nv + vh];
    float a_val = a_in[cfg.tok_idx * cfg.nv + vh];
    float beta = 1.0f / (1.0f + exp(-b_val));
    float u = a_val + dt_bias[vh];
    float sp = (u > 20.0f) ? u : log(1.0f + exp(u));
    float decay = exp(-exp(a_log[vh]) * sp);

    uint s_base = vh * dk * dv;
    uint v_base = 2u * key_dim + vh * dv;
    const bool do_ckpt = (cfg._p6 != 0xFFFFFFFFu);
    const uint ckpt_off = do_ckpt ? (cfg._p6 * (cfg.nv * dk * dv)) : 0u;
    float o_ss = 0.0f;
    for (uint j = lid; j < dv; j += 128u) {
        float kv_mem = 0.0f;
        for (uint i = 0u; i < dk; ++i) {
            kv_mem += (rec_state[s_base + i * dv + j] * decay) * sk[i];
        }
        float delta_j = (qkv_act[v_base + j] - kv_mem) * beta;
        float out_j = 0.0f;
        for (uint i = 0u; i < dk; ++i) {
            uint s_idx = s_base + i * dv + j;
            float s_new = rec_state[s_idx] * decay + sk[i] * delta_j;
            rec_state[s_idx] = s_new;
            if (do_ckpt) {
                ckpt_rec[ckpt_off + s_idx] = s_new;
            }
            out_j += s_new * sq[i];
        }
        sout[j] = out_j;
        o_ss += out_j * out_j;
    }

    o_ss = simd_sum(o_ss);
    if (sg_lane == 0u) red_o[sg_id] = o_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_o = red_o[0] + red_o[1] + red_o[2] + red_o[3];
    float inv_rms = rsqrt(tot_o / float(dv) + as_type<float>(cfg.eps_bits));
    uint out_base = cfg.tok_idx * val_dim + vh * dv;
    for (uint j = lid; j < dv; j += 128u) {
        float z_j = z_in[out_base + j];
        float z_silu = z_j / (1.0f + exp(-z_j));
        lin_out[out_base + j] = sout[j] * inv_rms * lin_norm[j] * z_silu;
    }
}

// Fused multi-token Gated DeltaNet Conv1D + SiLU (+ optional inline checkpoints): 1 launch for ALL B tokens!
kernel void solid_deltanet_conv1d_batch_ckpt(
    constant DeltaConvParams& cfg [[buffer(0)]],
    device const float* qkv_in    [[buffer(1)]],
    device const float* conv_w    [[buffer(2)]],
    device float*       conv_st   [[buffer(3)]],
    device float*       qkv_out   [[buffer(4)]],
    device float*       ckpt_conv [[buffer(5)]],
    uint gid                      [[thread_position_in_grid]]
) {
    if (gid >= cfg.conv_dim) return;
    const uint k = cfg.k_conv;
    const uint km1 = k - 1u;
    const uint batch = cfg.tok_idx;
    const bool do_ckpt = (cfg._p3 != 0u);
    const uint st_base = gid * km1;
    const uint w_base = gid * k;

    float st[7];
    float wt[8];
    for (uint j = 0u; j < km1; ++j) {
        st[j] = conv_st[st_base + j];
        wt[j] = conv_w[w_base + j];
    }
    wt[km1] = conv_w[w_base + km1];

    for (uint t = 0u; t < batch; ++t) {
        float acc = 0.0f;
        for (uint j = 0u; j < km1; ++j) {
            acc += st[j] * wt[j];
        }
        float cur = qkv_in[t * cfg.conv_dim + gid];
        acc += cur * wt[km1];
        for (uint j = 0u; j + 1u < km1; ++j) {
            st[j] = st[j + 1u];
        }
        if (km1 > 0u) {
            st[km1 - 1u] = cur;
        }
        if (do_ckpt && (t + 1u < batch) && km1 > 0u) {
            uint ckpt_base = t * (cfg.conv_dim * km1) + st_base;
            for (uint j = 0u; j < km1; ++j) {
                ckpt_conv[ckpt_base + j] = st[j];
            }
        }
        qkv_out[t * cfg.conv_dim + gid] = acc / (1.0f + exp(-acc));
    }
    for (uint j = 0u; j < km1; ++j) {
        conv_st[st_base + j] = st[j];
    }
}

// Fused multi-token Gated DeltaNet Step + RMSNormGated (+ optional inline checkpoints): 1 launch for ALL B tokens!
kernel void solid_deltanet_step_batch_ckpt(
    constant DeltaStepParams& cfg [[buffer(0)]],
    device const float* qkv_act   [[buffer(1)]],
    device const float* z_in      [[buffer(2)]],
    device const float* b_in      [[buffer(3)]],
    device const float* a_in      [[buffer(4)]],
    device const float* a_log     [[buffer(5)]],
    device const float* dt_bias   [[buffer(6)]],
    device const float* lin_norm  [[buffer(7)]],
    device float*       rec_state [[buffer(8)]],
    device float*       lin_out   [[buffer(9)]],
    device float*       ckpt_rec  [[buffer(10)]],
    uint3 wg_id                   [[threadgroup_position_in_grid]],
    uint  lid                     [[thread_index_in_threadgroup]],
    uint  sg_lane                 [[thread_index_in_simdgroup]],
    uint  sg_id                   [[simdgroup_index_in_threadgroup]]
) {
    const uint vh = wg_id.x;
    if (vh >= cfg.nv) return;
    const uint dk = cfg.dk;
    const uint dv = cfg.dv;
    const uint nk = cfg.nk;
    const uint batch = cfg.tok_idx;
    const bool do_ckpt = (cfg._p6 != 0u);
    const uint v_per_k = cfg.nv / nk;
    const uint kh = vh / v_per_k;
    const uint key_dim = nk * dk;
    const uint val_dim = cfg.nv * dv;
    const uint conv_dim = 2u * key_dim + val_dim;
    const uint s_base = vh * dk * dv;
    const uint state_elems = cfg.nv * dk * dv;
    const float exp_a = exp(a_log[vh]);
    const float dt_b = dt_bias[vh];

    threadgroup float sq[256];
    threadgroup float sk[256];
    threadgroup float sout[256];
    threadgroup float red_q[4];
    threadgroup float red_k[4];
    threadgroup float red_o[4];

    for (uint t = 0u; t < batch; ++t) {
        const uint qkv_base = t * conv_dim;
        float q_ss = 0.0f;
        float k_ss = 0.0f;
        for (uint i = lid; i < dk; i += 128u) {
            float qv = qkv_act[qkv_base + kh * dk + i];
            float kv = qkv_act[qkv_base + key_dim + kh * dk + i];
            sq[i] = qv;
            sk[i] = kv;
            q_ss += qv * qv;
            k_ss += kv * kv;
        }
        q_ss = simd_sum(q_ss);
        k_ss = simd_sum(k_ss);
        if (sg_lane == 0u) {
            red_q[sg_id] = q_ss;
            red_k[sg_id] = k_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_q = red_q[0] + red_q[1] + red_q[2] + red_q[3];
        float tot_k = red_k[0] + red_k[1] + red_k[2] + red_k[3];
        float q_sc = rsqrt(tot_q + 1e-6f) * rsqrt(float(dk));
        float k_sc = rsqrt(tot_k + 1e-6f);
        for (uint i = lid; i < dk; i += 128u) {
            sq[i] *= q_sc;
            sk[i] *= k_sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float b_val = b_in[t * cfg.nv + vh];
        float a_val = a_in[t * cfg.nv + vh];
        float beta = 1.0f / (1.0f + exp(-b_val));
        float u = a_val + dt_b;
        float sp = (u > 20.0f) ? u : log(1.0f + exp(u));
        float decay = exp(-exp_a * sp);

        const uint v_base = qkv_base + 2u * key_dim + vh * dv;
        const bool write_ck = do_ckpt && (t + 1u < batch);
        const uint ckpt_off = write_ck ? (t * state_elems) : 0u;
        float o_ss = 0.0f;
        for (uint j = lid; j < dv; j += 128u) {
            float kv_mem = 0.0f;
            for (uint i = 0u; i < dk; ++i) {
                kv_mem += (rec_state[s_base + i * dv + j] * decay) * sk[i];
            }
            float delta_j = (qkv_act[v_base + j] - kv_mem) * beta;
            float out_j = 0.0f;
            for (uint i = 0u; i < dk; ++i) {
                uint s_idx = s_base + i * dv + j;
                float s_new = rec_state[s_idx] * decay + sk[i] * delta_j;
                rec_state[s_idx] = s_new;
                if (write_ck) {
                    ckpt_rec[ckpt_off + s_idx] = s_new;
                }
                out_j += s_new * sq[i];
            }
            sout[j] = out_j;
            o_ss += out_j * out_j;
        }

        o_ss = simd_sum(o_ss);
        if (sg_lane == 0u) red_o[sg_id] = o_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot_o = red_o[0] + red_o[1] + red_o[2] + red_o[3];
        float inv_rms = rsqrt(tot_o / float(dv) + as_type<float>(cfg.eps_bits));
        uint out_base = t * val_dim + vh * dv;
        for (uint j = lid; j < dv; j += 128u) {
            float z_j = z_in[out_base + j];
            float z_silu = z_j / (1.0f + exp(-z_j));
            lin_out[out_base + j] = sout[j] * inv_rms * lin_norm[j] * z_silu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"#;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MatmulParams {
        pub rows: u32,
        pub cols: u32,
        pub batch_size: u32,
        pub out_offset: u32,
        pub total_rows: u32,
        pub add_residual: u32,
        pub block_offset: u32,
        pub _pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct EmbedBatchParams {
        pub dim: u32,
        pub stride_per_row: u32,
        pub chunk_row_start: u32,
        pub chunk_rows: u32,
        pub batch_size: u32,
        pub _p1: u32,
        pub _p2: u32,
        pub _p3: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct NormBatchParams {
        pub dim: u32,
        pub eps_bits: u32,
        pub batch_size: u32,
        pub in_stride: u32,
        pub out_stride: u32,
        pub out_row_offset: u32,
        pub _p2: u32,
        pub _p3: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct BiasBatchParams {
        pub len: u32,
        pub batch_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct HeadNormBatchParams {
        pub n_heads: u32,
        pub head_dim: u32,
        pub eps_bits: u32,
        pub batch_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct RopeBatchParams {
        pub base_pos: u32,
        pub batch_size: u32,
        pub n_heads: u32,
        pub n_kv_heads: u32,
        pub head_dim: u32,
        pub theta_bits: u32,
        pub half_split: u32,
        pub _p7: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct AttnBatchParams {
        pub base_pos: u32,
        pub batch_size: u32,
        pub n_heads: u32,
        pub n_kv_heads: u32,
        pub head_dim: u32,
        pub max_seq_len: u32,
        pub prefix_len: u32,
        pub _p7: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct SiluBatchParams {
        pub len: u32,
        pub batch_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct ArgmaxBatchParams {
        pub vocab_size: u32,
        pub batch_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MoeGateUp1TokParams {
        pub rows: u32,
        pub cols: u32,
        pub gate_block_offset: u32,
        pub up_block_offset: u32,
        pub tok_idx: u32,
        pub _p5: u32,
        pub _p6: u32,
        pub _p7: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MoeGateUpBatchParams {
        pub rows: u32,
        pub cols: u32,
        pub batch_size: u32,
        pub gate_block_offset: u32,
        pub up_block_offset: u32,
        pub _p5: u32,
        pub _p6: u32,
        pub _p7: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MegaMoeParams {
        pub rows: u32,
        pub cols: u32,
        pub batch_size: u32,
        pub n_experts: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct MegaExpertDesc {
        pub chunk_idx: u32,
        pub tier: u32,
        pub gate_off: u32,
        pub up_off: u32,
        pub down_off: u32,
        pub slot_idx: u32,
        pub sole_tok: u32,
        pub scale_bits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Pbp4MegaParams {
        pub rows: u32,
        pub cols: u32,
        pub batch_size: u32,
        pub n_experts: u32,
        pub gamma_q2_bits: u32,
        pub gamma_q3_bits: u32,
        pub _p6: u32,
        pub _p7: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Pbp4MegaExpertDesc {
        pub p2_chunk: u32,
        pub p3_chunk: u32,
        pub p4_chunk: u32,
        pub level: u32,
        pub p2_gate_off: u32,
        pub p2_up_off: u32,
        pub p2_down_off: u32,
        pub p3_gate_off: u32,
        pub p3_up_off: u32,
        pub p3_down_off: u32,
        pub p4_gate_off: u32,
        pub p4_up_off: u32,
        pub p4_down_off: u32,
        pub slot_idx: u32,
        pub sole_tok: u32,
        pub scale_bits: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct SlabMv1TokParams {
        pub rows: u32,
        pub cols: u32,
        pub block_offset: u32,
        pub tok_idx: u32,
        pub scale_bits: u32,
        pub add_residual: u32,
        pub _p6: u32,
        pub _p7: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DeltaConvParams {
        pub conv_dim: u32,
        pub k_conv: u32,
        pub tok_idx: u32,
        pub _p3: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct DeltaStepParams {
        pub nk: u32,
        pub nv: u32,
        pub dk: u32,
        pub dv: u32,
        pub tok_idx: u32,
        pub eps_bits: u32,
        pub _p6: u32,
        pub _p7: u32,
    }

    /// Zero-copy Apple Silicon Unified Memory (`MTLResourceStorageModeShared`) raw AoS `Q4_0`
    /// slab pool for Pinot Sommelier.
    ///
    /// Eliminates `split_q4_0_soa`, `wgpu::queue.write_buffer` staging copies, and Metal blit
    /// encoders: CPU `pread` slabs copy ONCE straight into GPU-visible unified RAM!
    pub struct MetalSharedSlabPool {
        chunks: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
        slots_per_chunk: usize,
        bytes_per_slot: usize,
        blocks_per_slot: usize,
    }

    unsafe impl Send for MetalSharedSlabPool {}
    unsafe impl Sync for MetalSharedSlabPool {}

    impl MetalSharedSlabPool {
        pub fn slots_per_chunk(&self) -> usize {
            self.slots_per_chunk
        }

        pub fn blocks_per_slot(&self) -> usize {
            self.blocks_per_slot
        }

        pub fn bytes_per_slot(&self) -> usize {
            self.bytes_per_slot
        }

        /// Direct unified-memory memcpy of a raw on-disk slab straight into `slot`!
        pub fn write_slot_raw(&self, slot: usize, raw_slab: &[u8]) {
            debug_assert!(raw_slab.len() <= self.bytes_per_slot);
            let chunk_idx = slot / self.slots_per_chunk;
            let local_slot = slot % self.slots_per_chunk;
            let byte_off = local_slot * self.bytes_per_slot;
            let dst = unsafe {
                (self.chunks[chunk_idx].contents().as_ptr() as *mut u8).add(byte_off)
            };
            unsafe {
                std::ptr::copy_nonoverlapping(raw_slab.as_ptr(), dst, raw_slab.len().min(self.bytes_per_slot));
            }
        }

        /// Direct unified-memory memcpy of a double-width (`Q4_0`) slab across an aligned pair of
        /// half-slots `(even_slot, even_slot + 1)` in the SAME chunk (`slots_per_chunk` is even).
        pub fn write_slot_pair_raw(&self, even_slot: usize, raw_slab: &[u8]) {
            debug_assert_eq!(even_slot % 2, 0);
            debug_assert_eq!(self.slots_per_chunk % 2, 0);
            let pair_bytes = self.bytes_per_slot * 2;
            debug_assert_eq!(raw_slab.len(), pair_bytes);
            let chunk_idx = even_slot / self.slots_per_chunk;
            let local_slot = even_slot % self.slots_per_chunk;
            let byte_off = local_slot * self.bytes_per_slot;
            let dst = unsafe {
                (self.chunks[chunk_idx].contents().as_ptr() as *mut u8).add(byte_off)
            };
            unsafe {
                std::ptr::copy_nonoverlapping(raw_slab.as_ptr(), dst, raw_slab.len().min(pair_bytes));
            }
        }

        /// Copies one single-width (`Q2_0`) slab from `src_slot` to `dst_slot` inside unified RAM
        /// (used for O(1) buddy compaction when upgrading two half-empty pairs into one `Q4_0` pair).
        pub fn copy_slot_raw(&self, src_slot: usize, dst_slot: usize) {
            if src_slot == dst_slot {
                return;
            }
            let src_chunk = src_slot / self.slots_per_chunk;
            let src_off = (src_slot % self.slots_per_chunk) * self.bytes_per_slot;
            let dst_chunk = dst_slot / self.slots_per_chunk;
            let dst_off = (dst_slot % self.slots_per_chunk) * self.bytes_per_slot;
            unsafe {
                let src_ptr = (self.chunks[src_chunk].contents().as_ptr() as *const u8).add(src_off);
                let dst_ptr = (self.chunks[dst_chunk].contents().as_ptr() as *mut u8).add(dst_off);
                std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, self.bytes_per_slot);
            }
        }

        /// Direct unified-memory memcpy into `chunk_idx` at exact `byte_off` (4-byte aligned).
        pub fn write_chunk_bytes(&self, chunk_idx: usize, byte_off: usize, raw: &[u8]) {
            unsafe {
                let dst = (self.chunks[chunk_idx].contents().as_ptr() as *mut u8).add(byte_off);
                std::ptr::copy_nonoverlapping(raw.as_ptr(), dst, raw.len());
            }
        }

        /// Overlap-safe unified-memory memmove inside `chunk_idx` (for O(1)-amortized chunk compaction).
        pub fn memmove_chunk_bytes(
            &self,
            chunk_idx: usize,
            src_byte_off: usize,
            dst_byte_off: usize,
            len: usize,
        ) {
            if src_byte_off == dst_byte_off || len == 0 {
                return;
            }
            unsafe {
                let base = self.chunks[chunk_idx].contents().as_ptr() as *mut u8;
                std::ptr::copy(base.add(src_byte_off), base.add(dst_byte_off), len);
            }
        }

        pub fn num_chunks(&self) -> usize {
            self.chunks.len()
        }

        pub fn chunk_byte_len(&self, chunk_idx: usize) -> u64 {
            self.chunks
                .get(chunk_idx)
                .map(|b| b.length() as u64)
                .unwrap_or(0)
        }

        pub fn total_allocated_bytes(&self) -> u64 {
            self.chunks.iter().map(|b| b.length() as u64).sum()
        }

        /// Physically releases tail `MTLBuffer` chunks down to `keep` chunks (for Sommelier v9 P0.3
        /// context-aware memory budgeting!), returning the exact unified-memory bytes freed.
        pub fn truncate_chunks(&mut self, keep: usize) -> u64 {
            let mut freed = 0u64;
            while self.chunks.len() > keep {
                if let Some(buf) = self.chunks.pop() {
                    freed += buf.length() as u64;
                    drop(buf);
                }
            }
            freed
        }

        /// Allocates and appends a new shared unified-memory `MTLBuffer` chunk of `byte_len` bytes.
        pub fn push_chunk(
            &mut self,
            engine: &MetalMatrixEngine,
            byte_len: usize,
        ) -> Result<(), String> {
            let alloc_len = byte_len.max(64);
            let buf = engine
                .device
                .newBufferWithLength_options(alloc_len, MTLResourceOptions::StorageModeShared)
                .ok_or_else(|| format!("Metal failed to allocate {alloc_len}B shared chunk"))?;
            self.chunks.push(buf);
            Ok(())
        }

        /// Raw unified-memory destination pointer for zero-copy direct NVMe `pread` into `MTLBuffer`.
        #[inline]
        pub fn chunk_mut_ptr(&self, chunk_idx: usize, byte_offset: usize) -> *mut u8 {
            unsafe { (self.chunks[chunk_idx].contents().as_ptr() as *mut u8).add(byte_offset) }
        }

        #[allow(dead_code)]
        pub(crate) fn chunk_buffer(&self, chunk_idx: usize) -> &ProtocolObject<dyn MTLBuffer> {
            self.chunks[chunk_idx].as_ref()
        }
    }

    /// Compiled native Apple Metal `simdgroup_matrix` compute pipelines bound to an `MTLDevice`.
    ///
    /// Thread-safe (`Send + Sync`): Metal pipeline states are immutable and safe to share across
    /// Pinot, Firewater, Sommelier, and Absinthe sessions on the same GPU device.
    #[allow(dead_code)]
    pub struct MetalMatrixEngine {
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        standalone_queue: OnceLock<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
        matvec_q4_soa: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_q4_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_q4_sgmm32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_q4_slab_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_gate_up_silu_aos_1tok: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matvec_q4_aos_slab: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_q4_aos_slab_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_gate_up_silu_q4_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_gate_up_silu_q2_1tok: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matvec_q2_aos_slab: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_q2_aos_slab_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_gate_up_silu_q2_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_gate_up_silu_q3_1tok: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matvec_q3_aos_slab: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_q3_aos_slab_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_gate_up_silu_q3_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_mega_gate_up_silu_1tok: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_mega_down_reduce_1tok: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_mega_gate_up_silu_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_mega_down_reduce_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_pbp4_mega_gate_up_silu_1tok: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_pbp4_mega_down_reduce_1tok: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_pbp4_mega_gate_up_silu_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        moe_pbp4_mega_down_reduce_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_q8_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_f16_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_f32_sgmm8: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        matmul_f32_sgmm32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        embed_batch_q4: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        embed_batch_f16: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        embed_batch_f32: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rms_norm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        add_bias_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        head_rms_norm_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        rope_kv_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        gqa_attn_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        silu_mul_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        sigmoid_mul_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        sigmoid_gated_add_batch: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        deltanet_conv1d_silu: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        deltanet_step_gated_norm: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        deltanet_conv1d_silu_ckpt: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        deltanet_step_gated_norm_ckpt: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        deltanet_conv1d_batch_ckpt: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        deltanet_step_batch_ckpt: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        argmax_s1: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        argmax_s2: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
        #[allow(dead_code)]
        adaln_modulate: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    }

    // SAFETY: `MTLDevice`, `MTLCommandQueue`, and `MTLComputePipelineState` are documented by Apple
    // Metal as thread-safe immutable/concurrent objects.
    unsafe impl Send for MetalMatrixEngine {}
    unsafe impl Sync for MetalMatrixEngine {}

    impl MetalMatrixEngine {
        /// Compile all native Metal `simdgroup_matrix` kernels on an existing `MTLDevice`.
        fn compile_on_device(device: Retained<ProtocolObject<dyn MTLDevice>>) -> Result<Self, String> {
            autoreleasepool(|_| {
                let src = NSString::from_str(SOLID_METAL_MATRIX_MSL);
                let lib = device
                    .newLibraryWithSource_options_error(&src, None)
                    .map_err(|e| format!("Metal MSL library compile error: {e:?}"))?;

                let mk = |name: &str| -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>, String> {
                    let fn_name = NSString::from_str(name);
                    let func = lib
                        .newFunctionWithName(&fn_name)
                        .ok_or_else(|| format!("Metal MSL function '{name}' not found"))?;
                    device
                        .newComputePipelineStateWithFunction_error(&func)
                        .map_err(|e| format!("Metal pipeline '{name}' creation failed: {e:?}"))
                };

                Ok(Self {
                    matvec_q4_soa: mk("solid_matvec_q4_0_soa")?,
                    matmul_q4_sgmm8: mk("solid_matmul_q4_0_sgmm8")?,
                    matmul_q4_sgmm32: mk("solid_matmul_q4_0_sgmm32")?,
                    matmul_q4_slab_sgmm8: mk("solid_matmul_q4_0_slab_sgmm8")?,
                    moe_gate_up_silu_aos_1tok: mk("solid_moe_gate_up_silu_aos_1tok")?,
                    matvec_q4_aos_slab: mk("solid_matvec_q4_0_aos_slab")?,
                    matmul_q4_aos_slab_sgmm8: mk("solid_matmul_q4_0_aos_slab_sgmm8")?,
                    moe_gate_up_silu_q4_sgmm8: mk("solid_moe_gate_up_silu_q4_sgmm8")?,
                    moe_gate_up_silu_q2_1tok: mk("solid_moe_gate_up_silu_q2_1tok")?,
                    matvec_q2_aos_slab: mk("solid_matvec_q2_0_aos_slab")?,
                    matmul_q2_aos_slab_sgmm8: mk("solid_matmul_q2_0_aos_slab_sgmm8")?,
                    moe_gate_up_silu_q2_sgmm8: mk("solid_moe_gate_up_silu_q2_sgmm8")?,
                    moe_gate_up_silu_q3_1tok: mk("solid_moe_gate_up_silu_q3_1tok")?,
                    matvec_q3_aos_slab: mk("solid_matvec_q3_0_aos_slab")?,
                    matmul_q3_aos_slab_sgmm8: mk("solid_matmul_q3_0_aos_slab_sgmm8")?,
                    moe_gate_up_silu_q3_sgmm8: mk("solid_moe_gate_up_silu_q3_sgmm8")?,
                    moe_mega_gate_up_silu_1tok: mk("solid_moe_mega_gate_up_silu_1tok")?,
                    moe_mega_down_reduce_1tok: mk("solid_moe_mega_down_reduce_1tok")?,
                    moe_mega_gate_up_silu_sgmm8: mk("solid_moe_mega_gate_up_silu_sgmm8")?,
                    moe_mega_down_reduce_sgmm8: mk("solid_moe_mega_down_reduce_sgmm8")?,
                    moe_pbp4_mega_gate_up_silu_1tok: mk("solid_moe_pbp4_mega_gate_up_silu_1tok")?,
                    moe_pbp4_mega_down_reduce_1tok: mk("solid_moe_pbp4_mega_down_reduce_1tok")?,
                    moe_pbp4_mega_gate_up_silu_sgmm8: mk("solid_moe_pbp4_mega_gate_up_silu_sgmm8")?,
                    moe_pbp4_mega_down_reduce_sgmm8: mk("solid_moe_pbp4_mega_down_reduce_sgmm8")?,
                    matmul_q8_sgmm8: mk("solid_matmul_q8_0_sgmm8")?,
                    matmul_f16_sgmm8: mk("solid_matmul_f16_sgmm8")?,
                    matmul_f32_sgmm8: mk("solid_matmul_f32_sgmm8")?,
                    matmul_f32_sgmm32: mk("solid_matmul_f32_sgmm32")?,
                    embed_batch_q4: mk("solid_embed_batch_q4_0")?,
                    embed_batch_f16: mk("solid_embed_batch_f16")?,
                    embed_batch_f32: mk("solid_embed_batch_f32")?,
                    rms_norm_batch: mk("solid_rms_norm_batch")?,
                    add_bias_batch: mk("solid_add_bias_batch")?,
                    head_rms_norm_batch: mk("solid_head_rms_norm_batch")?,
                    rope_kv_batch: mk("solid_rope_kv_batch")?,
                    gqa_attn_batch: mk("solid_gqa_attn_batch")?,
                    silu_mul_batch: mk("solid_silu_mul_batch")?,
                    sigmoid_mul_batch: mk("solid_sigmoid_mul_batch")?,
                    sigmoid_gated_add_batch: mk("solid_sigmoid_gated_add_batch")?,
                    deltanet_conv1d_silu: mk("solid_deltanet_conv1d_silu")?,
                    deltanet_step_gated_norm: mk("solid_deltanet_step_gated_norm")?,
                    deltanet_conv1d_silu_ckpt: mk("solid_deltanet_conv1d_silu_ckpt")?,
                    deltanet_step_gated_norm_ckpt: mk("solid_deltanet_step_gated_norm_ckpt")?,
                    deltanet_conv1d_batch_ckpt: mk("solid_deltanet_conv1d_batch_ckpt")?,
                    deltanet_step_batch_ckpt: mk("solid_deltanet_step_batch_ckpt")?,
                    argmax_s1: mk("solid_argmax_stage1")?,
                    argmax_s2: mk("solid_argmax_stage2")?,
                    adaln_modulate: mk("solid_adaln_modulate")?,
                    device,
                    standalone_queue: OnceLock::new(),
                })
            })
        }

        /// Allocates variable-sized unified memory (`MTLResourceStorageModeShared`) chunks
        /// with exact per-chunk byte lengths (used for zero-compaction per-tier slab pools!).
        pub fn create_shared_variable_chunks_pool(
            &self,
            chunk_byte_lens: &[usize],
        ) -> Result<MetalSharedSlabPool, String> {
            let mut chunks = Vec::with_capacity(chunk_byte_lens.len().max(1));
            let opts = MTLResourceOptions::StorageModeShared;
            autoreleasepool(|_| -> Result<(), String> {
                for &sz in chunk_byte_lens {
                    let bytes = sz.max(64);
                    let buf = self
                        .device
                        .newBufferWithLength_options(bytes, opts)
                        .ok_or_else(|| {
                            format!("Metal variable shared slab chunk alloc ({bytes} B) failed")
                        })?;
                    chunks.push(buf);
                }
                Ok(())
            })?;
            Ok(MetalSharedSlabPool {
                chunks,
                slots_per_chunk: 1,
                bytes_per_slot: 0,
                blocks_per_slot: 0,
            })
        }

        /// Allocates a chunked Apple Silicon Unified Memory (`MTLResourceStorageModeShared`)
        /// raw AoS slab pool holding `capacity_slots` slabs of `bytes_per_slot` bytes each.
        /// Keeps `slots_per_chunk` even whenever `capacity_slots >= 2` so aligned buddy pairs
        /// `(2*p, 2*p+1)` for double-width `Q4_0` slabs NEVER straddle a chunk boundary!
        pub fn create_shared_slab_pool(
            &self,
            capacity_slots: usize,
            bytes_per_slot: usize,
        ) -> Result<MetalSharedSlabPool, String> {
            let cap = capacity_slots.max(1);
            let blocks_per_slot = bytes_per_slot / 20;
            if bytes_per_slot == 0 || bytes_per_slot % 20 != 0 {
                return Err(format!("invalid AoS slab size {bytes_per_slot} (must be multiple of 20)"));
            }
            // Keep each Metal buffer <= 256 MiB for clean unified-memory allocation
            let max_chunk_bytes = 256 * 1024 * 1024usize;
            let mut slots_per_chunk = (max_chunk_bytes / bytes_per_slot).max(1).min(cap);
            if cap >= 2 {
                // Ensure even slots_per_chunk >= 2 so buddy pairs stay in one MTLBuffer chunk
                if slots_per_chunk >= 2 {
                    slots_per_chunk &= !1usize;
                } else {
                    slots_per_chunk = 2.min(cap);
                }
            }
            let n_chunks = (cap + slots_per_chunk - 1) / slots_per_chunk;
            let mut chunks = Vec::with_capacity(n_chunks);
            for ci in 0..n_chunks {
                let slots_here = if ci + 1 == n_chunks {
                    cap - ci * slots_per_chunk
                } else {
                    slots_per_chunk
                };
                let sz = (slots_here * bytes_per_slot).max(64);
                let buf = self
                    .device
                    .newBufferWithLength_options(sz, MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| format!("Metal shared slab buffer alloc failed ({sz} bytes)"))?;
                chunks.push(buf);
            }
            Ok(MetalSharedSlabPool {
                chunks,
                slots_per_chunk,
                bytes_per_slot,
                blocks_per_slot,
            })
        }

        /// Allocates `n_chunks` unified-memory `MTLBuffer` chunks of `bytes_per_chunk` bytes each
        /// for arbitrary-tier (`Q4_0` / `Q3_G64` / `Q2_G64`) dynamic sub-unit slab allocation.
        pub fn create_shared_chunked_byte_pool(
            &self,
            n_chunks: usize,
            bytes_per_chunk: usize,
        ) -> Result<MetalSharedSlabPool, String> {
            let n = n_chunks.max(1);
            let sz = bytes_per_chunk.max(64);
            let mut chunks = Vec::with_capacity(n);
            for _ in 0..n {
                let buf = self
                    .device
                    .newBufferWithLength_options(sz, MTLResourceOptions::StorageModeShared)
                    .ok_or_else(|| format!("Metal shared byte pool alloc failed ({sz} bytes)"))?;
                chunks.push(buf);
            }
            Ok(MetalSharedSlabPool {
                chunks,
                slots_per_chunk: 1,
                bytes_per_slot: sz,
                blocks_per_slot: sz / 4,
            })
        }

        /// Attach zero-copy to an existing `wgpu::Device` backed by Apple Metal.
        ///
        /// Returns `Ok(None)` if the device is not using Metal; `Err` only if MSL compilation fails.
        #[cfg(feature = "wgpu")]
        pub fn try_from_wgpu_device(device: &wgpu::Device) -> Result<Option<Arc<Self>>, String> {
            let raw_dev = unsafe {
                device
                    .as_hal::<wgpu::hal::api::Metal>()
                    .map(|hal_dev| hal_dev.raw_device().clone())
            };
            match raw_dev {
                Some(mtl_dev) => Ok(Some(Arc::new(Self::compile_on_device(mtl_dev)?))),
                None => Ok(None),
            }
        }

        /// Obtain a cached standalone process-wide `MetalMatrixEngine` on the default Apple GPU.
        ///
        /// Ideal for CPU-host Solid modules (Absinthe DiT, Sommelier Firewater micro-predictor)
        /// that want direct unified-memory Metal `simdgroup_matrix` acceleration without owning a
        /// full `wgpu` instance.
        pub fn standalone() -> Option<Arc<Self>> {
            static INSTANCE: OnceLock<Option<Arc<MetalMatrixEngine>>> = OnceLock::new();
            INSTANCE
                .get_or_init(|| {
                    let dev = MTLCreateSystemDefaultDevice()?;
                    match Self::compile_on_device(dev) {
                        Ok(eng) => Some(Arc::new(eng)),
                        Err(e) => {
                            eprintln!("[solid-gpu::metal_matrix] init failed: {e}");
                            None
                        }
                    }
                })
                .clone()
        }

        fn queue(&self) -> Result<&ProtocolObject<dyn MTLCommandQueue>, String> {
            if let Some(q) = self.standalone_queue.get() {
                return Ok(q.as_ref());
            }
            let q = self
                .device
                .newCommandQueue()
                .ok_or_else(|| "failed to create Metal MTLCommandQueue".to_string())?;
            let _ = self.standalone_queue.set(q);
            Ok(self.standalone_queue.get().unwrap().as_ref())
        }

        /// Execute a batch of native Metal `simdgroup_matrix` + transformer dispatches inside a
        /// dedicated `wgpu::CommandEncoder` (zero-copy over existing `wgpu::Buffer` weights!).
        ///
        /// IMPORTANT: The `wgpu::CommandEncoder` passed here must NOT have any prior `wgpu`
        /// compute passes recorded on it (submit separate `CommandEncoder`s in the same
        /// `queue.submit([...])` batch when mixing `wgpu` and raw Metal encoders).
        #[cfg(feature = "wgpu")]
        pub fn encode_on_wgpu_encoder<F>(&self, enc: &mut wgpu::CommandEncoder, f: F) -> Result<(), String>
        where
            F: FnOnce(&MetalMatrixPass<'_>),
        {
            let mut err_out: Option<String> = None;
            unsafe {
                enc.as_hal_mut::<wgpu::hal::api::Metal, _, _>(|hal_enc| {
                    let Some(hal_enc) = hal_enc else {
                        err_out = Some("CommandEncoder is not backed by Apple Metal".to_string());
                        return;
                    };
                    let Some(cmd_buf) = hal_enc.raw_command_buffer() else {
                        err_out = Some("Metal CommandEncoder has no active MTLCommandBuffer".to_string());
                        return;
                    };
                    autoreleasepool(|_| {
                        let Some(mtl_enc) = cmd_buf.computeCommandEncoder() else {
                            err_out = Some("failed to create MTLComputeCommandEncoder".to_string());
                            return;
                        };
                        let pass = MetalMatrixPass {
                            engine: self,
                            enc: &mtl_enc,
                        };
                        f(&pass);
                        mtl_enc.endEncoding();
                    });
                });
            }
            match err_out {
                Some(e) => Err(e),
                None => Ok(()),
            }
        }

        /// Standalone synchronous FP32 matrix multiply `Y[B, M] = X[B, K] * W[M, K]^T` on Apple
        /// Silicon unified memory (`MTLResourceStorageModeShared`) using hardware `simdgroup_matrix`.
        ///
        /// Used directly by **Absinthe** DiT linear layers and **Sommelier** predictor MLPs.
        pub fn gemm_f32(
            &self,
            w: &[f32],
            rows: usize,
            cols: usize,
            x: &[f32],
            batch_size: usize,
        ) -> Result<Vec<f32>, String> {
            if w.len() != rows * cols {
                return Err(format!("gemm_f32: w len {} != {}*{}", w.len(), rows, cols));
            }
            if x.len() != batch_size * cols {
                return Err(format!("gemm_f32: x len {} != {}*{}", x.len(), batch_size, cols));
            }
            if rows == 0 || cols == 0 || batch_size == 0 {
                return Ok(vec![0.0; batch_size * rows]);
            }
            let queue = self.queue()?;
            autoreleasepool(|_| {
                let opts = MTLResourceOptions::StorageModeShared;
                let w_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(w.as_ptr() as *mut _).unwrap(),
                            w.len() * 4,
                            opts,
                        )
                        .ok_or_else(|| "Metal alloc w_buf failed".to_string())?
                };
                let x_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(x.as_ptr() as *mut _).unwrap(),
                            x.len() * 4,
                            opts,
                        )
                        .ok_or_else(|| "Metal alloc x_buf failed".to_string())?
                };
                let y_len = batch_size * rows;
                let y_buf = self
                    .device
                    .newBufferWithLength_options(y_len * 4, opts)
                    .ok_or_else(|| "Metal alloc y_buf failed".to_string())?;

                let cmd_buf = queue
                    .commandBuffer()
                    .ok_or_else(|| "Metal commandBuffer failed".to_string())?;
                let enc = cmd_buf
                    .computeCommandEncoder()
                    .ok_or_else(|| "Metal computeCommandEncoder failed".to_string())?;

                let params = MatmulParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    batch_size: batch_size as u32,
                    out_offset: 0,
                    total_rows: rows as u32,
                    add_residual: 0,
                    block_offset: 0,
                    _pad: 0,
                };
                let (pipe, tile_n) = if batch_size > 8 {
                    (&self.matmul_f32_sgmm32, 32usize)
                } else {
                    (&self.matmul_f32_sgmm8, 8usize)
                };
                enc.setComputePipelineState(pipe);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&params as *const MatmulParams as *mut _).unwrap(),
                        std::mem::size_of::<MatmulParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(&w_buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&y_buf), 0, 3);
                }
                let grid = MTLSize {
                    width: rows.div_ceil(32),
                    height: batch_size.div_ceil(tile_n),
                    depth: 1,
                };
                let tg = MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
                enc.endEncoding();
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();

                let ptr = y_buf.contents().as_ptr() as *const f32;
                let out = unsafe { std::slice::from_raw_parts(ptr, y_len).to_vec() };
                Ok(out)
            })
        }

        /// Standalone synchronous SoA `Q4_0` matrix multiply `Y[B, M] = X[B, K] * W_q4[M, K]^T`
        /// on Apple Silicon unified memory using hardware `simdgroup_matrix`.
        ///
        /// Accepts standard interleaved `Q4_0` bytes (18 bytes/block = 2B f16 scale + 16B nibbles)
        /// or pre-split SoA buffers — used directly by **Absinthe** DiT `Q4_0` blocks!
        pub fn gemm_q4_0_soa(
            &self,
            qs_bytes: &[u8],
            scales: &[f32],
            rows: usize,
            cols: usize,
            x: &[f32],
            batch_size: usize,
        ) -> Result<Vec<f32>, String> {
            let bpr = cols / 32;
            if qs_bytes.len() != rows * bpr * 16 || scales.len() != rows * bpr {
                return Err("gemm_q4_0_soa: weight buffer size mismatch".to_string());
            }
            if x.len() != batch_size * cols {
                return Err("gemm_q4_0_soa: x buffer size mismatch".to_string());
            }
            let queue = self.queue()?;
            autoreleasepool(|_| {
                let opts = MTLResourceOptions::StorageModeShared;
                let qs_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(qs_bytes.as_ptr() as *mut _).unwrap(),
                            qs_bytes.len(),
                            opts,
                        )
                        .ok_or_else(|| "Metal alloc qs_buf failed".to_string())?
                };
                let sc_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(scales.as_ptr() as *mut _).unwrap(),
                            scales.len() * 4,
                            opts,
                        )
                        .ok_or_else(|| "Metal alloc sc_buf failed".to_string())?
                };
                let x_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(x.as_ptr() as *mut _).unwrap(),
                            x.len() * 4,
                            opts,
                        )
                        .ok_or_else(|| "Metal alloc x_buf failed".to_string())?
                };
                let y_len = batch_size * rows;
                let y_buf = self
                    .device
                    .newBufferWithLength_options(y_len * 4, opts)
                    .ok_or_else(|| "Metal alloc y_buf failed".to_string())?;

                let cmd_buf = queue
                    .commandBuffer()
                    .ok_or_else(|| "Metal commandBuffer failed".to_string())?;
                let enc = cmd_buf
                    .computeCommandEncoder()
                    .ok_or_else(|| "Metal computeCommandEncoder failed".to_string())?;

                let params = MatmulParams {
                    rows: rows as u32,
                    cols: cols as u32,
                    batch_size: batch_size as u32,
                    out_offset: 0,
                    total_rows: rows as u32,
                    add_residual: 0,
                    block_offset: 0,
                    _pad: 0,
                };
                let (pipe, tile_n) = if batch_size > 8 {
                    (&self.matmul_q4_sgmm32, 32usize)
                } else {
                    (&self.matmul_q4_sgmm8, 8usize)
                };
                enc.setComputePipelineState(pipe);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&params as *const MatmulParams as *mut _).unwrap(),
                        std::mem::size_of::<MatmulParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(&qs_buf), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&sc_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 3);
                    enc.setBuffer_offset_atIndex(Some(&y_buf), 0, 4);
                }
                let grid = MTLSize {
                    width: rows.div_ceil(32),
                    height: batch_size.div_ceil(tile_n),
                    depth: 1,
                };
                let tg = MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                };
                enc.dispatchThreadgroups_threadsPerThreadgroup(grid, tg);
                enc.endEncoding();
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();

                let ptr = y_buf.contents().as_ptr() as *const f32;
                let out = unsafe { std::slice::from_raw_parts(ptr, y_len).to_vec() };
                Ok(out)
            })
        }

        /// Standalone synchronous verification helper exercising all three AoS `Q2_G64` kernels
        /// (`solid_moe_gate_up_silu_q2_1tok`, `solid_matvec_q2_0_aos_slab`,
        /// `solid_matmul_q2_0_aos_slab_sgmm8`) on unified memory `MetalSharedSlabPool`.
        #[cfg(test)]
        pub fn test_q2_aos_kernels(
            &self,
            slab_bytes: &[u8],
            hd: usize,
            d: usize,
            x: &[f32],
            batch_size: usize,
            tok_weights: &[f32; 24],
        ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
            let queue = self.queue()?;
            let pool = self.create_shared_slab_pool(2, slab_bytes.len())?;
            pool.write_slot_raw(0, slab_bytes);
            let m_u32 = (((hd * d) / 64) * 5) as u32;
            autoreleasepool(|_| {
                let opts = MTLResourceOptions::StorageModeShared;
                let x_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(x.as_ptr() as *mut _).unwrap(),
                            x.len() * 4,
                            opts,
                        )
                        .ok_or_else(|| "Metal alloc x_buf failed".to_string())?
                };
                let h1_buf = self
                    .device
                    .newBufferWithLength_options(hd * 4, opts)
                    .ok_or_else(|| "Metal alloc h1_buf failed".to_string())?;
                let y1_buf = self
                    .device
                    .newBufferWithLength_options(batch_size * d * 4, opts)
                    .ok_or_else(|| "Metal alloc y1_buf failed".to_string())?;
                let y_batch_buf = self
                    .device
                    .newBufferWithLength_options(batch_size * hd * 4, opts)
                    .ok_or_else(|| "Metal alloc y_batch_buf failed".to_string())?;

                let cmd_buf = queue.commandBuffer().ok_or("cmdBuf failed")?;
                let enc = cmd_buf.computeCommandEncoder().ok_or("enc failed")?;

                // 1. 1-token fused gate+up+silu on token 0
                let gu_p = MoeGateUp1TokParams {
                    rows: hd as u32,
                    cols: d as u32,
                    gate_block_offset: 0,
                    up_block_offset: m_u32,
                    tok_idx: 0,
                    _p5: 0,
                    _p6: 0,
                    _p7: 0,
                };
                enc.setComputePipelineState(&self.moe_gate_up_silu_q2_1tok);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&gu_p as *const _ as *mut _).unwrap(),
                        std::mem::size_of::<MoeGateUp1TokParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(pool.chunk_buffer(0)), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&h1_buf), 0, 3);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: hd.div_ceil(8), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );

                // 2. 1-token down matvec on token 0 with router weight tok_weights[0]
                let mv_p = SlabMv1TokParams {
                    rows: d as u32,
                    cols: hd as u32,
                    block_offset: 2 * m_u32,
                    tok_idx: 0,
                    scale_bits: tok_weights[0].to_bits(),
                    add_residual: 0,
                    _p6: 0,
                    _p7: 0,
                };
                enc.setComputePipelineState(&self.matvec_q2_aos_slab);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&mv_p as *const _ as *mut _).unwrap(),
                        std::mem::size_of::<SlabMv1TokParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(pool.chunk_buffer(0)), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&h1_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&y1_buf), 0, 3);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: d.div_ceil(16), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );

                // 3. Batched sgmm8 gate projection across all `batch_size` tokens
                let mm_p = MatmulParams {
                    rows: hd as u32,
                    cols: d as u32,
                    batch_size: batch_size as u32,
                    out_offset: 0,
                    total_rows: hd as u32,
                    add_residual: 0,
                    block_offset: 0,
                    _pad: 0,
                };
                enc.setComputePipelineState(&self.matmul_q2_aos_slab_sgmm8);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&mm_p as *const _ as *mut _).unwrap(),
                        std::mem::size_of::<MatmulParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(pool.chunk_buffer(0)), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&y_batch_buf), 0, 3);
                    enc.setBytes_length_atIndex(
                        NonNull::new(tok_weights.as_ptr() as *mut _).unwrap(),
                        std::mem::size_of::<[f32; 24]>(),
                        4,
                    );
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: hd.div_ceil(32),
                        height: batch_size.div_ceil(8),
                        depth: 1,
                    },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );

                enc.endEncoding();
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();

                let h1 = unsafe {
                    std::slice::from_raw_parts(h1_buf.contents().as_ptr() as *const f32, hd).to_vec()
                };
                let y1 = unsafe {
                    std::slice::from_raw_parts(y1_buf.contents().as_ptr() as *const f32, d).to_vec()
                };
                let yb = unsafe {
                    std::slice::from_raw_parts(
                        y_batch_buf.contents().as_ptr() as *const f32,
                        batch_size * hd,
                    )
                    .to_vec()
                };
                Ok((h1, y1, yb))
            })
        }

        /// Standalone synchronous verification helper exercising all three AoS `Q3_G64` kernels
        /// (`solid_moe_gate_up_silu_q3_1tok`, `solid_matvec_q3_0_aos_slab`,
        /// `solid_matmul_q3_0_aos_slab_sgmm8`) on unified memory `MetalSharedSlabPool`.
        #[cfg(test)]
        /// Unit-test helper verifying Sommelier v9 `PBP4_G64` mixed Level-2/3/4 Mega-Batched
        /// Metal kernels (both `1tok` and `sgmm8`) against CPU reference.
        #[allow(clippy::too_many_arguments)]
        pub fn test_pbp4_mega_kernels(
            &self,
            p2_slabs: &[Vec<u8>],
            p3_slabs: &[Vec<u8>],
            p4_slabs: &[Vec<u8>],
            levels: &[u32],
            hd: usize,
            d: usize,
            x: &[f32],
            batch_size: usize,
            tok_weights: &[[f32; 8]],
            gamma_q2: f32,
            gamma_q3: f32,
        ) -> Result<(Vec<f32>, Vec<f32>), String> {
            let queue = self.queue()?;
            let n_exp = p2_slabs.len();
            let p2_sz = p2_slabs[0].len();
            let p3_sz = p3_slabs[0].len();
            let p4_sz = p4_slabs[0].len();
            let p2_pool = self.create_shared_chunked_byte_pool(1, p2_sz * n_exp.max(1) + 64)?;
            let p2_scr = self.create_shared_chunked_byte_pool(1, p2_sz + 64)?;
            let p3_pool = self.create_shared_chunked_byte_pool(1, p3_sz * n_exp.max(1) + 64)?;
            let p3_scr = self.create_shared_chunked_byte_pool(1, p3_sz + 64)?;
            let p4_pool = self.create_shared_chunked_byte_pool(1, p4_sz * n_exp.max(1) + 64)?;
            let p4_scr = self.create_shared_chunked_byte_pool(1, p4_sz + 64)?;
            for i in 0..n_exp {
                p2_pool.write_chunk_bytes(0, i * p2_sz, &p2_slabs[i]);
                p3_pool.write_chunk_bytes(0, i * p3_sz, &p3_slabs[i]);
                p4_pool.write_chunk_bytes(0, i * p4_sz, &p4_slabs[i]);
            }
            let m2 = ((hd * d) / 64 * 5) as u32;
            let m3 = ((hd * d) / 64 * 2) as u32;
            let mut descs = Vec::with_capacity(n_exp);
            for i in 0..n_exp {
                let off2 = (i * p2_sz / 4) as u32;
                let off3 = (i * p3_sz / 4) as u32;
                let off4 = (i * p4_sz / 4) as u32;
                descs.push(Pbp4MegaExpertDesc {
                    p2_chunk: 0,
                    p3_chunk: 0,
                    p4_chunk: 0,
                    level: levels[i],
                    p2_gate_off: off2,
                    p2_up_off: off2 + m2,
                    p2_down_off: off2 + 2 * m2,
                    p3_gate_off: off3,
                    p3_up_off: off3 + m3,
                    p3_down_off: off3 + 2 * m3,
                    p4_gate_off: off4,
                    p4_up_off: off4 + m3,
                    p4_down_off: off4 + 2 * m3,
                    slot_idx: i as u32,
                    sole_tok: 0,
                    scale_bits: tok_weights[i][0].to_bits(),
                });
            }
            autoreleasepool(|_| {
                let opts = MTLResourceOptions::StorageModeShared;
                let x_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(x.as_ptr() as *mut _).unwrap(),
                            x.len() * 4,
                            opts,
                        )
                        .ok_or("x_buf alloc failed")?
                };
                let h_buf = self
                    .device
                    .newBufferWithLength_options(n_exp * batch_size * hd * 4, opts)
                    .ok_or("h_buf alloc failed")?;
                let y1_buf = self
                    .device
                    .newBufferWithLength_options(d * 4, opts)
                    .ok_or("y1_buf alloc failed")?;
                let yb_buf = self
                    .device
                    .newBufferWithLength_options(batch_size * d * 4, opts)
                    .ok_or("yb_buf alloc failed")?;
                unsafe {
                    std::ptr::write_bytes(y1_buf.contents().as_ptr() as *mut u8, 0, d * 4);
                    std::ptr::write_bytes(yb_buf.contents().as_ptr() as *mut u8, 0, batch_size * d * 4);
                }

                let bind_pools = |enc: &ProtocolObject<dyn MTLComputeCommandEncoder>| unsafe {
                    for ci in 0..4usize {
                        enc.setBuffer_offset_atIndex(Some(p2_pool.chunk_buffer(0)), 0, 4 + ci);
                    }
                    enc.setBuffer_offset_atIndex(Some(p2_scr.chunk_buffer(0)), 0, 8);
                    for ci in 0..2usize {
                        enc.setBuffer_offset_atIndex(Some(p3_pool.chunk_buffer(0)), 0, 9 + ci);
                    }
                    enc.setBuffer_offset_atIndex(Some(p3_scr.chunk_buffer(0)), 0, 11);
                    for ci in 0..2usize {
                        enc.setBuffer_offset_atIndex(Some(p4_pool.chunk_buffer(0)), 0, 12 + ci);
                    }
                    enc.setBuffer_offset_atIndex(Some(p4_scr.chunk_buffer(0)), 0, 14);
                };

                let cmd = queue.commandBuffer().ok_or("cmd failed")?;
                let enc = cmd.computeCommandEncoder().ok_or("enc failed")?;
                let p_gu_1 = Pbp4MegaParams {
                    rows: hd as u32,
                    cols: d as u32,
                    batch_size: 1,
                    n_experts: n_exp as u32,
                    gamma_q2_bits: gamma_q2.to_bits(),
                    gamma_q3_bits: gamma_q3.to_bits(),
                    _p6: 0,
                    _p7: 0,
                };
                let p_dn_1 = Pbp4MegaParams {
                    rows: d as u32,
                    cols: hd as u32,
                    ..p_gu_1
                };
                // 1. 1tok gate+up+silu -> down_reduce
                enc.setComputePipelineState(&self.moe_pbp4_mega_gate_up_silu_1tok);
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::new(&p_gu_1 as *const _ as *mut _).unwrap(), std::mem::size_of::<Pbp4MegaParams>(), 0);
                    enc.setBytes_length_atIndex(NonNull::new(descs.as_ptr() as *mut _).unwrap(), std::mem::size_of_val(descs.as_slice()), 1);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&h_buf), 0, 3);
                }
                bind_pools(&enc);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: hd.div_ceil(8), height: 1, depth: n_exp },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                enc.setComputePipelineState(&self.moe_pbp4_mega_down_reduce_1tok);
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::new(&p_dn_1 as *const _ as *mut _).unwrap(), std::mem::size_of::<Pbp4MegaParams>(), 0);
                    enc.setBytes_length_atIndex(NonNull::new(descs.as_ptr() as *mut _).unwrap(), std::mem::size_of_val(descs.as_slice()), 1);
                    enc.setBuffer_offset_atIndex(Some(&h_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&y1_buf), 0, 3);
                }
                bind_pools(&enc);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: d.div_ceil(16), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );

                // 2. sgmm8 batch gate+up+silu -> down_reduce
                let p_gu_b = Pbp4MegaParams { batch_size: batch_size as u32, ..p_gu_1 };
                let p_dn_b = Pbp4MegaParams { rows: d as u32, cols: hd as u32, ..p_gu_b };
                enc.setComputePipelineState(&self.moe_pbp4_mega_gate_up_silu_sgmm8);
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::new(&p_gu_b as *const _ as *mut _).unwrap(), std::mem::size_of::<Pbp4MegaParams>(), 0);
                    enc.setBytes_length_atIndex(NonNull::new(descs.as_ptr() as *mut _).unwrap(), std::mem::size_of_val(descs.as_slice()), 1);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&h_buf), 0, 3);
                }
                bind_pools(&enc);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: hd.div_ceil(32), height: 1, depth: n_exp },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                enc.setComputePipelineState(&self.moe_pbp4_mega_down_reduce_sgmm8);
                unsafe {
                    enc.setBytes_length_atIndex(NonNull::new(&p_dn_b as *const _ as *mut _).unwrap(), std::mem::size_of::<Pbp4MegaParams>(), 0);
                    enc.setBytes_length_atIndex(NonNull::new(descs.as_ptr() as *mut _).unwrap(), std::mem::size_of_val(descs.as_slice()), 1);
                    enc.setBuffer_offset_atIndex(Some(&h_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&yb_buf), 0, 3);
                    enc.setBytes_length_atIndex(NonNull::new(tok_weights.as_ptr() as *mut _).unwrap(), std::mem::size_of_val(tok_weights), 15);
                }
                bind_pools(&enc);
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: d.div_ceil(32), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );
                enc.endEncoding();
                cmd.commit();
                cmd.waitUntilCompleted();

                let mut y1 = vec![0.0f32; d];
                let mut yb = vec![0.0f32; batch_size * d];
                unsafe {
                    std::ptr::copy_nonoverlapping(y1_buf.contents().as_ptr() as *const f32, y1.as_mut_ptr(), d);
                    std::ptr::copy_nonoverlapping(yb_buf.contents().as_ptr() as *const f32, yb.as_mut_ptr(), batch_size * d);
                }
                Ok((y1, yb))
            })
        }

        pub fn test_q3_aos_kernels(
            &self,
            slab_bytes: &[u8],
            hd: usize,
            d: usize,
            x: &[f32],
            batch_size: usize,
            tok_weights: &[f32; 24],
        ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
            let queue = self.queue()?;
            let pool = self.create_shared_chunked_byte_pool(1, slab_bytes.len() * 2)?;
            // Write at non-zero 4-byte-aligned offset (7 u32 words = 28 bytes) to verify u32 offset math!
            let base_u32 = 7u32;
            pool.write_chunk_bytes(0, (base_u32 * 4) as usize, slab_bytes);
            let m_u32 = (((hd * d) / 64) * 7) as u32;
            autoreleasepool(|_| {
                let opts = MTLResourceOptions::StorageModeShared;
                let x_buf = unsafe {
                    self.device
                        .newBufferWithBytes_length_options(
                            NonNull::new(x.as_ptr() as *mut _).unwrap(),
                            x.len() * 4,
                            opts,
                        )
                        .ok_or_else(|| "Metal alloc x_buf failed".to_string())?
                };
                let h1_buf = self
                    .device
                    .newBufferWithLength_options(hd * 4, opts)
                    .ok_or_else(|| "Metal alloc h1_buf failed".to_string())?;
                let y1_buf = self
                    .device
                    .newBufferWithLength_options(batch_size * d * 4, opts)
                    .ok_or_else(|| "Metal alloc y1_buf failed".to_string())?;
                let y_batch_buf = self
                    .device
                    .newBufferWithLength_options(batch_size * hd * 4, opts)
                    .ok_or_else(|| "Metal alloc y_batch_buf failed".to_string())?;

                let cmd_buf = queue.commandBuffer().ok_or("cmdBuf failed")?;
                let enc = cmd_buf.computeCommandEncoder().ok_or("enc failed")?;

                let gu_p = MoeGateUp1TokParams {
                    rows: hd as u32,
                    cols: d as u32,
                    gate_block_offset: base_u32,
                    up_block_offset: base_u32 + m_u32,
                    tok_idx: 0,
                    _p5: 0,
                    _p6: 0,
                    _p7: 0,
                };
                enc.setComputePipelineState(&self.moe_gate_up_silu_q3_1tok);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&gu_p as *const _ as *mut _).unwrap(),
                        std::mem::size_of::<MoeGateUp1TokParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(pool.chunk_buffer(0)), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&h1_buf), 0, 3);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: hd.div_ceil(8), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );

                let mv_p = SlabMv1TokParams {
                    rows: d as u32,
                    cols: hd as u32,
                    block_offset: base_u32 + 2 * m_u32,
                    tok_idx: 0,
                    scale_bits: tok_weights[0].to_bits(),
                    add_residual: 0,
                    _p6: 0,
                    _p7: 0,
                };
                enc.setComputePipelineState(&self.matvec_q3_aos_slab);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&mv_p as *const _ as *mut _).unwrap(),
                        std::mem::size_of::<SlabMv1TokParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(pool.chunk_buffer(0)), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&h1_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&y1_buf), 0, 3);
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize { width: d.div_ceil(16), height: 1, depth: 1 },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );

                let mm_p = MatmulParams {
                    rows: hd as u32,
                    cols: d as u32,
                    batch_size: batch_size as u32,
                    out_offset: 0,
                    total_rows: hd as u32,
                    add_residual: 0,
                    block_offset: base_u32,
                    _pad: 0,
                };
                enc.setComputePipelineState(&self.matmul_q3_aos_slab_sgmm8);
                unsafe {
                    enc.setBytes_length_atIndex(
                        NonNull::new(&mm_p as *const _ as *mut _).unwrap(),
                        std::mem::size_of::<MatmulParams>(),
                        0,
                    );
                    enc.setBuffer_offset_atIndex(Some(pool.chunk_buffer(0)), 0, 1);
                    enc.setBuffer_offset_atIndex(Some(&x_buf), 0, 2);
                    enc.setBuffer_offset_atIndex(Some(&y_batch_buf), 0, 3);
                    enc.setBytes_length_atIndex(
                        NonNull::new(tok_weights.as_ptr() as *mut _).unwrap(),
                        std::mem::size_of::<[f32; 24]>(),
                        4,
                    );
                }
                enc.dispatchThreadgroups_threadsPerThreadgroup(
                    MTLSize {
                        width: hd.div_ceil(32),
                        height: batch_size.div_ceil(8),
                        depth: 1,
                    },
                    MTLSize { width: 128, height: 1, depth: 1 },
                );

                enc.endEncoding();
                cmd_buf.commit();
                cmd_buf.waitUntilCompleted();

                let h1 = unsafe {
                    std::slice::from_raw_parts(h1_buf.contents().as_ptr() as *const f32, hd).to_vec()
                };
                let y1 = unsafe {
                    std::slice::from_raw_parts(y1_buf.contents().as_ptr() as *const f32, d).to_vec()
                };
                let yb = unsafe {
                    std::slice::from_raw_parts(
                        y_batch_buf.contents().as_ptr() as *const f32,
                        batch_size * hd,
                    )
                    .to_vec()
                };
                Ok((h1, y1, yb))
            })
        }
    }

    /// Zero-copy native Metal compute pass operating directly over `wgpu::Buffer` handles.
    #[cfg(feature = "wgpu")]
    pub struct MetalMatrixPass<'a> {
        engine: &'a MetalMatrixEngine,
        enc: &'a ProtocolObject<dyn MTLComputeCommandEncoder>,
    }

    #[cfg(feature = "wgpu")]
    impl<'a> MetalMatrixPass<'a> {
        #[inline]
        fn bind_wgpu_buf(&self, buf: &wgpu::Buffer, index: usize) {
            unsafe {
                if let Some(hal_buf) = buf.as_hal::<wgpu::hal::api::Metal>() {
                    self.enc
                        .setBuffer_offset_atIndex(Some(hal_buf.raw_handle()), 0, index);
                }
            }
        }

        #[inline]
        fn set_params<T: Copy>(&self, val: &T, index: usize) {
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(val as *const T as *mut _).unwrap(),
                    std::mem::size_of::<T>(),
                    index,
                );
            }
        }

        #[inline]
        fn dispatch(&self, gx: u32, gy: u32, gz: u32, tx: u32, ty: u32, tz: u32) {
            if gx == 0 || gy == 0 || gz == 0 {
                return;
            }
            self.enc.dispatchThreadgroups_threadsPerThreadgroup(
                MTLSize {
                    width: gx as usize,
                    height: gy as usize,
                    depth: gz as usize,
                },
                MTLSize {
                    width: tx as usize,
                    height: ty as usize,
                    depth: tz as usize,
                },
            );
        }

        /// Hardware `simdgroup_matrix` SoA `Q4_0` GEMM (`matvec` for `B == 1`, `32x8` for `B <= 8`, `32x32` for `B > 8`).
        pub fn matmul_q4_0(
            &self,
            qs: &wgpu::Buffer,
            scales: &wgpu::Buffer,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: MatmulParams,
        ) {
            if params.batch_size == 1 {
                self.enc
                    .setComputePipelineState(&self.engine.matvec_q4_soa);
                self.set_params(&params, 0);
                self.bind_wgpu_buf(qs, 1);
                self.bind_wgpu_buf(scales, 2);
                self.bind_wgpu_buf(x, 3);
                self.bind_wgpu_buf(out_y, 4);
                self.dispatch(params.rows.div_ceil(8), 1, 1, 128, 1, 1);
                return;
            }
            let (pipe, tile_n) = if params.batch_size > 8 {
                (&self.engine.matmul_q4_sgmm32, 32u32)
            } else {
                (&self.engine.matmul_q4_sgmm8, 8u32)
            };
            self.enc.setComputePipelineState(pipe);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qs, 1);
            self.bind_wgpu_buf(scales, 2);
            self.bind_wgpu_buf(x, 3);
            self.bind_wgpu_buf(out_y, 4);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(tile_n),
                1,
                128,
                1,
                1,
            );
        }

        /// Zero-copy 1-token AoS `Q4_0` fused MoE `SiLU(gate(x)) * up(x)` directly from `MetalSharedSlabPool`.
        pub fn moe_gate_up_silu_aos_1tok(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MoeGateUp1TokParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.moe_gate_up_silu_aos_1tok);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.dispatch(params.rows.div_ceil(8), 1, 1, 128, 1, 1);
        }

        /// Zero-copy 1-token AoS `Q4_0` MoE `down(h) * wt` projection directly from `MetalSharedSlabPool`.
        pub fn matvec_q4_0_aos_slab(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: SlabMv1TokParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matvec_q4_aos_slab);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.dispatch(params.rows.div_ceil(8), 1, 1, 128, 1, 1);
        }

        /// Zero-copy batched AoS `Q4_0` hardware `simdgroup_matrix` MoE GEMM (`B = 2..=24`) directly from `MetalSharedSlabPool`.
        pub fn matmul_q4_0_aos_slab_inline(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            tok_weights: &[f32; 24],
            params: MatmulParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matmul_q4_aos_slab_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.set_params(tok_weights, 4);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Zero-copy batched AoS `Q4_0` fused MoE `SiLU(gate(x)) * up(x)` (`B = 2..=24`, single launch!).
        pub fn moe_gate_up_silu_q4_sgmm8(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MoeGateUpBatchParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.moe_gate_up_silu_q4_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Zero-copy 1-token AoS `Q2_G64` fused MoE `SiLU(gate(x)) * up(x)` directly from `MetalSharedSlabPool`.
        pub fn moe_gate_up_silu_q2_1tok(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MoeGateUp1TokParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.moe_gate_up_silu_q2_1tok);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.dispatch(params.rows.div_ceil(8), 1, 1, 128, 1, 1);
        }

        /// Zero-copy 1-token AoS `Q2_G64` MoE `down(h) * wt` projection directly from `MetalSharedSlabPool`.
        pub fn matvec_q2_0_aos_slab(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: SlabMv1TokParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matvec_q2_aos_slab);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.dispatch(params.rows.div_ceil(16), 1, 1, 128, 1, 1);
        }

        /// Zero-copy batched AoS `Q2_G64` fused MoE `SiLU(gate(x)) * up(x)` (`B = 2..=24`, single launch!).
        pub fn moe_gate_up_silu_q2_sgmm8(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MoeGateUpBatchParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.moe_gate_up_silu_q2_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Zero-copy batched AoS `Q2_G64` hardware `simdgroup_matrix` MoE GEMM (`B = 2..=24`) directly from `MetalSharedSlabPool`.
        pub fn matmul_q2_0_aos_slab_inline(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            tok_weights: &[f32; 24],
            params: MatmulParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matmul_q2_aos_slab_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.set_params(tok_weights, 4);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Zero-copy 1-token AoS `Q3_G64` fused MoE `SiLU(gate(x)) * up(x)` directly from `MetalSharedSlabPool`.
        pub fn moe_gate_up_silu_q3_1tok(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MoeGateUp1TokParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.moe_gate_up_silu_q3_1tok);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.dispatch(params.rows.div_ceil(8), 1, 1, 128, 1, 1);
        }

        /// Zero-copy 1-token AoS `Q3_G64` MoE `down(h) * wt` projection directly from `MetalSharedSlabPool`.
        pub fn matvec_q3_0_aos_slab(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: SlabMv1TokParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matvec_q3_aos_slab);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.dispatch(params.rows.div_ceil(16), 1, 1, 128, 1, 1);
        }

        /// Zero-copy batched AoS `Q3_G64` fused MoE `SiLU(gate(x)) * up(x)` (`B = 2..=24`, single launch!).
        pub fn moe_gate_up_silu_q3_sgmm8(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MoeGateUpBatchParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.moe_gate_up_silu_q3_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        #[inline]
        fn bind_mega_chunks(&self, pool: &MetalSharedSlabPool, scratch_pool: &MetalSharedSlabPool) {
            let nc = pool.num_chunks().max(1);
            unsafe {
                for i in 0..8usize {
                    let ci = i.min(nc - 1);
                    self.enc
                        .setBuffer_offset_atIndex(Some(pool.chunk_buffer(ci)), 0, 4 + i);
                }
                self.enc
                    .setBuffer_offset_atIndex(Some(scratch_pool.chunk_buffer(0)), 0, 12);
            }
        }

        /// Mega-batched 1-token MoE `SiLU(gate(x)) * up(x)` across ALL chunks & ALL tiers (`<= 32` experts in ONE launch!).
        pub fn moe_mega_gate_up_silu_1tok(
            &self,
            pool: &MetalSharedSlabPool,
            scratch_pool: &MetalSharedSlabPool,
            descs: &[MegaExpertDesc],
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MegaMoeParams,
        ) {
            debug_assert!(!descs.is_empty() && descs.len() <= 32);
            self.enc
                .setComputePipelineState(&self.engine.moe_mega_gate_up_silu_1tok);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.bind_mega_chunks(pool, scratch_pool);
            self.dispatch(params.rows.div_ceil(8), 1, params.n_experts, 128, 1, 1);
        }

        /// Mega-batched 1-token MoE `down(h) * wt` reduction across ALL chunks & ALL tiers (ONE launch, ZERO barriers!).
        pub fn moe_mega_down_reduce_1tok(
            &self,
            pool: &MetalSharedSlabPool,
            scratch_pool: &MetalSharedSlabPool,
            descs: &[MegaExpertDesc],
            h_in: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: MegaMoeParams,
        ) {
            debug_assert!(!descs.is_empty() && descs.len() <= 32);
            self.enc
                .setComputePipelineState(&self.engine.moe_mega_down_reduce_1tok);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(h_in, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.bind_mega_chunks(pool, scratch_pool);
            self.dispatch(params.rows.div_ceil(16), params.batch_size, 1, 128, 1, 1);
        }

        /// Mega-batched `B = 2..=8` MoE `SiLU(gate(x)) * up(x)` across ALL chunks & ALL tiers (`<= 32` experts in ONE launch!).
        pub fn moe_mega_gate_up_silu_sgmm8(
            &self,
            pool: &MetalSharedSlabPool,
            scratch_pool: &MetalSharedSlabPool,
            descs: &[MegaExpertDesc],
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: MegaMoeParams,
        ) {
            debug_assert!(!descs.is_empty() && descs.len() <= 32 && params.batch_size <= 8);
            self.enc
                .setComputePipelineState(&self.engine.moe_mega_gate_up_silu_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.bind_mega_chunks(pool, scratch_pool);
            self.dispatch(params.rows.div_ceil(32), 1, params.n_experts, 128, 1, 1);
        }

        /// Mega-batched `B = 2..=8` MoE `down(h) * tok_w` reduction across ALL chunks & ALL tiers (ONE launch, ZERO barriers!).
        #[allow(clippy::too_many_arguments)]
        pub fn moe_mega_down_reduce_sgmm8(
            &self,
            pool: &MetalSharedSlabPool,
            scratch_pool: &MetalSharedSlabPool,
            descs: &[MegaExpertDesc],
            tok_weights: &[[f32; 8]],
            h_in: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: MegaMoeParams,
        ) {
            debug_assert!(
                !descs.is_empty()
                    && descs.len() <= 32
                    && tok_weights.len() == descs.len()
                    && params.batch_size <= 8
            );
            self.enc
                .setComputePipelineState(&self.engine.moe_mega_down_reduce_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(h_in, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.bind_mega_chunks(pool, scratch_pool);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(tok_weights.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(tok_weights),
                    13,
                );
            }
            self.dispatch(params.rows.div_ceil(32), 1, 1, 128, 1, 1);
        }

        fn bind_pbp4_pools(
            &self,
            p2_pool: &MetalSharedSlabPool,
            p2_scr: &MetalSharedSlabPool,
            p3_pool: &MetalSharedSlabPool,
            p3_scr: &MetalSharedSlabPool,
            p4_pool: &MetalSharedSlabPool,
            p4_scr: &MetalSharedSlabPool,
        ) {
            unsafe {
                let n2 = p2_pool.num_chunks();
                for ci in 0..4usize {
                    let buf = if n2 > 0 {
                        p2_pool.chunk_buffer(ci.min(n2 - 1))
                    } else {
                        p2_scr.chunk_buffer(0)
                    };
                    self.enc.setBuffer_offset_atIndex(Some(buf), 0, 4 + ci);
                }
                self.enc
                    .setBuffer_offset_atIndex(Some(p2_scr.chunk_buffer(0)), 0, 8);
                let n3 = p3_pool.num_chunks();
                for ci in 0..2usize {
                    let buf = if n3 > 0 {
                        p3_pool.chunk_buffer(ci.min(n3 - 1))
                    } else {
                        p3_scr.chunk_buffer(0)
                    };
                    self.enc.setBuffer_offset_atIndex(Some(buf), 0, 9 + ci);
                }
                self.enc
                    .setBuffer_offset_atIndex(Some(p3_scr.chunk_buffer(0)), 0, 11);
                let n4 = p4_pool.num_chunks();
                for ci in 0..2usize {
                    let buf = if n4 > 0 {
                        p4_pool.chunk_buffer(ci.min(n4 - 1))
                    } else {
                        p4_scr.chunk_buffer(0)
                    };
                    self.enc.setBuffer_offset_atIndex(Some(buf), 0, 12 + ci);
                }
                self.enc
                    .setBuffer_offset_atIndex(Some(p4_scr.chunk_buffer(0)), 0, 14);
            }
        }

        /// Sommelier v9 `PBP4_G64` 1-token Mega-Batched `SiLU(gate(x)) * up(x)` across mixed L2/L3/L4 experts!
        #[allow(clippy::too_many_arguments)]
        pub fn moe_pbp4_mega_gate_up_silu_1tok(
            &self,
            p2_pool: &MetalSharedSlabPool,
            p2_scr: &MetalSharedSlabPool,
            p3_pool: &MetalSharedSlabPool,
            p3_scr: &MetalSharedSlabPool,
            p4_pool: &MetalSharedSlabPool,
            p4_scr: &MetalSharedSlabPool,
            descs: &[Pbp4MegaExpertDesc],
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: Pbp4MegaParams,
        ) {
            debug_assert!(!descs.is_empty() && descs.len() <= 32);
            self.enc
                .setComputePipelineState(&self.engine.moe_pbp4_mega_gate_up_silu_1tok);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.bind_pbp4_pools(p2_pool, p2_scr, p3_pool, p3_scr, p4_pool, p4_scr);
            self.dispatch(params.rows.div_ceil(8), 1, params.n_experts, 128, 1, 1);
        }

        /// Sommelier v9 `PBP4_G64` 1-token Mega-Batched `down(h) * wt` reduction across mixed L2/L3/L4 experts!
        #[allow(clippy::too_many_arguments)]
        pub fn moe_pbp4_mega_down_reduce_1tok(
            &self,
            p2_pool: &MetalSharedSlabPool,
            p2_scr: &MetalSharedSlabPool,
            p3_pool: &MetalSharedSlabPool,
            p3_scr: &MetalSharedSlabPool,
            p4_pool: &MetalSharedSlabPool,
            p4_scr: &MetalSharedSlabPool,
            descs: &[Pbp4MegaExpertDesc],
            h_in: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: Pbp4MegaParams,
        ) {
            debug_assert!(!descs.is_empty() && descs.len() <= 32);
            self.enc
                .setComputePipelineState(&self.engine.moe_pbp4_mega_down_reduce_1tok);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(h_in, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.bind_pbp4_pools(p2_pool, p2_scr, p3_pool, p3_scr, p4_pool, p4_scr);
            self.dispatch(params.rows.div_ceil(16), params.batch_size, 1, 128, 1, 1);
        }

        /// Sommelier v9 `PBP4_G64` `B = 2..=8` Mega-Batched `SiLU(gate(x)) * up(x)` across mixed L2/L3/L4 experts!
        #[allow(clippy::too_many_arguments)]
        pub fn moe_pbp4_mega_gate_up_silu_sgmm8(
            &self,
            p2_pool: &MetalSharedSlabPool,
            p2_scr: &MetalSharedSlabPool,
            p3_pool: &MetalSharedSlabPool,
            p3_scr: &MetalSharedSlabPool,
            p4_pool: &MetalSharedSlabPool,
            p4_scr: &MetalSharedSlabPool,
            descs: &[Pbp4MegaExpertDesc],
            x: &wgpu::Buffer,
            out_h: &wgpu::Buffer,
            params: Pbp4MegaParams,
        ) {
            debug_assert!(!descs.is_empty() && descs.len() <= 32 && params.batch_size <= 8);
            self.enc
                .setComputePipelineState(&self.engine.moe_pbp4_mega_gate_up_silu_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_h, 3);
            self.bind_pbp4_pools(p2_pool, p2_scr, p3_pool, p3_scr, p4_pool, p4_scr);
            self.dispatch(params.rows.div_ceil(32), 1, params.n_experts, 128, 1, 1);
        }

        /// Sommelier v9 `PBP4_G64` `B = 2..=8` Mega-Batched `down(h) * tok_w` reduction across mixed L2/L3/L4 experts!
        #[allow(clippy::too_many_arguments)]
        pub fn moe_pbp4_mega_down_reduce_sgmm8(
            &self,
            p2_pool: &MetalSharedSlabPool,
            p2_scr: &MetalSharedSlabPool,
            p3_pool: &MetalSharedSlabPool,
            p3_scr: &MetalSharedSlabPool,
            p4_pool: &MetalSharedSlabPool,
            p4_scr: &MetalSharedSlabPool,
            descs: &[Pbp4MegaExpertDesc],
            tok_weights: &[[f32; 8]],
            h_in: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: Pbp4MegaParams,
        ) {
            debug_assert!(
                !descs.is_empty()
                    && descs.len() <= 32
                    && tok_weights.len() == descs.len()
                    && params.batch_size <= 8
            );
            self.enc
                .setComputePipelineState(&self.engine.moe_pbp4_mega_down_reduce_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(descs.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(descs),
                    1,
                );
            }
            self.bind_wgpu_buf(h_in, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.bind_pbp4_pools(p2_pool, p2_scr, p3_pool, p3_scr, p4_pool, p4_scr);
            unsafe {
                self.enc.setBytes_length_atIndex(
                    NonNull::new(tok_weights.as_ptr() as *mut _).unwrap(),
                    std::mem::size_of_val(tok_weights),
                    15,
                );
            }
            self.dispatch(params.rows.div_ceil(32), 1, 1, 128, 1, 1);
        }

        /// Zero-copy batched AoS `Q3_G64` hardware `simdgroup_matrix` MoE GEMM (`B = 2..=24`) directly from `MetalSharedSlabPool`.
        pub fn matmul_q3_0_aos_slab_inline(
            &self,
            pool: &MetalSharedSlabPool,
            chunk_idx: usize,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            tok_weights: &[f32; 24],
            params: MatmulParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matmul_q3_aos_slab_sgmm8);
            self.set_params(&params, 0);
            unsafe {
                self.enc
                    .setBuffer_offset_atIndex(Some(pool.chunk_buffer(chunk_idx)), 0, 1);
            }
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.set_params(tok_weights, 4);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Hardware `simdgroup_matrix` slab-indexed `Q4_0` MoE Expert GEMM with per-token router weights
        /// passed directly as an inline 96-byte Metal constant (`[f32; 24]`, zero buffer allocation!).
        pub fn matmul_q4_0_slab_inline(
            &self,
            qs: &wgpu::Buffer,
            scales: &wgpu::Buffer,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            tok_weights: &[f32; 24],
            params: MatmulParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matmul_q4_slab_sgmm8);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qs, 1);
            self.bind_wgpu_buf(scales, 2);
            self.bind_wgpu_buf(x, 3);
            self.bind_wgpu_buf(out_y, 4);
            self.set_params(tok_weights, 5);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Hardware `simdgroup_matrix` slab-indexed `Q4_0` MoE Expert GEMM with per-token router weights.
        pub fn matmul_q4_0_slab(
            &self,
            qs: &wgpu::Buffer,
            scales: &wgpu::Buffer,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            tok_weights: &wgpu::Buffer,
            params: MatmulParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matmul_q4_slab_sgmm8);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qs, 1);
            self.bind_wgpu_buf(scales, 2);
            self.bind_wgpu_buf(x, 3);
            self.bind_wgpu_buf(out_y, 4);
            self.bind_wgpu_buf(tok_weights, 5);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Hardware `simdgroup_matrix` SoA `Q8_0` GEMM (`32x8`).
        pub fn matmul_q8_0(
            &self,
            qs: &wgpu::Buffer,
            scales: &wgpu::Buffer,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: MatmulParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matmul_q8_sgmm8);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qs, 1);
            self.bind_wgpu_buf(scales, 2);
            self.bind_wgpu_buf(x, 3);
            self.bind_wgpu_buf(out_y, 4);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Hardware `simdgroup_matrix` `F16` GEMM (`32x8`).
        pub fn matmul_f16(
            &self,
            w: &wgpu::Buffer,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: MatmulParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.matmul_f16_sgmm8);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(w, 1);
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(8),
                1,
                128,
                1,
                1,
            );
        }

        /// Hardware `simdgroup_matrix` exact `F32` GEMM (`32x8` for `B <= 8`, `32x32` for `B > 8`).
        pub fn matmul_f32(
            &self,
            w: &wgpu::Buffer,
            x: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: MatmulParams,
        ) {
            let (pipe, tile_n) = if params.batch_size > 8 {
                (&self.engine.matmul_f32_sgmm32, 32u32)
            } else {
                (&self.engine.matmul_f32_sgmm8, 8u32)
            };
            self.enc.setComputePipelineState(pipe);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(w, 1);
            self.bind_wgpu_buf(x, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.dispatch(
                params.rows.div_ceil(32),
                params.batch_size.div_ceil(tile_n),
                1,
                128,
                1,
                1,
            );
        }

        pub fn embed_batch_q4_0(
            &self,
            tokens: &wgpu::Buffer,
            qs: &wgpu::Buffer,
            scales: &wgpu::Buffer,
            out_x: &wgpu::Buffer,
            params: EmbedBatchParams,
        ) {
            self.enc.setComputePipelineState(&self.engine.embed_batch_q4);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(tokens, 1);
            self.bind_wgpu_buf(qs, 2);
            self.bind_wgpu_buf(scales, 3);
            self.bind_wgpu_buf(out_x, 4);
            self.dispatch(params.stride_per_row.div_ceil(64), params.batch_size, 1, 64, 1, 1);
        }

        pub fn embed_batch_f16(
            &self,
            tokens: &wgpu::Buffer,
            weights: &wgpu::Buffer,
            out_x: &wgpu::Buffer,
            params: EmbedBatchParams,
        ) {
            self.enc.setComputePipelineState(&self.engine.embed_batch_f16);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(tokens, 1);
            self.bind_wgpu_buf(weights, 2);
            self.bind_wgpu_buf(out_x, 3);
            self.dispatch(params.stride_per_row.div_ceil(64), params.batch_size, 1, 64, 1, 1);
        }

        pub fn embed_batch_f32(
            &self,
            tokens: &wgpu::Buffer,
            weights: &wgpu::Buffer,
            out_x: &wgpu::Buffer,
            params: EmbedBatchParams,
        ) {
            self.enc.setComputePipelineState(&self.engine.embed_batch_f32);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(tokens, 1);
            self.bind_wgpu_buf(weights, 2);
            self.bind_wgpu_buf(out_x, 3);
            self.dispatch(params.dim.div_ceil(64), params.batch_size, 1, 64, 1, 1);
        }

        pub fn rms_norm_batch(
            &self,
            x: &wgpu::Buffer,
            weight: &wgpu::Buffer,
            out_y: &wgpu::Buffer,
            params: NormBatchParams,
            dispatch_rows: u32,
        ) {
            self.enc.setComputePipelineState(&self.engine.rms_norm_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(x, 1);
            self.bind_wgpu_buf(weight, 2);
            self.bind_wgpu_buf(out_y, 3);
            self.dispatch(1, dispatch_rows, 1, 256, 1, 1);
        }

        pub fn add_bias_batch(
            &self,
            bias: &wgpu::Buffer,
            out_v: &wgpu::Buffer,
            len: u32,
            batch_size: u32,
        ) {
            let params = BiasBatchParams { len, batch_size };
            self.enc.setComputePipelineState(&self.engine.add_bias_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(bias, 1);
            self.bind_wgpu_buf(out_v, 2);
            self.dispatch(len.div_ceil(64), batch_size, 1, 64, 1, 1);
        }

        pub fn head_rms_norm_batch(
            &self,
            w: &wgpu::Buffer,
            out_v: &wgpu::Buffer,
            params: HeadNormBatchParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.head_rms_norm_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(w, 1);
            self.bind_wgpu_buf(out_v, 2);
            self.dispatch(params.n_heads, params.batch_size, 1, 64, 1, 1);
        }

        pub fn rope_kv_batch(
            &self,
            q: &wgpu::Buffer,
            k: &wgpu::Buffer,
            v: &wgpu::Buffer,
            kv_cache: &wgpu::Buffer,
            params: RopeBatchParams,
        ) {
            self.enc.setComputePipelineState(&self.engine.rope_kv_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(q, 1);
            self.bind_wgpu_buf(k, 2);
            self.bind_wgpu_buf(v, 3);
            self.bind_wgpu_buf(kv_cache, 4);
            let pairs = params.n_heads.max(params.n_kv_heads) * (params.head_dim / 2);
            self.dispatch(pairs.div_ceil(64), params.batch_size, 1, 64, 1, 1);
        }

        pub fn gqa_attn_batch(
            &self,
            q: &wgpu::Buffer,
            kv_cache: &wgpu::Buffer,
            scores: &wgpu::Buffer,
            attn_out: &wgpu::Buffer,
            params: AttnBatchParams,
        ) {
            self.enc.setComputePipelineState(&self.engine.gqa_attn_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(q, 1);
            self.bind_wgpu_buf(kv_cache, 2);
            self.bind_wgpu_buf(scores, 3);
            self.bind_wgpu_buf(attn_out, 4);
            self.dispatch(params.n_heads, params.batch_size, 1, 64, 1, 1);
        }

        pub fn silu_mul_batch(
            &self,
            gate: &wgpu::Buffer,
            up: &wgpu::Buffer,
            len: u32,
            batch_size: u32,
        ) {
            let params = SiluBatchParams { len, batch_size };
            self.enc.setComputePipelineState(&self.engine.silu_mul_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(gate, 1);
            self.bind_wgpu_buf(up, 2);
            self.dispatch((batch_size * len).div_ceil(256), 1, 1, 256, 1, 1);
        }

        pub fn sigmoid_mul_batch(
            &self,
            y_io: &wgpu::Buffer,
            gate_in: &wgpu::Buffer,
            len: u32,
            batch_size: u32,
        ) {
            let params = SiluBatchParams { len, batch_size };
            self.enc
                .setComputePipelineState(&self.engine.sigmoid_mul_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(y_io, 1);
            self.bind_wgpu_buf(gate_in, 2);
            self.dispatch((batch_size * len).div_ceil(256), 1, 1, 256, 1, 1);
        }

        pub fn sigmoid_gated_add_batch(
            &self,
            x_io: &wgpu::Buffer,
            shared_in: &wgpu::Buffer,
            scalar_g: &wgpu::Buffer,
            len: u32,
            batch_size: u32,
        ) {
            let params = SiluBatchParams { len, batch_size };
            self.enc
                .setComputePipelineState(&self.engine.sigmoid_gated_add_batch);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(x_io, 1);
            self.bind_wgpu_buf(shared_in, 2);
            self.bind_wgpu_buf(scalar_g, 3);
            self.dispatch((batch_size * len).div_ceil(256), 1, 1, 256, 1, 1);
        }

        pub fn deltanet_conv1d_silu(
            &self,
            qkv_in: &wgpu::Buffer,
            conv_w: &wgpu::Buffer,
            conv_st: &wgpu::Buffer,
            qkv_out: &wgpu::Buffer,
            params: DeltaConvParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.deltanet_conv1d_silu);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qkv_in, 1);
            self.bind_wgpu_buf(conv_w, 2);
            self.bind_wgpu_buf(conv_st, 3);
            self.bind_wgpu_buf(qkv_out, 4);
            self.dispatch(params.conv_dim.div_ceil(256), 1, 1, 256, 1, 1);
        }

        #[allow(clippy::too_many_arguments)]
        pub fn deltanet_step_gated_norm(
            &self,
            qkv_act: &wgpu::Buffer,
            z_in: &wgpu::Buffer,
            b_in: &wgpu::Buffer,
            a_in: &wgpu::Buffer,
            a_log: &wgpu::Buffer,
            dt_bias: &wgpu::Buffer,
            lin_norm: &wgpu::Buffer,
            rec_state: &wgpu::Buffer,
            lin_out: &wgpu::Buffer,
            params: DeltaStepParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.deltanet_step_gated_norm);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qkv_act, 1);
            self.bind_wgpu_buf(z_in, 2);
            self.bind_wgpu_buf(b_in, 3);
            self.bind_wgpu_buf(a_in, 4);
            self.bind_wgpu_buf(a_log, 5);
            self.bind_wgpu_buf(dt_bias, 6);
            self.bind_wgpu_buf(lin_norm, 7);
            self.bind_wgpu_buf(rec_state, 8);
            self.bind_wgpu_buf(lin_out, 9);
            self.dispatch(params.nv, 1, 1, 128, 1, 1);
        }

        pub fn deltanet_conv1d_silu_ckpt(
            &self,
            qkv_in: &wgpu::Buffer,
            conv_w: &wgpu::Buffer,
            conv_st: &wgpu::Buffer,
            qkv_out: &wgpu::Buffer,
            ckpt_conv: &wgpu::Buffer,
            params: DeltaConvParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.deltanet_conv1d_silu_ckpt);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qkv_in, 1);
            self.bind_wgpu_buf(conv_w, 2);
            self.bind_wgpu_buf(conv_st, 3);
            self.bind_wgpu_buf(qkv_out, 4);
            self.bind_wgpu_buf(ckpt_conv, 5);
            self.dispatch(params.conv_dim.div_ceil(256), 1, 1, 256, 1, 1);
        }

        #[allow(clippy::too_many_arguments)]
        pub fn deltanet_step_gated_norm_ckpt(
            &self,
            qkv_act: &wgpu::Buffer,
            z_in: &wgpu::Buffer,
            b_in: &wgpu::Buffer,
            a_in: &wgpu::Buffer,
            a_log: &wgpu::Buffer,
            dt_bias: &wgpu::Buffer,
            lin_norm: &wgpu::Buffer,
            rec_state: &wgpu::Buffer,
            lin_out: &wgpu::Buffer,
            ckpt_rec: &wgpu::Buffer,
            params: DeltaStepParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.deltanet_step_gated_norm_ckpt);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qkv_act, 1);
            self.bind_wgpu_buf(z_in, 2);
            self.bind_wgpu_buf(b_in, 3);
            self.bind_wgpu_buf(a_in, 4);
            self.bind_wgpu_buf(a_log, 5);
            self.bind_wgpu_buf(dt_bias, 6);
            self.bind_wgpu_buf(lin_norm, 7);
            self.bind_wgpu_buf(rec_state, 8);
            self.bind_wgpu_buf(lin_out, 9);
            self.bind_wgpu_buf(ckpt_rec, 10);
            self.dispatch(params.nv, 1, 1, 128, 1, 1);
        }

        pub fn deltanet_conv1d_batch_ckpt(
            &self,
            qkv_in: &wgpu::Buffer,
            conv_w: &wgpu::Buffer,
            conv_st: &wgpu::Buffer,
            qkv_out: &wgpu::Buffer,
            ckpt_conv: &wgpu::Buffer,
            params: DeltaConvParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.deltanet_conv1d_batch_ckpt);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qkv_in, 1);
            self.bind_wgpu_buf(conv_w, 2);
            self.bind_wgpu_buf(conv_st, 3);
            self.bind_wgpu_buf(qkv_out, 4);
            self.bind_wgpu_buf(ckpt_conv, 5);
            self.dispatch(params.conv_dim.div_ceil(256), 1, 1, 256, 1, 1);
        }

        #[allow(clippy::too_many_arguments)]
        pub fn deltanet_step_batch_ckpt(
            &self,
            qkv_act: &wgpu::Buffer,
            z_in: &wgpu::Buffer,
            b_in: &wgpu::Buffer,
            a_in: &wgpu::Buffer,
            a_log: &wgpu::Buffer,
            dt_bias: &wgpu::Buffer,
            lin_norm: &wgpu::Buffer,
            rec_state: &wgpu::Buffer,
            lin_out: &wgpu::Buffer,
            ckpt_rec: &wgpu::Buffer,
            params: DeltaStepParams,
        ) {
            self.enc
                .setComputePipelineState(&self.engine.deltanet_step_batch_ckpt);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(qkv_act, 1);
            self.bind_wgpu_buf(z_in, 2);
            self.bind_wgpu_buf(b_in, 3);
            self.bind_wgpu_buf(a_in, 4);
            self.bind_wgpu_buf(a_log, 5);
            self.bind_wgpu_buf(dt_bias, 6);
            self.bind_wgpu_buf(lin_norm, 7);
            self.bind_wgpu_buf(rec_state, 8);
            self.bind_wgpu_buf(lin_out, 9);
            self.bind_wgpu_buf(ckpt_rec, 10);
            self.dispatch(params.nv, 1, 1, 128, 1, 1);
        }

        pub fn argmax_batch(
            &self,
            logits: &wgpu::Buffer,
            part_val: &wgpu::Buffer,
            part_idx: &wgpu::Buffer,
            out_tok: &wgpu::Buffer,
            vocab_size: u32,
            batch_size: u32,
        ) {
            let params = ArgmaxBatchParams {
                vocab_size,
                batch_size,
            };
            self.enc.setComputePipelineState(&self.engine.argmax_s1);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(logits, 1);
            self.bind_wgpu_buf(part_val, 2);
            self.bind_wgpu_buf(part_idx, 3);
            self.dispatch(64, batch_size, 1, 256, 1, 1);

            self.enc.setComputePipelineState(&self.engine.argmax_s2);
            self.set_params(&params, 0);
            self.bind_wgpu_buf(part_val, 1);
            self.bind_wgpu_buf(part_idx, 2);
            self.bind_wgpu_buf(out_tok, 3);
            self.dispatch(1, batch_size, 1, 64, 1, 1);
        }
    }

    pub fn is_metal_matrix_available() -> bool {
        MetalMatrixEngine::standalone().is_some()
    }
}

#[cfg(target_vendor = "apple")]
pub use imp::*;

#[cfg(not(target_vendor = "apple"))]
pub fn is_metal_matrix_available() -> bool {
    false
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use super::*;

    #[test]
    fn metal_simdgroup_gemm_f32_and_q4_match_cpu_exact() {
        let eng = MetalMatrixEngine::standalone().expect("Metal device available on macOS");

        // Test both B <= 8 (sgmm8) and B = 17 (sgmm32, non-multiple of 8/32!)
        for &batch in &[4usize, 17usize] {
            let rows = 73usize; // non-multiple of 32 to test bounds!
            let cols = 128usize; // multiple of 32
            let mut w = vec![0.0f32; rows * cols];
            let mut x = vec![0.0f32; batch * cols];
            for (i, v) in w.iter_mut().enumerate() {
                *v = ((i * 37) % 97) as f32 * 0.01 - 0.48;
            }
            for (i, v) in x.iter_mut().enumerate() {
                *v = ((i * 53) % 89) as f32 * 0.01 - 0.44;
            }
            let y_gpu = eng.gemm_f32(&w, rows, cols, &x, batch).expect("gemm_f32");
            let mut max_err = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    let mut ref_v = 0.0f32;
                    for c in 0..cols {
                        ref_v += w[r * cols + c] * x[t * cols + c];
                    }
                    let err = (y_gpu[t * rows + r] - ref_v).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
            assert!(
                max_err < 1e-4,
                "F32 simdgroup GEMM batch={batch} max_err={max_err} >= 1e-4"
            );

            // Also verify SoA Q4_0 hardware simdgroup GEMM!
            let bpr = cols / 32;
            let mut qs = vec![0u8; rows * bpr * 16];
            let mut scales = vec![0.0f32; rows * bpr];
            let mut w_deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for b in 0..bpr {
                    let bi = r * bpr + b;
                    let sc = 0.03f32 + ((bi * 13) % 17) as f32 * 0.005;
                    scales[bi] = sc;
                    for j in 0..16 {
                        let lo = ((bi * 7 + j * 3) % 16) as u8;
                        let hi = ((bi * 11 + j * 5) % 16) as u8;
                        qs[bi * 16 + j] = lo | (hi << 4);
                        w_deq[r * cols + b * 32 + j] = (lo as f32 - 8.0) * sc;
                        w_deq[r * cols + b * 32 + 16 + j] = (hi as f32 - 8.0) * sc;
                    }
                }
            }
            let y_q4 = eng
                .gemm_q4_0_soa(&qs, &scales, rows, cols, &x, batch)
                .expect("gemm_q4_0_soa");
            let mut max_q4_err = 0.0f32;
            for t in 0..batch {
                for r in 0..rows {
                    let mut ref_v = 0.0f32;
                    for c in 0..cols {
                        ref_v += w_deq[r * cols + c] * x[t * cols + c];
                    }
                    let err = (y_q4[t * rows + r] - ref_v).abs();
                    if err > max_q4_err {
                        max_q4_err = err;
                    }
                }
            }
            assert!(
                max_q4_err < 1e-2,
                "Q4_0 simdgroup GEMM batch={batch} max_err={max_q4_err} >= 1e-2"
            );
        }
    }

    #[test]
    fn metal_q2_g64_aos_slab_kernels_match_cpu_exact() {
        let eng = MetalMatrixEngine::standalone().expect("Metal device available on macOS");
        let hd = 64usize;
        let d = 128usize;
        let batch = 9usize; // exercises > 1 y-tile (8 + 1) in sgmm8!

        let f32_to_f16 = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let frac = bits & 0x007F_FFFF;
            if exp <= 0 {
                return sign;
            }
            if exp >= 31 {
                return sign | 0x7BFF;
            }
            sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
        };
        let f16_to_f32 = |bits: u16| -> f32 {
            let sign = ((bits >> 15) as u32) << 31;
            let exp = ((bits >> 10) & 0x1F) as u32;
            let frac = (bits & 0x03FF) as u32;
            if exp == 0 && frac == 0 {
                return f32::from_bits(sign);
            }
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        };

        let make_q2_mat = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            let bpr = cols / 64;
            let mut raw = vec![0u8; rows * bpr * 20];
            let mut deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for b in 0..bpr {
                    let bi = r * bpr + b;
                    let sc_h = f32_to_f16(0.04 + ((bi * 13 + seed) % 19) as f32 * 0.006);
                    let mn_h = f32_to_f16(-0.12 + ((bi * 7 + seed) % 11) as f32 * 0.015);
                    let sc = f16_to_f32(sc_h);
                    let mn = f16_to_f32(mn_h);
                    let ob = bi * 20;
                    raw[ob..ob + 2].copy_from_slice(&sc_h.to_le_bytes());
                    raw[ob + 2..ob + 4].copy_from_slice(&mn_h.to_le_bytes());
                    for w in 0..4 {
                        let mut word = 0u32;
                        for j in 0..16 {
                            let q = ((bi * 17 + w * 5 + j * 3 + seed) % 4) as u32;
                            word |= q << (j * 2);
                            deq[r * cols + b * 64 + w * 16 + j] = (q as f32) * sc + mn;
                        }
                        raw[ob + 4 + w * 4..ob + 8 + w * 4].copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
            (raw, deq)
        };

        let (g_raw, g_f32) = make_q2_mat(hd, d, 1);
        let (u_raw, u_f32) = make_q2_mat(hd, d, 2);
        let (d_raw, d_f32) = make_q2_mat(d, hd, 3);
        let mut slab = Vec::with_capacity(g_raw.len() + u_raw.len() + d_raw.len());
        slab.extend_from_slice(&g_raw);
        slab.extend_from_slice(&u_raw);
        slab.extend_from_slice(&d_raw);

        let x: Vec<f32> = (0..batch * d)
            .map(|i| ((i * 31) % 73) as f32 * 0.02 - 0.7)
            .collect();
        let mut tok_w = [0.0f32; 24];
        for t in 0..batch {
            tok_w[t] = 0.25 + (t as f32) * 0.1;
        }

        let (h1_gpu, y1_gpu, yb_gpu) = eng
            .test_q2_aos_kernels(&slab, hd, d, &x, batch, &tok_w)
            .expect("Q2 Metal kernels failed");

        // CPU reference for 1-token fused gate+up+silu
        let mut h1_ref = vec![0.0f32; hd];
        let mut max_h_err = 0.0f32;
        for r in 0..hd {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for c in 0..d {
                g += g_f32[r * d + c] * x[c];
                u += u_f32[r * d + c] * x[c];
            }
            h1_ref[r] = (g / (1.0 + (-g).exp())) * u;
            max_h_err = max_h_err.max((h1_gpu[r] - h1_ref[r]).abs());
        }
        assert!(max_h_err < 1e-4, "Q2 1tok gate+up+silu max_err={max_h_err}");

        // CPU reference for 1-token down matvec
        let mut max_y1_err = 0.0f32;
        for r in 0..d {
            let mut acc = 0.0f32;
            for c in 0..hd {
                acc += d_f32[r * hd + c] * h1_ref[c];
            }
            let expected = acc * tok_w[0];
            max_y1_err = max_y1_err.max((y1_gpu[r] - expected).abs());
        }
        assert!(max_y1_err < 1e-4, "Q2 1tok down matvec max_err={max_y1_err}");

        // CPU reference for batched sgmm8 gate projection
        let mut max_yb_err = 0.0f32;
        for t in 0..batch {
            for r in 0..hd {
                let mut acc = 0.0f32;
                for c in 0..d {
                    acc += g_f32[r * d + c] * x[t * d + c];
                }
                let expected = acc * tok_w[t];
                max_yb_err = max_yb_err.max((yb_gpu[t * hd + r] - expected).abs());
            }
        }
        assert!(max_yb_err < 1e-4, "Q2 sgmm8 batched GEMM max_err={max_yb_err}");
    }

    #[test]
    fn metal_q3_g64_aos_slab_kernels_match_cpu_exact() {
        let eng = MetalMatrixEngine::standalone().expect("Metal device available on macOS");
        let hd = 64usize;
        let d = 128usize;
        let batch = 9usize;

        let f32_to_f16 = |val: f32| -> u16 {
            let bits = val.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let frac = bits & 0x007F_FFFF;
            if exp <= 0 {
                return sign;
            }
            if exp >= 31 {
                return sign | 0x7BFF;
            }
            sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
        };
        let f16_to_f32 = |bits: u16| -> f32 {
            let sign = ((bits >> 15) as u32) << 31;
            let exp = ((bits >> 10) & 0x1F) as u32;
            let frac = (bits & 0x03FF) as u32;
            if exp == 0 && frac == 0 {
                return f32::from_bits(sign);
            }
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        };

        let make_q3_mat = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            let bpr = cols / 64;
            let mut raw = vec![0u8; rows * bpr * 28];
            let mut deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for b in 0..bpr {
                    let bi = r * bpr + b;
                    let sc_h = f32_to_f16(0.025 + ((bi * 13 + seed) % 19) as f32 * 0.004);
                    let mn_h = f32_to_f16(-0.14 + ((bi * 7 + seed) % 11) as f32 * 0.015);
                    let sc = f16_to_f32(sc_h);
                    let mn = f16_to_f32(mn_h);
                    let ob = bi * 28;
                    raw[ob..ob + 2].copy_from_slice(&sc_h.to_le_bytes());
                    raw[ob + 2..ob + 4].copy_from_slice(&mn_h.to_le_bytes());
                    let mut hi0 = 0u32;
                    let mut hi1 = 0u32;
                    for w in 0..4 {
                        let mut lo_w = 0u32;
                        for j in 0..16 {
                            let idx64 = w * 16 + j;
                            let q = ((bi * 17 + w * 5 + j * 3 + seed) % 8) as u32;
                            lo_w |= (q & 3) << (j * 2);
                            if idx64 < 32 {
                                hi0 |= ((q >> 2) & 1) << idx64;
                            } else {
                                hi1 |= ((q >> 2) & 1) << (idx64 - 32);
                            }
                            deq[r * cols + b * 64 + idx64] = (q as f32) * sc + mn;
                        }
                        raw[ob + 4 + w * 4..ob + 8 + w * 4].copy_from_slice(&lo_w.to_le_bytes());
                    }
                    raw[ob + 20..ob + 24].copy_from_slice(&hi0.to_le_bytes());
                    raw[ob + 24..ob + 28].copy_from_slice(&hi1.to_le_bytes());
                }
            }
            (raw, deq)
        };

        let (g_raw, g_f32) = make_q3_mat(hd, d, 1);
        let (u_raw, u_f32) = make_q3_mat(hd, d, 2);
        let (d_raw, d_f32) = make_q3_mat(d, hd, 3);
        let mut slab = Vec::with_capacity(g_raw.len() + u_raw.len() + d_raw.len());
        slab.extend_from_slice(&g_raw);
        slab.extend_from_slice(&u_raw);
        slab.extend_from_slice(&d_raw);

        let x: Vec<f32> = (0..batch * d)
            .map(|i| ((i * 31) % 73) as f32 * 0.02 - 0.7)
            .collect();
        let mut tok_w = [0.0f32; 24];
        for t in 0..batch {
            tok_w[t] = 0.25 + (t as f32) * 0.1;
        }

        let (h1_gpu, y1_gpu, yb_gpu) = eng
            .test_q3_aos_kernels(&slab, hd, d, &x, batch, &tok_w)
            .expect("Q3 Metal kernels failed");

        let mut h1_ref = vec![0.0f32; hd];
        let mut max_h_err = 0.0f32;
        for r in 0..hd {
            let mut g = 0.0f32;
            let mut u = 0.0f32;
            for c in 0..d {
                g += g_f32[r * d + c] * x[c];
                u += u_f32[r * d + c] * x[c];
            }
            h1_ref[r] = (g / (1.0 + (-g).exp())) * u;
            max_h_err = max_h_err.max((h1_gpu[r] - h1_ref[r]).abs());
        }
        assert!(max_h_err < 1e-4, "Q3 1tok gate+up+silu max_err={max_h_err}");

        let mut max_y1_err = 0.0f32;
        for r in 0..d {
            let mut acc = 0.0f32;
            for c in 0..hd {
                acc += d_f32[r * hd + c] * h1_ref[c];
            }
            let expected = acc * tok_w[0];
            max_y1_err = max_y1_err.max((y1_gpu[r] - expected).abs());
        }
        assert!(max_y1_err < 1e-4, "Q3 1tok down matvec max_err={max_y1_err}");

        let mut max_yb_err = 0.0f32;
        for t in 0..batch {
            for r in 0..hd {
                let mut acc = 0.0f32;
                for c in 0..d {
                    acc += g_f32[r * d + c] * x[t * d + c];
                }
                let expected = acc * tok_w[t];
                max_yb_err = max_yb_err.max((yb_gpu[t * hd + r] - expected).abs());
            }
        }
        assert!(max_yb_err < 1e-4, "Q3 sgmm8 batched GEMM max_err={max_yb_err}");
    }

    #[test]
    fn metal_pbp4_g64_all_three_levels_match_cpu_exact() {
        let eng = MetalMatrixEngine::standalone().expect("Metal device available on macOS");
        let hd = 64usize;
        let d = 128usize;
        let batch = 6usize;
        let gamma_q2 = 0.90f32;
        let gamma_q3 = 0.96f32;

        let f32_to_f16 = |v: f32| -> u16 {
            let bits = v.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
            let frac = bits & 0x007F_FFFF;
            if exp <= 0 { return sign; }
            if exp >= 31 { return sign | 0x7BFF; }
            sign | ((exp as u16) << 10) | ((frac >> 13) as u16)
        };
        let f16_to_f32 = |bits: u16| -> f32 {
            let sign = ((bits >> 15) as u32) << 31;
            let exp = ((bits >> 10) & 0x1F) as u32;
            let frac = (bits & 0x03FF) as u32;
            if exp == 0 && frac == 0 { return f32::from_bits(sign); }
            f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
        };

        // Build 3 experts executed simultaneously at Level 2, Level 3, and Level 4 in ONE mega-launch!
        let make_pbp4_mat = |rows: usize, cols: usize, seed: usize, level: u32| -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<f32>) {
            let bpr = cols / 64;
            let mut p2 = vec![0u8; rows * bpr * 20];
            let mut p3 = vec![0u8; rows * bpr * 8];
            let mut p4 = vec![0u8; rows * bpr * 8];
            let mut deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for b in 0..bpr {
                    let bi = r * bpr + b;
                    let sc_h = f32_to_f16(0.015 + ((bi * 11 + seed) % 17) as f32 * 0.002);
                    let mn_h = f32_to_f16(-0.18 + ((bi * 5 + seed) % 13) as f32 * 0.014);
                    let sc = f16_to_f32(sc_h);
                    let mn = f16_to_f32(mn_h);
                    let ob2 = bi * 20;
                    p2[ob2..ob2 + 2].copy_from_slice(&sc_h.to_le_bytes());
                    p2[ob2 + 2..ob2 + 4].copy_from_slice(&mn_h.to_le_bytes());
                    let mut b1_0 = 0u32;
                    let mut b1_1 = 0u32;
                    let mut b0_0 = 0u32;
                    let mut b0_1 = 0u32;
                    for w in 0..4 {
                        let mut msb_w = 0u32;
                        for j in 0..16 {
                            let idx64 = w * 16 + j;
                            let q4 = ((bi * 19 + w * 7 + j * 5 + seed) % 16) as u32;
                            let q_msb = (q4 >> 2) & 3;
                            let b1 = (q4 >> 1) & 1;
                            let b0 = q4 & 1;
                            msb_w |= q_msb << (j * 2);
                            if idx64 < 32 {
                                b1_0 |= b1 << idx64;
                                b0_0 |= b0 << idx64;
                            } else {
                                b1_1 |= b1 << (idx64 - 32);
                                b0_1 |= b0 << (idx64 - 32);
                            }
                            deq[r * cols + b * 64 + idx64] = match level {
                                2 => mn + sc * (7.5 + gamma_q2 * (4.0 * q_msb as f32 + 1.5 - 7.5)),
                                3 => mn + sc * (7.5 + gamma_q3 * (4.0 * q_msb as f32 + 2.0 * b1 as f32 + 0.5 - 7.5)),
                                _ => mn + sc * (q4 as f32),
                            };
                        }
                        p2[ob2 + 4 + w * 4..ob2 + 8 + w * 4].copy_from_slice(&msb_w.to_le_bytes());
                    }
                    let obd = bi * 8;
                    p3[obd..obd + 4].copy_from_slice(&b1_0.to_le_bytes());
                    p3[obd + 4..obd + 8].copy_from_slice(&b1_1.to_le_bytes());
                    p4[obd..obd + 4].copy_from_slice(&b0_0.to_le_bytes());
                    p4[obd + 4..obd + 8].copy_from_slice(&b0_1.to_le_bytes());
                }
            }
            (p2, p3, p4, deq)
        };

        let levels = [2u32, 3u32, 4u32];
        let mut p2_slabs = Vec::new();
        let mut p3_slabs = Vec::new();
        let mut p4_slabs = Vec::new();
        let mut ref_mats = Vec::new();
        for (ei, &lvl) in levels.iter().enumerate() {
            let (gp2, gp3, gp4, gf) = make_pbp4_mat(hd, d, ei * 10 + 1, lvl);
            let (up2, up3, up4, uf) = make_pbp4_mat(hd, d, ei * 10 + 2, lvl);
            let (dp2, dp3, dp4, df) = make_pbp4_mat(d, hd, ei * 10 + 3, lvl);
            let mut s2 = Vec::new(); s2.extend_from_slice(&gp2); s2.extend_from_slice(&up2); s2.extend_from_slice(&dp2);
            let mut s3 = Vec::new(); s3.extend_from_slice(&gp3); s3.extend_from_slice(&up3); s3.extend_from_slice(&dp3);
            let mut s4 = Vec::new(); s4.extend_from_slice(&gp4); s4.extend_from_slice(&up4); s4.extend_from_slice(&dp4);
            p2_slabs.push(s2);
            p3_slabs.push(s3);
            p4_slabs.push(s4);
            ref_mats.push((gf, uf, df));
        }

        let x: Vec<f32> = (0..batch * d).map(|i| ((i * 29 + 3) % 67) as f32 * 0.02 - 0.65).collect();
        let tok_weights = [
            [0.45f32, 0.20, 0.0, 0.35, 0.50, 0.15, 0.0, 0.0],
            [0.30, 0.50, 0.60, 0.0, 0.25, 0.45, 0.0, 0.0],
            [0.25, 0.30, 0.40, 0.65, 0.25, 0.40, 0.0, 0.0],
        ];

        let (y1_gpu, yb_gpu) = eng
            .test_pbp4_mega_kernels(
                &p2_slabs,
                &p3_slabs,
                &p4_slabs,
                &levels,
                hd,
                d,
                &x,
                batch,
                &tok_weights,
                gamma_q2,
                gamma_q3,
            )
            .expect("PBP4 Metal mega kernels failed");

        // CPU reference for all B tokens across mixed L2 + L3 + L4 experts
        let mut y_ref = vec![0.0f32; batch * d];
        for t in 0..batch {
            for (ei, (gf, uf, df)) in ref_mats.iter().enumerate() {
                let wt = tok_weights[ei][t];
                if wt == 0.0 { continue; }
                let mut h = vec![0.0f32; hd];
                for r in 0..hd {
                    let mut gv = 0.0f32;
                    let mut uv = 0.0f32;
                    for c in 0..d {
                        gv += gf[r * d + c] * x[t * d + c];
                        uv += uf[r * d + c] * x[t * d + c];
                    }
                    h[r] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                for r in 0..d {
                    let mut acc = 0.0f32;
                    for c in 0..hd {
                        acc += df[r * hd + c] * h[c];
                    }
                    y_ref[t * d + r] += acc * wt;
                }
            }
        }

        let max_1tok_err = y1_gpu
            .iter()
            .zip(&y_ref[..d])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_sgmm8_err = yb_gpu
            .iter()
            .zip(&y_ref)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_y_abs = y_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let rel_sgmm8_err = max_sgmm8_err / max_y_abs.max(1e-6);
        eprintln!(
            "PBP4 mixed L2/L3/L4 exact check: max_1tok_err={max_1tok_err:.3e}, max_sgmm8_err={max_sgmm8_err:.3e} (max_y={max_y_abs:.3}, rel={rel_sgmm8_err:.3e})"
        );
        assert!(
            max_1tok_err < 1e-4,
            "PBP4 1tok mixed L2/L3/L4 max_err={max_1tok_err}"
        );
        assert!(
            rel_sgmm8_err < 1e-3,
            "PBP4 sgmm8 mixed L2/L3/L4 max_err={max_sgmm8_err} rel={rel_sgmm8_err}"
        );
    }
}
