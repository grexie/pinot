//! **Absinthe** — fruity-flavoured, open-weight, locally executed image generation for Solid.
//!
//! Analogous to Pinot's 4 wine bottles, Absinthe offers 4 fruity infusion flavours stored in
//! **The Distillery** (`ABSN01` SHA-256-verified binary bottles):
//! - **Absinthe Yuzu** (`yuzu`, 150M, ~85 MB Q4) — ultra-fast icons, sprites, browser Wasm canvas
//! - **Absinthe Peach** (`peach`, 500M, ~280 MB Q4) — UI assets, illustrations, Grexie Pages copilot
//! - **Absinthe Plum** (`plum`, 1.5B, ~850 MB Q4) — everyday creative generation & prompt adherence
//! - **Absinthe Blackberry** (`blackberry`, 4B, ~2.5 GB Q4) — flagship photorealism on native GPU
//!
//! Architecture (zero Python/PyTorch at deployment):
//! - Shared `solid-pinot-core` BPE text conditioning + sinusoidal timestep embeddings
//! - Rectified-Flow Latent Diffusion Transformer (DiT) with AdaLN-Zero modulation & CFG
//! - Euler ODE flow integration (`x_{t-dt} = x_t - dt * v_theta(x_t, t, c)`)
//! - F32 Latent VAE upsampling decoder + pure-Rust RFC-2083 lossless PNG encoder

pub mod distillery;
pub mod engine;
pub mod png;
pub mod wgsl;

#[cfg(feature = "native")]
pub mod native_plugin;

pub use distillery::{
    build_prototype_infusion, canonical_distillery_catalog, default_distillery_dir,
    quantize_infusion_to_q4_0, AbsintheArchConfig, AbsintheFlavour, AbsintheHeader,
    AbsintheInfusion, AbsintheSpecialty, InfusionInfo, InfusionSpec, LocalDistillery,
    ABSINTHE_MAGIC,
};
pub use engine::{
    AbsintheGenerateError, AbsintheGenerationConfig, AbsintheModel, GeneratedImage,
};
pub use png::encode_rgb_png;
pub use solid_pinot_core::{
    PinotTokenizer, PinotTokenizerData, Quantization, QuantizeReport, TensorEntry,
    TensorStorageDtype,
};
pub use wgsl::{WGSL_DIT_ADALN_MODULATE, WGSL_EULER_FLOW_STEP, WGSL_VAE_UPSAMPLE_RGB};
