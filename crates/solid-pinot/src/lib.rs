//! **Pinot** — Open-weight, portable local language model family for Solid.
//!
//! Four canonical weight tiers in **The Cellar**:
//! - **Pinot Moscato** (100M, ~50 MB Q4) — classification, routing, autocomplete
//! - **Pinot Riesling** (500M, ~250 MB Q4) — browser assistants & Grexie Pages
//! - **Pinot Merlot** (1.5B, ~750 MB Q4) — everyday coding (22 Solid dialects) & tool calling
//! - **Pinot Malbec** (7B, ~3.5 GB Q4) — deep reasoning & local workstation development
//!
//! Compiles as BOTH a Rust library (`rlib`) AND a dynamically loadable native host plugin
//! (`cdylib` -> `libsolid_pinot.dylib` / `libsolid_pinot.so` / `solid_pinot.dll`) implementing
//! `solid:pinot/inference@0.1.0`.

pub mod cellar;
pub mod engine;
#[cfg(feature = "wgpu")]
pub mod gpu_engine;
#[cfg(feature = "native")]
pub mod native_plugin;
pub mod sommelier;
#[cfg(feature = "wgpu")]
pub mod sommelier_gpu;
pub mod speculative;
pub mod tokenizer;
pub mod wgsl;

pub use cellar::{
    build_prototype_bottle, canonical_cellar_catalog, dequantize_q4_0_to_f32,
    quantize_bottle_to_q4_0, quantize_f32_to_q4_0, BottleHeader, BottleInfo, BottleSize,
    BottleSpec, BottleVariant, LocalCellar, PinotArchConfig, PinotBottle, Quantization,
    QuantizeReport, TensorEntry, TensorStorageDtype, DEFAULT_VINTAGE, PINOT_BOTTLE_MAGIC,
    Q4_0_BLOCK_BYTES, Q4_0_BLOCK_SIZE,
};
#[cfg(feature = "wgpu")]
pub use gpu_engine::LmHeadQuant;
pub use speculative::{
    verify_tokenizer_compatibility, PinotSpeculativeSession, SpeculativeConfig, SpeculativeOutput,
    SpeculativeStats,
};
pub use sommelier::{
    benchmark_trace_real_io, benchmark_trace_real_io_with_prior, build_affinity_and_clusters,
    compute_cross_task_overlap, parse_byte_budget, repack_sommelier_3tier_precision,
    repack_sommelier_by_shelves, repack_sommelier_clustered, repack_sommelier_pbp4,
    repack_sommelier_tiered_precision, select_routed_experts, write_synthetic_sommelier_bottle,
    AsyncExpertPager, CacheAwareSpecController, CachePartitionStrategy, ContextBudgetBreakdown,
    ContextMemoryBudgeter, CrossTaskOverlapReport, ExpertAffinityTable, ExpertIndexEntry,
    ExpertKey, ExpertQuantTier, ExpertSlab, FirewaterExpertPredictor, PagingPolicy,
    Pbp4DynamicCache, Pbp4DynamicPolicy, Pbp4Plane, Pbp4PrecisionMode, Pbp4RepackReport,
    Pbp4Telemetry, QkNormMode, RoutedExpertSelection, SelfAdjustingEscapeConfig,
    SommelierArchConfig, SommelierConfig, SommelierEngine, SommelierFile, SommelierHeader,
    SommelierNativeRouterOverlay, SommelierParityReport, SommelierQualityController,
    SommelierQualityControllerTelemetry, SommelierRoutingConfig, SommelierSlabCache,
    SommelierTelemetry, TieredRepackReport,
    TokenRoutingRecord, TraceLocalityStats, WorkloadActivationTrace, WorkingSetSaturationPoint,
    WorkingSetSaturationReport, SOMMELIER_MAGIC, SOMMELIER_NATIVE_ROUTER_MAGIC,
    SOMMELIER_PAGE_ALIGN, SOMMELIER_PREDICTOR_MAGIC,
};
#[cfg(feature = "wgpu")]
pub use sommelier_gpu::{
    SommelierBottleEvalResult, SommelierGpuEngine, SommelierPersistentSlabPool,
    SommelierRoutingEvalEntry, SommelierSpecBenchReport,
};
pub use engine::{
    matvec_q4_0_cpu, parse_and_filter_tool_calls, sample_next_token, GenerateError,
    GenerationConfig, GenerationOutput, PinotModel, PinotSession, PinotStreamState, StreamStep,
    ToolCall, ToolSpec,
};
#[cfg(feature = "native")]
pub use native_plugin::{PinotNativeConfig, SolidPinotPlugin, PINOT_INTERFACE_ID, PINOT_WIT_SOURCE};
pub use tokenizer::{
    PinotTokenizer, PinotTokenizerData, SPECIAL_TOKENS, TOK_ASSISTANT, TOK_BOS, TOK_END, TOK_EOS,
    TOK_SYSTEM, TOK_TOOL_CALL, TOK_TOOL_RESULT, TOK_USER,
};
pub use wgsl::{WGSL_MATVEC_F32, WGSL_MATVEC_Q4_0, WGSL_RMS_NORM, WGSL_SILU_MUL};

/// Returns the active hardware GPU backend label (e.g. `"Apple M2 (Metal)"`) if `wgpu`
/// acceleration is enabled and a hardware GPU adapter is available (unless `PINOT_CPU=1`).
pub fn active_gpu_backend() -> Option<String> {
    #[cfg(feature = "wgpu")]
    {
        gpu_engine::PinotGpuRuntime::try_global().map(|r| r.backend_label().to_string())
    }
    #[cfg(not(feature = "wgpu"))]
    {
        None
    }
}
