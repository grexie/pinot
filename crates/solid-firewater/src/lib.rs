//! **Pinot Firewater** — Non-autoregressive, single-forward-pass transformer decision model
//! inspired by TypeSafe's Jev (`solid:pinot/firewater@0.1.0`).
//!
//! - Accepts arbitrary JSON `context` / `state` + natural-language propositions (`noul`, `choice`, `score`).
//! - Encodes JSON context ONCE via a key-order-invariant, delimiter-escaped bidirectional encoder
//!   and evaluates all questions in parallel via question-conditioned cross-attention + calibrated
//!   scalar scoring head (`output_tokens == 0`, zero autoregressive generation).
//! - Compiles as BOTH a Rust crate (`rlib`), an independently distributed native Solid DLL plugin
//!   (`cdylib` -> `libsolid_firewater.{dylib,so,dll}`), AND pure `wasm32-unknown-unknown` for browsers!

pub mod bottle;
pub mod engine;
pub mod eval;
#[cfg(feature = "wgpu")]
pub mod gpu_engine;
#[cfg(feature = "native")]
pub mod native_plugin;
pub mod schema;

pub use bottle::{
    build_prototype_firewater_bottle, canonical_firewater_catalog, quantize_firewater_to_q4_0,
    FirewaterArchConfig, FirewaterBottle, FirewaterHeader, FirewaterInfo, FirewaterSize,
    FirewaterSpec, LocalFirewaterCellar, FIREWATER_MAGIC,
};
pub use engine::{normalized_confidence, sigmoid_f64, EncodedState, FirewaterModel};
#[cfg(not(target_arch = "wasm32"))]
pub use eval::{run_evaluation_suite, run_regression_sanity_gate};
pub use eval::{
    auroc, brier_score, builtin_eval_suite, expected_calibration_error, fit_temperature_scaling,
    max_calibration_error, negative_log_likelihood, reliability_curve, EvalExample,
    FirewaterEvalReport, FirewaterRegressionGateReport, GateCheckResult, ReliabilityBin,
};
#[cfg(feature = "native")]
pub use native_plugin::{
    FirewaterNativeConfig, SolidFirewaterPlugin, FIREWATER_INTERFACE_ID, FIREWATER_WIT_SOURCE,
};
pub use schema::{
    canonicalize_json_state, sanitize_untrusted_text, FirewaterAnswer, FirewaterQuestion,
    FirewaterRequest, FirewaterResponse, FirewaterUsage, ResponseFormat,
};
