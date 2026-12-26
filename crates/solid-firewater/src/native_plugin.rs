//! Standalone native DLL plugin (`cdylib`) for **Pinot Firewater** (`solid:pinot/firewater@0.1.0`).
//!
//! Independently distributable as `libsolid_firewater.dylib` / `libsolid_firewater.so` /
//! `solid_firewater.dll` via `solid-native-abi`.

use crate::bottle::{
    build_prototype_firewater_bottle, canonical_firewater_catalog, FirewaterBottle, FirewaterInfo,
    FirewaterSpec, LocalFirewaterCellar,
};
use crate::engine::{sigmoid_f64, FirewaterModel};
use crate::eval::{builtin_eval_suite, run_evaluation_suite};
use crate::schema::FirewaterRequest;
use serde::{Deserialize, Serialize};
use solid_native_abi::{
    export_solid_native_plugin, HostBridge, InvokeResult, NativePluginManifest, SolidNativePlugin,
    SolidValue, SOLID_LOG_INFO, SOLID_NATIVE_ABI_VERSION,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Embedded canonical `wit/firewater.wit` definition exported in the native plugin manifest.
pub const FIREWATER_WIT_SOURCE: &str = include_str!("../../../wit/firewater.wit");

/// Canonical WIT interface identifier exposed by `solid-firewater`.
pub const FIREWATER_INTERFACE_ID: &str = "solid:pinot/firewater@0.1.0";

/// JSON configuration passed to `solid_native_init` for `solid-firewater`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FirewaterNativeConfig {
    pub cellar_dir: Option<String>,
    pub allow_models: Vec<String>,
    pub allow_all: bool,
    pub allow_prototype_fallback: bool,
    pub fuel_per_context_token: u64,
    pub fuel_per_proposition: u64,
}

impl Default for FirewaterNativeConfig {
    fn default() -> Self {
        Self {
            cellar_dir: None,
            allow_models: Vec::new(),
            allow_all: true,
            allow_prototype_fallback: false,
            fuel_per_context_token: 200,
            fuel_per_proposition: 1_500,
        }
    }
}

/// Standalone native Solid DLL plugin implementing `solid:pinot/firewater@0.1.0`.
pub struct SolidFirewaterPlugin {
    host: HostBridge,
    cfg: FirewaterNativeConfig,
    cellar: LocalFirewaterCellar,
    next_id: AtomicU64,
    /// worker_id -> (handle -> Arc<FirewaterModel>)
    workers: Mutex<HashMap<u64, HashMap<u64, Arc<FirewaterModel>>>>,
}

impl SolidFirewaterPlugin {
    fn is_model_allowed(&self, model_id: &str) -> bool {
        if self.cfg.allow_all {
            return true;
        }
        let canon = FirewaterSpec::parse(model_id)
            .map(|s| s.canonical_id())
            .unwrap_or_else(|_| model_id.to_string());
        self.cfg.allow_models.iter().any(|a| {
            a == model_id
                || a == &canon
                || FirewaterSpec::parse(a)
                    .map(|s| s.canonical_id() == canon)
                    .unwrap_or(false)
        })
    }

    fn encode_info(info: &FirewaterInfo) -> SolidValue {
        SolidValue::Record(vec![
            ("id".into(), SolidValue::String(info.id.clone())),
            ("size".into(), SolidValue::Enum(info.size.wit_name().into())),
            ("vintage".into(), SolidValue::String(info.vintage.clone())),
            ("params-millions".into(), SolidValue::U32(info.params_millions)),
            ("approx-q4-mb".into(), SolidValue::U32(info.approx_q4_mb)),
            (
                "quantization".into(),
                SolidValue::Enum(info.quantization.wit_name().into()),
            ),
            (
                "max-context-tokens".into(),
                SolidValue::U32(info.max_context_tokens),
            ),
            (
                "calibration-temperature".into(),
                SolidValue::F32(info.calibration_temperature),
            ),
            ("sha256".into(), SolidValue::String(info.sha256.clone())),
        ])
    }

    fn resolve_and_load(&self, model_id: &str) -> Result<FirewaterBottle, String> {
        if let Some((bytes, _sha)) = self.host.get_registered_asset(model_id) {
            return FirewaterBottle::from_bytes(&bytes).map_err(|e| e.to_string());
        }
        if let Ok(spec) = FirewaterSpec::parse(model_id) {
            if let Some((bytes, _sha)) = self.host.get_registered_asset(&spec.canonical_id()) {
                return FirewaterBottle::from_bytes(&bytes).map_err(|e| e.to_string());
            }
        }
        match self.cellar.load_bottle(model_id) {
            Ok(b) => Ok(b),
            Err(err) => {
                if self.cfg.allow_prototype_fallback {
                    let spec = FirewaterSpec::parse(model_id).map_err(|e| e.to_string())?;
                    build_prototype_firewater_bottle(&spec).map_err(|e| e.to_string())
                } else {
                    Err(err.to_string())
                }
            }
        }
    }
}

impl SolidNativePlugin for SolidFirewaterPlugin {
    fn manifest() -> NativePluginManifest {
        NativePluginManifest {
            abi_version: SOLID_NATIVE_ABI_VERSION,
            name: "solid-firewater".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            kind: "decision".to_string(),
            description: "Pinot Firewater — non-autoregressive single-pass JSON decision & calibrated probability model inspired by TypeSafe Jev (solid:pinot/firewater@0.1.0)".to_string(),
            interfaces: vec![FIREWATER_INTERFACE_ID.to_string()],
            wit_source: FIREWATER_WIT_SOURCE.to_string(),
            requires_main_thread: false,
            cli_commands: vec!["firewater".to_string()],
        }
    }

    fn init(host: HostBridge, config_json: &str) -> Result<Self, String> {
        let cfg: FirewaterNativeConfig =
            if config_json.trim().is_empty() || config_json.trim() == "{}" {
                FirewaterNativeConfig::default()
            } else {
                serde_json::from_str(config_json)
                    .map_err(|e| format!("invalid solid-firewater config JSON: {e}"))?
            };
        let cellar = match &cfg.cellar_dir {
            Some(dir) if !dir.trim().is_empty() => LocalFirewaterCellar::open(dir),
            _ => LocalFirewaterCellar::open_default(),
        };
        host.log(
            SOLID_LOG_INFO,
            &format!(
                "solid-firewater native plugin initialized (cellar='{}', allow_all={})",
                cellar.dir().display(),
                cfg.allow_all
            ),
        );
        Ok(Self {
            host,
            cfg,
            cellar,
            next_id: AtomicU64::new(1),
            workers: Mutex::new(HashMap::new()),
        })
    }

    fn invoke(
        &self,
        worker_id: u64,
        interface: &str,
        func: &str,
        args: Vec<SolidValue>,
    ) -> InvokeResult {
        if interface != FIREWATER_INTERFACE_ID {
            return InvokeResult::UnknownFunc(format!("{interface}#{func}"));
        }

        match func {
            "list-models" => {
                let mut catalog = canonical_firewater_catalog();
                for inst in self.cellar.list_installed() {
                    if let Some(slot) = catalog.iter_mut().find(|c| c.id == inst.id) {
                        *slot = inst;
                    } else {
                        catalog.push(inst);
                    }
                }
                InvokeResult::ok_one(SolidValue::List(
                    catalog.iter().map(Self::encode_info).collect(),
                ))
            }
            "load-model" => {
                let Some(model_id) = args.first().and_then(|v| v.as_str().ok()) else {
                    return InvokeResult::InvalidArgs("load-model(model-id)".into());
                };
                if !self.is_model_allowed(model_id) {
                    return InvokeResult::ok_one(SolidValue::err_str(format!(
                        "Firewater model '{model_id}' denied by FirewaterPolicy"
                    )));
                }
                let bottle = match self.resolve_and_load(model_id) {
                    Ok(b) => b,
                    Err(e) => return InvokeResult::ok_one(SolidValue::err_str(e)),
                };
                let model = match FirewaterModel::from_bottle(&bottle) {
                    Ok(m) => Arc::new(m),
                    Err(e) => return InvokeResult::ok_one(SolidValue::err_str(e.to_string())),
                };
                let handle = self.next_id.fetch_add(1, Ordering::Relaxed);
                self.workers
                    .lock()
                    .unwrap()
                    .entry(worker_id)
                    .or_default()
                    .insert(handle, model);
                InvokeResult::ok_one(SolidValue::ok(SolidValue::U64(handle)))
            }
            "unload-model" => {
                let Some(handle) = args.first().and_then(|v| v.as_u64().ok()) else {
                    return InvokeResult::InvalidArgs("unload-model(handle)".into());
                };
                let removed = self
                    .workers
                    .lock()
                    .unwrap()
                    .get_mut(&worker_id)
                    .and_then(|m| m.remove(&handle))
                    .is_some();
                if removed {
                    InvokeResult::ok_one(SolidValue::ok_unit())
                } else {
                    InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown or unauthorized Firewater handle {handle}"
                    )))
                }
            }
            "score-json" => {
                let (Some(handle), Some(req_json)) = (
                    args.first().and_then(|v| v.as_u64().ok()),
                    args.get(1).and_then(|v| v.as_str().ok()),
                ) else {
                    return InvokeResult::InvalidArgs("score-json(handle, request-json)".into());
                };
                let model = {
                    let map = self.workers.lock().unwrap();
                    map.get(&worker_id).and_then(|m| m.get(&handle)).cloned()
                };
                let Some(model) = model else {
                    return InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown or unauthorized Firewater handle {handle}"
                    )));
                };
                let req = match FirewaterRequest::parse_json(req_json, false) {
                    Ok(r) => r,
                    Err(e) => return InvokeResult::ok_one(SolidValue::err_str(e.to_string())),
                };

                // Charge upfront fuel proportional to question count before running compute.
                let min_fuel = (req.questions.len() as u64)
                    .saturating_mul(self.cfg.fuel_per_proposition)
                    .max(self.cfg.fuel_per_proposition);
                if self.host.debit_fuel(worker_id, min_fuel).is_err() {
                    return InvokeResult::OutOfFuel;
                }

                let resp = model.evaluate(&req);
                let total_fuel = (resp.usage.input_tokens as u64)
                    .saturating_mul(self.cfg.fuel_per_context_token)
                    .saturating_add(
                        (resp.usage.propositions_scored as u64)
                            .saturating_mul(self.cfg.fuel_per_proposition),
                    );
                let extra = total_fuel.saturating_sub(min_fuel);
                if extra > 0 && self.host.debit_fuel(worker_id, extra).is_err() {
                    return InvokeResult::OutOfFuel;
                }

                InvokeResult::ok_one(SolidValue::ok(SolidValue::String(resp.to_json_string())))
            }
            "score-propositions" => {
                let (Some(handle), Some(ctx_json), Some(prop_list)) = (
                    args.first().and_then(|v| v.as_u64().ok()),
                    args.get(1).and_then(|v| v.as_str().ok()),
                    args.get(2).and_then(|v| v.as_list().ok()),
                ) else {
                    return InvokeResult::InvalidArgs(
                        "score-propositions(handle, context-json, propositions)".into(),
                    );
                };
                let model = {
                    let map = self.workers.lock().unwrap();
                    map.get(&worker_id).and_then(|m| m.get(&handle)).cloned()
                };
                let Some(model) = model else {
                    return InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown or unauthorized Firewater handle {handle}"
                    )));
                };
                let ctx_val: serde_json::Value = match serde_json::from_str(ctx_json) {
                    Ok(v) => v,
                    Err(e) => {
                        return InvokeResult::ok_one(SolidValue::err_str(format!(
                            "invalid context JSON: {e}"
                        )))
                    }
                };
                let mut props = Vec::with_capacity(prop_list.len());
                for item in prop_list {
                    let key = match item.record_field("key").and_then(|v| v.as_str()) {
                        Ok(s) => s.to_string(),
                        Err(e) => return InvokeResult::InvalidArgs(e),
                    };
                    let question = match item.record_field("question").and_then(|v| v.as_str()) {
                        Ok(s) => s.to_string(),
                        Err(e) => return InvokeResult::InvalidArgs(e),
                    };
                    props.push((key, question));
                }

                let min_fuel = (props.len() as u64)
                    .saturating_mul(self.cfg.fuel_per_proposition)
                    .max(self.cfg.fuel_per_proposition);
                if self.host.debit_fuel(worker_id, min_fuel).is_err() {
                    return InvokeResult::OutOfFuel;
                }

                let encoded = model.encode_state(&ctx_val);
                let mut total_tokens = encoded.context_tokens;
                let mut scored = Vec::with_capacity(props.len());
                for (key, question) in props {
                    let (_raw, cal, q_toks) = model.score_proposition_logit(&encoded, &question);
                    total_tokens = total_tokens.saturating_add(q_toks);
                    let prob = sigmoid_f64(cal);
                    scored.push(SolidValue::Record(vec![
                        ("key".into(), SolidValue::String(key)),
                        ("probability".into(), SolidValue::F64(prob)),
                    ]));
                }
                let total_fuel = (total_tokens as u64)
                    .saturating_mul(self.cfg.fuel_per_context_token)
                    .saturating_add(min_fuel);
                let extra = total_fuel.saturating_sub(min_fuel);
                if extra > 0 && self.host.debit_fuel(worker_id, extra).is_err() {
                    return InvokeResult::OutOfFuel;
                }

                InvokeResult::ok_one(SolidValue::ok(SolidValue::List(scored)))
            }
            other => InvokeResult::UnknownFunc(format!("{interface}#{other}")),
        }
    }

    fn on_worker_drop(&self, worker_id: u64) {
        self.workers.lock().unwrap().remove(&worker_id);
    }

    fn run_cli(&self, args: &[String]) -> Result<String, String> {
        let cmd = args.first().map(|s| s.as_str()).unwrap_or("info");
        match cmd {
            "info" | "list" => {
                let mut out = String::from("Pinot Firewater — Non-Autoregressive Decision Models\n");
                for b in canonical_firewater_catalog() {
                    out.push_str(&format!(
                        "  - {:<24} {:>4}M  ~{:>4} MB (Q4)  ctx={}\n",
                        b.id, b.params_millions, b.approx_q4_mb, b.max_context_tokens
                    ));
                }
                Ok(out)
            }
            "eval" => {
                let spec = FirewaterSpec::parse("firewater-500m:2026-q4").map_err(|e| e.to_string())?;
                let bottle = build_prototype_firewater_bottle(&spec).map_err(|e| e.to_string())?;
                let model = FirewaterModel::from_bottle(&bottle).map_err(|e| e.to_string())?;
                let rep = run_evaluation_suite(&model, &builtin_eval_suite());
                serde_json::to_string_pretty(&rep)
                    .map(|s| format!("{s}\n"))
                    .map_err(|e| e.to_string())
            }
            other => Err(format!(
                "unknown solid-firewater command '{other}' (supported: info, list, eval)"
            )),
        }
    }
}

export_solid_native_plugin!(SolidFirewaterPlugin);
