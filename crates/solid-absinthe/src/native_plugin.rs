//! Standalone native DLL plugin (`cdylib`) for **Absinthe** (`solid:absinthe/generation@0.1.0`).
//!
//! Independently distributable as `libsolid_absinthe.dylib` / `libsolid_absinthe.so` /
//! `solid_absinthe.dll` via `solid-native-abi`, sharing **The Cellar** (`~/.solid/cellar`).

use crate::distillery::{
    build_prototype_infusion, canonical_distillery_catalog, quantize_infusion_to_q4_0,
    AbsintheInfusion, InfusionInfo, InfusionSpec, LocalDistillery,
};
use crate::engine::{AbsintheGenerateError, AbsintheGenerationConfig, AbsintheModel};
use serde::{Deserialize, Serialize};
use solid_native_abi::{
    export_solid_native_plugin, HostBridge, InvokeResult, NativePluginManifest, SolidNativePlugin,
    SolidValue, SOLID_LOG_INFO, SOLID_NATIVE_ABI_VERSION,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Embedded canonical `wit/absinthe.wit` definition exported in the native plugin manifest.
pub const ABSINTHE_WIT_SOURCE: &str = include_str!("../../../wit/absinthe.wit");

/// Canonical WIT interface identifier exposed by `solid-absinthe`.
pub const ABSINTHE_INTERFACE_ID: &str = "solid:absinthe/generation@0.1.0";

/// JSON configuration passed to `solid_native_init` for `solid-absinthe`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AbsintheNativeConfig {
    pub cellar_dir: Option<String>,
    pub allow_all: bool,
    pub allow_prototype_fallback: bool,
    pub fuel_per_patch_step: u64,
}

impl Default for AbsintheNativeConfig {
    fn default() -> Self {
        Self {
            cellar_dir: None,
            allow_all: true,
            allow_prototype_fallback: false,
            fuel_per_patch_step: 2_000,
        }
    }
}

/// Standalone native Solid DLL plugin implementing `solid:absinthe/generation@0.1.0`.
pub struct SolidAbsinthePlugin {
    host: HostBridge,
    cfg: AbsintheNativeConfig,
    cellar: LocalDistillery,
    next_id: AtomicU64,
    workers: Mutex<HashMap<u64, HashMap<u32, Arc<AbsintheModel>>>>,
}

impl SolidAbsinthePlugin {
    fn encode_info(info: &InfusionInfo) -> SolidValue {
        SolidValue::Record(vec![
            ("id".into(), SolidValue::String(info.id.clone())),
            ("flavour".into(), SolidValue::Enum(info.flavour.slug().into())),
            ("vintage".into(), SolidValue::String(info.vintage.clone())),
            (
                "specialty".into(),
                SolidValue::Option(
                    info.specialty
                        .as_ref()
                        .map(|s| Box::new(SolidValue::Enum(s.clone()))),
                ),
            ),
            ("params-millions".into(), SolidValue::U32(info.params_millions)),
            ("approx-q4-mb".into(), SolidValue::U32(info.approx_q4_mb)),
            (
                "quantization".into(),
                SolidValue::Enum(info.quantization.wit_name().into()),
            ),
            ("default-width".into(), SolidValue::U32(info.default_width)),
            ("default-height".into(), SolidValue::U32(info.default_height)),
            ("default-steps".into(), SolidValue::U32(info.default_steps)),
            ("sha256".into(), SolidValue::String(info.sha256.clone())),
        ])
    }

    fn resolve_and_load(&self, id_or_path: &str) -> Result<AbsintheInfusion, String> {
        if let Some((bytes, _sha)) = self.host.get_registered_asset(id_or_path) {
            return AbsintheInfusion::from_bytes(&bytes).map_err(|e| e.to_string());
        }
        if let Ok(spec) = InfusionSpec::parse(id_or_path) {
            if let Some((bytes, _sha)) = self.host.get_registered_asset(&spec.canonical_id()) {
                return AbsintheInfusion::from_bytes(&bytes).map_err(|e| e.to_string());
            }
        }
        match self.cellar.load_infusion(id_or_path) {
            Ok(b) => Ok(b),
            Err(err) => {
                if self.cfg.allow_prototype_fallback {
                    let spec = InfusionSpec::parse(id_or_path).map_err(|e| e.to_string())?;
                    build_prototype_infusion(&spec).map_err(|e| e.to_string())
                } else {
                    Err(err.to_string())
                }
            }
        }
    }
}

impl SolidNativePlugin for SolidAbsinthePlugin {
    fn manifest() -> NativePluginManifest {
        NativePluginManifest {
            abi_version: SOLID_NATIVE_ABI_VERSION,
            name: "solid-absinthe".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            kind: "image".to_string(),
            description: "Absinthe — fruity-flavoured open-weight local image generation (Rectified-Flow Latent DiT + VAE + Q4_0, solid:absinthe/generation@0.1.0)".to_string(),
            interfaces: vec![ABSINTHE_INTERFACE_ID.to_string()],
            wit_source: ABSINTHE_WIT_SOURCE.to_string(),
            requires_main_thread: false,
            cli_commands: vec!["absinthe".to_string()],
        }
    }

    fn init(host: HostBridge, config_json: &str) -> Result<Self, String> {
        let cfg: AbsintheNativeConfig =
            if config_json.trim().is_empty() || config_json.trim() == "{}" {
                AbsintheNativeConfig::default()
            } else {
                serde_json::from_str(config_json)
                    .map_err(|e| format!("invalid solid-absinthe config JSON: {e}"))?
            };
        let cellar = match &cfg.cellar_dir {
            Some(dir) if !dir.trim().is_empty() => LocalDistillery::open(dir),
            _ => LocalDistillery::open_default(),
        };
        host.log(
            SOLID_LOG_INFO,
            &format!(
                "solid-absinthe native plugin initialized (cellar='{}', allow_all={})",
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
        if interface != ABSINTHE_INTERFACE_ID {
            return InvokeResult::UnknownFunc(format!("{interface}#{func}"));
        }
        match func {
            "list-distillery" => {
                let items: Vec<SolidValue> = canonical_distillery_catalog()
                    .iter()
                    .map(Self::encode_info)
                    .collect();
                InvokeResult::ok_one(SolidValue::List(items))
            }
            "load-infusion" => {
                let id_or_path = match args.first().and_then(|v| v.as_str().ok()) {
                    Some(s) => s.to_string(),
                    None => return InvokeResult::InvalidArgs("expected string id-or-path".into()),
                };
                if self.host.debit_fuel(worker_id, 5_000).is_err() {
                    return InvokeResult::OutOfFuel;
                }
                match self
                    .resolve_and_load(&id_or_path)
                    .and_then(|inf| AbsintheModel::from_infusion(&inf).map_err(|e| e.to_string()))
                {
                    Ok(model) => {
                        let handle = self.next_id.fetch_add(1, Ordering::Relaxed) as u32;
                        self.workers
                            .lock()
                            .unwrap()
                            .entry(worker_id)
                            .or_default()
                            .insert(handle, Arc::new(model));
                        InvokeResult::ok_one(SolidValue::ok(SolidValue::U32(handle)))
                    }
                    Err(e) => InvokeResult::ok_one(SolidValue::err_str(e)),
                }
            }
            "unload-infusion" => {
                let Some(SolidValue::U32(handle)) = args.first() else {
                    return InvokeResult::InvalidArgs("expected u32 handle".into());
                };
                let removed = self
                    .workers
                    .lock()
                    .unwrap()
                    .get_mut(&worker_id)
                    .and_then(|m| m.remove(handle))
                    .is_some();
                if removed {
                    InvokeResult::ok_one(SolidValue::ok_unit())
                } else {
                    InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown Absinthe handle {handle}"
                    )))
                }
            }
            "generate" => {
                let Some(SolidValue::U32(handle)) = args.first() else {
                    return InvokeResult::InvalidArgs("expected handle".into());
                };
                let prompt = match args.get(1).and_then(|v| v.as_str().ok()) {
                    Some(s) => s.to_string(),
                    None => return InvokeResult::InvalidArgs("expected prompt string".into()),
                };
                let mut cfg = AbsintheGenerationConfig::default();
                if let Some(SolidValue::Record(fields)) = args.get(2) {
                    for (k, v) in fields {
                        match (k.as_str(), v) {
                            ("width", SolidValue::U32(n)) => cfg.width = *n,
                            ("height", SolidValue::U32(n)) => cfg.height = *n,
                            ("steps", SolidValue::U32(n)) => cfg.steps = *n,
                            ("guidance-scale", SolidValue::F32(f)) => cfg.guidance_scale = *f,
                            ("seed", SolidValue::Option(Some(b))) => {
                                if let SolidValue::U64(u) = b.as_ref() {
                                    cfg.seed = Some(*u);
                                }
                            }
                            ("negative-prompt", SolidValue::Option(Some(b))) => {
                                if let SolidValue::String(s) = b.as_ref() {
                                    cfg.negative_prompt = Some(s.clone());
                                }
                            }
                            ("transparent", SolidValue::Bool(t)) => cfg.transparent = *t,
                            _ => {}
                        }
                    }
                }
                let model = self
                    .workers
                    .lock()
                    .unwrap()
                    .get(&worker_id)
                    .and_then(|m| m.get(handle))
                    .cloned();
                let Some(model) = model else {
                    return InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown Absinthe handle {handle}"
                    )));
                };
                let fuel_unit = self.cfg.fuel_per_patch_step;
                let res = model.generate(&prompt, &cfg, |n_patches| {
                    let cost = (n_patches as u64).saturating_mul(fuel_unit).max(fuel_unit);
                    self.host.debit_fuel(worker_id, cost).map_err(|_| ())
                });
                match res {
                    Ok(img) => InvokeResult::ok_one(SolidValue::ok(SolidValue::Record(vec![
                        ("width".into(), SolidValue::U32(img.width)),
                        ("height".into(), SolidValue::U32(img.height)),
                        ("png-bytes".into(), SolidValue::Bytes(img.png_bytes)),
                        ("steps-run".into(), SolidValue::U32(img.steps_run)),
                        ("seed-used".into(), SolidValue::U64(img.seed_used)),
                        ("elapsed-ms".into(), SolidValue::U64(img.elapsed_ms)),
                    ]))),
                    Err(AbsintheGenerateError::OutOfFuel) => InvokeResult::OutOfFuel,
                    Err(AbsintheGenerateError::Runtime(msg)) => {
                        InvokeResult::ok_one(SolidValue::err_str(msg))
                    }
                }
            }
            "quantize-infusion" => {
                let (in_p, out_p) = match (
                    args.first().and_then(|v| v.as_str().ok()),
                    args.get(1).and_then(|v| v.as_str().ok()),
                ) {
                    (Some(a), Some(b)) => (a.to_string(), b.to_string()),
                    _ => return InvokeResult::InvalidArgs("expected input and output paths".into()),
                };
                let res = std::fs::read(&in_p)
                    .map_err(anyhow::Error::from)
                    .and_then(|raw| AbsintheInfusion::from_bytes(&raw))
                    .and_then(|inf| quantize_infusion_to_q4_0(&inf))
                    .and_then(|(q, rep)| {
                        std::fs::write(&out_p, q.to_bytes()?)?;
                        Ok(serde_json::to_string(&rep)?)
                    });
                match res {
                    Ok(s) => InvokeResult::ok_one(SolidValue::ok(SolidValue::String(s))),
                    Err(e) => InvokeResult::ok_one(SolidValue::err_str(e.to_string())),
                }
            }
            other => InvokeResult::UnknownFunc(format!("{interface}#{other}")),
        }
    }

    fn on_worker_drop(&self, worker_id: u64) {
        self.workers.lock().unwrap().remove(&worker_id);
    }

    fn run_cli(&self, args: &[String]) -> Result<String, String> {
        let cmd = args.first().map(|s| s.as_str()).unwrap_or("list");
        match cmd {
            "info" | "list" => {
                let mut out = String::from("Absinthe — Fruity Open-Weight Image Generation (The Cellar)\n");
                for b in canonical_distillery_catalog() {
                    out.push_str(&format!(
                        "  - {:<24} {:>4}M  ~{:>4} MB (Q4)  {}x{} ({} steps)\n",
                        b.id, b.params_millions, b.approx_q4_mb, b.default_width, b.default_height, b.default_steps
                    ));
                }
                Ok(out)
            }
            other => Err(format!(
                "unknown solid-absinthe command '{other}' (supported: info, list)"
            )),
        }
    }
}

export_solid_native_plugin!(SolidAbsinthePlugin);
