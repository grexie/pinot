//! Native DLL plugin (`cdylib`) entrypoint for **Pinot** (`solid:pinot/inference@0.1.0`).
//!
//! Exposes The Cellar catalog, SHA-256-verified bottle loading (from `NativeAssetRegistry` or
//! local Cellar), BPE tokenization, isolated KV-cached sessions, capability-controlled tool
//! calling, per-token host fuel metering, and automatic `on_worker_drop` cleanup.

use crate::cellar::{
    build_prototype_bottle, canonical_cellar_catalog, BottleInfo, BottleSize, BottleSpec,
    LocalCellar, PinotBottle, Quantization,
};
use crate::engine::{GenerateError, GenerationConfig, GenerationOutput, PinotModel, PinotSession, ToolSpec};
#[cfg(feature = "wgpu")]
use crate::sommelier::{PagingPolicy, SommelierRoutingConfig};
#[cfg(feature = "wgpu")]
use crate::sommelier_gpu::{SommelierGpuEngine, SommelierPersistentSlabPool};
use crate::tokenizer::PinotTokenizer;
use serde::{Deserialize, Serialize};
use solid_native_abi::{
    export_solid_native_plugin, HostBridge, InvokeResult, NativePluginManifest, SolidNativePlugin,
    SolidValue, SOLID_LOG_INFO, SOLID_NATIVE_ABI_VERSION,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Embedded canonical `wit/pinot.wit` definition exported in the native plugin manifest.
pub const PINOT_WIT_SOURCE: &str = include_str!("../../../wit/pinot.wit");

/// Canonical WIT interface identifier exposed by `solid-pinot`.
pub const PINOT_INTERFACE_ID: &str = "solid:pinot/inference@0.1.0";

/// JSON configuration passed to `solid_native_init` for `solid-pinot`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct PinotNativeConfig {
    /// Optional explicit Cellar directory (defaults to `SOLID_CELLAR_DIR` or `~/.solid/cellar`).
    pub cellar_dir: Option<String>,
    /// Optional explicit allow-list of bottle IDs or size slugs (`["moscato", "merlot:2026-q4"]`).
    pub allow_bottles: Vec<String>,
    /// When true (default for local CLI), any verified bottle in Host assets or Cellar may load.
    /// Set `false` with explicit `allow_bottles` for multi-tenant isolation.
    pub allow_all: bool,
    /// If true and a bottle isn't on disk, synthesize a deterministic prototype bottle in memory.
    pub allow_prototype_fallback: bool,
    /// Hard cap on `max_tokens` per `generate` call.
    pub max_tokens_per_call: u32,
    /// Host fuel debited per prompt/generated token.
    pub fuel_per_token: u64,
}

impl Default for PinotNativeConfig {
    fn default() -> Self {
        Self {
            cellar_dir: None,
            allow_bottles: Vec::new(),
            allow_all: true,
            allow_prototype_fallback: false,
            max_tokens_per_call: 2048,
            fuel_per_token: 1_000,
        }
    }
}

enum LoadedPluginModel {
    Dense(Arc<PinotModel>),
    #[cfg(feature = "wgpu")]
    Sommelier {
        engine: Arc<SommelierGpuEngine>,
        tokenizer: Arc<PinotTokenizer>,
        pool: Arc<Mutex<SommelierPersistentSlabPool>>,
        routing_cfg: SommelierRoutingConfig,
    },
}

enum PluginSession {
    Dense(PinotSession),
    #[cfg(feature = "wgpu")]
    Sommelier {
        engine: Arc<SommelierGpuEngine>,
        tokenizer: Arc<PinotTokenizer>,
        pool: Arc<Mutex<SommelierPersistentSlabPool>>,
        routing_cfg: SommelierRoutingConfig,
        system_prompt: Option<String>,
        history: Vec<(String, String)>,
    },
}

#[derive(Default)]
struct WorkerPinotState {
    models: HashMap<u64, LoadedPluginModel>,
    sessions: HashMap<u64, PluginSession>,
}

/// Native Solid DLL plugin implementing `solid:pinot/inference@0.1.0`.
pub struct SolidPinotPlugin {
    host: HostBridge,
    cfg: PinotNativeConfig,
    cellar: LocalCellar,
    next_id: AtomicU64,
    workers: Mutex<HashMap<u64, WorkerPinotState>>,
}

impl SolidPinotPlugin {
    fn alloc_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn is_bottle_allowed(&self, bottle_id: &str) -> bool {
        if self.cfg.allow_all {
            return true;
        }
        let canonical = BottleSpec::parse(bottle_id)
            .map(|s| s.canonical_id())
            .unwrap_or_else(|_| bottle_id.to_string());
        self.cfg.allow_bottles.iter().any(|allowed| {
            allowed == bottle_id
                || allowed == &canonical
                || BottleSpec::parse(allowed)
                    .map(|s| s.canonical_id() == canonical)
                    .unwrap_or(false)
        })
    }

    fn encode_bottle_info(info: &BottleInfo) -> SolidValue {
        let size_str = match info.size {
            BottleSize::Moscato => "moscato",
            BottleSize::Riesling => "riesling",
            BottleSize::Merlot => "merlot",
            BottleSize::Malbec => "malbec",
            BottleSize::Shiraz => "shiraz",
            BottleSize::Amarone => "amarone",
            BottleSize::Port => "port",
            BottleSize::Madeira => "madeira",
            BottleSize::Sherry => "sherry",
        };
        let quant_str = match info.quantization {
            Quantization::Q4_0 => "q4",
            Quantization::F16 => "float16",
            Quantization::F32 => "float32",
        };
        SolidValue::Record(vec![
            ("id".into(), SolidValue::String(info.id.clone())),
            ("size".into(), SolidValue::Enum(size_str.into())),
            ("vintage".into(), SolidValue::String(info.vintage.clone())),
            (
                "specialty".into(),
                match &info.variant {
                    Some(v) => SolidValue::some(SolidValue::String(v.clone())),
                    None => SolidValue::none(),
                },
            ),
            ("params-millions".into(), SolidValue::U32(info.params_millions)),
            ("approx-q4-mb".into(), SolidValue::U32(info.approx_q4_mb)),
            ("quantization".into(), SolidValue::Enum(quant_str.into())),
            ("vocab-size".into(), SolidValue::U32(info.vocab_size)),
            ("context-length".into(), SolidValue::U32(info.context_length)),
            ("sha256".into(), SolidValue::String(info.sha256.clone())),
        ])
    }

    fn parse_tools(val: &SolidValue) -> Result<Vec<ToolSpec>, String> {
        let list = val.as_list()?;
        let mut out = Vec::with_capacity(list.len());
        for item in list {
            out.push(ToolSpec {
                name: item.record_field("name")?.as_str()?.to_string(),
                description: item.record_field("description")?.as_str()?.to_string(),
                parameters_schema_json: item
                    .record_field("parameters-schema-json")?
                    .as_str()?
                    .to_string(),
            });
        }
        Ok(out)
    }

    fn parse_gen_config(&self, val: &SolidValue) -> Result<GenerationConfig, String> {
        let max_tokens = val
            .record_field("max-tokens")?
            .as_u32()?
            .min(self.cfg.max_tokens_per_call);
        let temperature = val.record_field("temperature")?.as_f32()?;
        let top_p = val.record_field("top-p")?.as_f32()?;
        let top_k = val.record_field("top-k")?.as_u32()?;
        let seed = match val.record_field("seed")?.as_option()? {
            Some(v) => Some(v.as_u64()?),
            None => None,
        };
        let stop_vals = val.record_field("stop-sequences")?.as_list()?;
        let mut stop_sequences = Vec::with_capacity(stop_vals.len());
        for s in stop_vals {
            stop_sequences.push(s.as_str()?.to_string());
        }
        Ok(GenerationConfig {
            max_tokens,
            temperature,
            top_p,
            top_k,
            seed,
            stop_sequences,
        })
    }

    fn resolve_and_load_model(&self, bottle_id: &str) -> Result<LoadedPluginModel, String> {
        // 1. Check supervisor-registered SHA-256-verified assets first (zero guest copy!).
        if let Some((bytes, _sha)) = self.host.get_registered_asset(bottle_id) {
            let b = PinotBottle::from_bytes(&bytes).map_err(|e| e.to_string())?;
            return PinotModel::from_bottle(&b)
                .map(|m| LoadedPluginModel::Dense(Arc::new(m)))
                .map_err(|e| e.to_string());
        }
        if let Ok(spec) = BottleSpec::parse(bottle_id) {
            if let Some((bytes, _sha)) = self.host.get_registered_asset(&spec.canonical_id()) {
                let b = PinotBottle::from_bytes(&bytes).map_err(|e| e.to_string())?;
                return PinotModel::from_bottle(&b)
                    .map(|m| LoadedPluginModel::Dense(Arc::new(m)))
                    .map_err(|e| e.to_string());
            }
        }
        // 2. Check local Cellar + sibling Sommelier directory on disk.
        match self.cellar.resolve_bottle_path(bottle_id) {
            Ok(path) => {
                if LocalCellar::is_sommelier_bottle(&path) {
                    #[cfg(feature = "wgpu")]
                    {
                        let eng = SommelierGpuEngine::open(&path, false)
                            .map_err(|e| e.to_string())?;
                        let tokenizer = Arc::new(PinotTokenizer::from_data(
                            &eng.somm_file.header.tokenizer,
                        ));
                        let slab_bytes = eng.arch.expert_q4_bytes().max(1);
                        let target_pool_bytes: u64 = 4_800 * 1024 * 1024;
                        let cap = ((target_pool_bytes / slab_bytes) as usize)
                            .clamp(64, eng.arch.total_experts().min(2560));
                        let mut pool = eng.create_persistent_slab_pool(cap, PagingPolicy::Lru);
                        let draft_cand = self.cellar.dir().join("riesling__2026-q4.pinot");
                        if draft_cand.is_file() {
                            let _ = pool.attach_draft_bottle(&draft_cand, 7);
                        }
                        let min_k = (eng.arch.top_k / 2).max(4);
                        let routing_cfg = SommelierRoutingConfig::native_sparse(min_k, 0.88);
                        return Ok(LoadedPluginModel::Sommelier {
                            engine: Arc::new(eng),
                            tokenizer,
                            pool: Arc::new(Mutex::new(pool)),
                            routing_cfg,
                        });
                    }
                    #[cfg(not(feature = "wgpu"))]
                    {
                        return Err(
                            "Sommelier SOMM01 bottle requires solid-pinot compiled with `wgpu` GPU feature"
                                .to_string(),
                        );
                    }
                }
                let raw = std::fs::read(&path).map_err(|e| e.to_string())?;
                let b = PinotBottle::from_bytes(&raw).map_err(|e| e.to_string())?;
                PinotModel::from_bottle(&b)
                    .map(|m| LoadedPluginModel::Dense(Arc::new(m)))
                    .map_err(|e| e.to_string())
            }
            Err(err) => {
                if self.cfg.allow_prototype_fallback {
                    let spec = BottleSpec::parse(bottle_id).map_err(|e| e.to_string())?;
                    let b = build_prototype_bottle(&spec).map_err(|e| e.to_string())?;
                    PinotModel::from_bottle(&b)
                        .map(|m| LoadedPluginModel::Dense(Arc::new(m)))
                        .map_err(|e| e.to_string())
                } else {
                    Err(err.to_string())
                }
            }
        }
    }
}

impl SolidNativePlugin for SolidPinotPlugin {
    fn manifest() -> NativePluginManifest {
        NativePluginManifest {
            abi_version: SOLID_NATIVE_ABI_VERSION,
            name: "solid-pinot".to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            kind: "llm".to_string(),
            description: "Pinot open-weight local LLM runtime (Moscato / Riesling / Merlot / Malbec, Q4_0 bottles, BPE, tool calling)".to_string(),
            interfaces: vec![PINOT_INTERFACE_ID.to_string()],
            wit_source: PINOT_WIT_SOURCE.to_string(),
            requires_main_thread: false,
            cli_commands: vec!["pinot".to_string()],
        }
    }

    fn init(host: HostBridge, config_json: &str) -> Result<Self, String> {
        let cfg: PinotNativeConfig = if config_json.trim().is_empty() || config_json.trim() == "{}" {
            PinotNativeConfig::default()
        } else {
            serde_json::from_str(config_json)
                .map_err(|e| format!("invalid solid-pinot config JSON: {e}"))?
        };
        let cellar = match &cfg.cellar_dir {
            Some(dir) if !dir.trim().is_empty() => LocalCellar::open(dir),
            _ => LocalCellar::open_default(),
        };
        host.log(
            SOLID_LOG_INFO,
            &format!(
                "solid-pinot native plugin initialized (cellar='{}', allow_all={})",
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
        if interface != PINOT_INTERFACE_ID {
            return InvokeResult::UnknownFunc(format!("{interface}#{func}"));
        }

        match func {
            "list-cellar" => {
                let mut catalog = canonical_cellar_catalog();
                let installed = self.cellar.list_installed();
                for inst in installed {
                    if let Some(slot) = catalog.iter_mut().find(|c| c.id == inst.id) {
                        *slot = inst;
                    } else {
                        catalog.push(inst);
                    }
                }
                InvokeResult::ok_one(SolidValue::List(
                    catalog.iter().map(Self::encode_bottle_info).collect(),
                ))
            }
            "load-bottle" => {
                let Some(bottle_id) = args.first().and_then(|v| v.as_str().ok()) else {
                    return InvokeResult::InvalidArgs("load-bottle(bottle-id)".into());
                };
                if !self.is_bottle_allowed(bottle_id) {
                    return InvokeResult::ok_one(SolidValue::err_str(format!(
                        "Pinot bottle '{bottle_id}' denied by PinotPolicy"
                    )));
                }
                let model = match self.resolve_and_load_model(bottle_id) {
                    Ok(m) => m,
                    Err(e) => return InvokeResult::ok_one(SolidValue::err_str(e)),
                };
                let model_id = self.alloc_id();
                self.workers
                    .lock()
                    .unwrap()
                    .entry(worker_id)
                    .or_default()
                    .models
                    .insert(model_id, model);
                InvokeResult::ok_one(SolidValue::ok(SolidValue::U64(model_id)))
            }
            "unload-bottle" => {
                let Some(model_id) = args.first().and_then(|v| v.as_u64().ok()) else {
                    return InvokeResult::InvalidArgs("unload-bottle(model-id)".into());
                };
                let removed = self
                    .workers
                    .lock()
                    .unwrap()
                    .get_mut(&worker_id)
                    .and_then(|w| w.models.remove(&model_id))
                    .is_some();
                if removed {
                    InvokeResult::ok_one(SolidValue::ok_unit())
                } else {
                    InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown or unauthorized Pinot model handle {model_id}"
                    )))
                }
            }
            "tokenize" => {
                let (Some(model_id), Some(text)) = (
                    args.first().and_then(|v| v.as_u64().ok()),
                    args.get(1).and_then(|v| v.as_str().ok()),
                ) else {
                    return InvokeResult::InvalidArgs("tokenize(model-id, text)".into());
                };
                let ids = {
                    let map = self.workers.lock().unwrap();
                    match map.get(&worker_id).and_then(|w| w.models.get(&model_id)) {
                        Some(LoadedPluginModel::Dense(m)) => m.tokenizer.encode(text),
                        #[cfg(feature = "wgpu")]
                        Some(LoadedPluginModel::Sommelier { tokenizer, .. }) => tokenizer.encode(text),
                        None => {
                            return InvokeResult::ok_one(SolidValue::err_str(format!(
                                "unknown or unauthorized Pinot model handle {model_id}"
                            )));
                        }
                    }
                };
                InvokeResult::ok_one(SolidValue::ok(SolidValue::List(
                    ids.into_iter().map(SolidValue::U32).collect(),
                )))
            }
            "detokenize" => {
                let (Some(model_id), Some(tok_vals)) = (
                    args.first().and_then(|v| v.as_u64().ok()),
                    args.get(1).and_then(|v| v.as_list().ok()),
                ) else {
                    return InvokeResult::InvalidArgs("detokenize(model-id, tokens)".into());
                };
                let mut ids = Vec::with_capacity(tok_vals.len());
                for v in tok_vals {
                    match v.as_u32() {
                        Ok(id) => ids.push(id),
                        Err(e) => return InvokeResult::InvalidArgs(e),
                    }
                }
                let text = {
                    let map = self.workers.lock().unwrap();
                    match map.get(&worker_id).and_then(|w| w.models.get(&model_id)) {
                        Some(LoadedPluginModel::Dense(m)) => m.tokenizer.decode(&ids, true),
                        #[cfg(feature = "wgpu")]
                        Some(LoadedPluginModel::Sommelier { tokenizer, .. }) => {
                            tokenizer.decode(&ids, true)
                        }
                        None => {
                            return InvokeResult::ok_one(SolidValue::err_str(format!(
                                "unknown or unauthorized Pinot model handle {model_id}"
                            )));
                        }
                    }
                };
                InvokeResult::ok_one(SolidValue::ok(SolidValue::String(text)))
            }
            "create-session" => {
                let (Some(model_id), Some(sys_val), Some(tools_val)) = (
                    args.first().and_then(|v| v.as_u64().ok()),
                    args.get(1),
                    args.get(2),
                ) else {
                    return InvokeResult::InvalidArgs(
                        "create-session(model-id, system-prompt, tools)".into(),
                    );
                };
                let system_prompt = match sys_val.as_option() {
                    Ok(Some(v)) => match v.as_str() {
                        Ok(s) => Some(s.to_string()),
                        Err(e) => return InvokeResult::InvalidArgs(e),
                    },
                    Ok(None) => None,
                    Err(e) => return InvokeResult::InvalidArgs(e),
                };
                let tools = match Self::parse_tools(tools_val) {
                    Ok(t) => t,
                    Err(e) => return InvokeResult::InvalidArgs(e),
                };
                let sess = {
                    let map = self.workers.lock().unwrap();
                    match map.get(&worker_id).and_then(|w| w.models.get(&model_id)) {
                        Some(LoadedPluginModel::Dense(m)) => {
                            PluginSession::Dense(PinotSession::new(m.clone(), system_prompt, tools))
                        }
                        #[cfg(feature = "wgpu")]
                        Some(LoadedPluginModel::Sommelier {
                            engine,
                            tokenizer,
                            pool,
                            routing_cfg,
                        }) => PluginSession::Sommelier {
                            engine: engine.clone(),
                            tokenizer: tokenizer.clone(),
                            pool: pool.clone(),
                            routing_cfg: routing_cfg.clone(),
                            system_prompt,
                            history: Vec::new(),
                        },
                        None => {
                            return InvokeResult::ok_one(SolidValue::err_str(format!(
                                "unknown or unauthorized Pinot model handle {model_id}"
                            )));
                        }
                    }
                };
                let sess_id = self.alloc_id();
                self.workers
                    .lock()
                    .unwrap()
                    .entry(worker_id)
                    .or_default()
                    .sessions
                    .insert(sess_id, sess);
                InvokeResult::ok_one(SolidValue::ok(SolidValue::U64(sess_id)))
            }
            "generate" => {
                let (Some(session_id), Some(prompt), Some(cfg_val)) = (
                    args.first().and_then(|v| v.as_u64().ok()),
                    args.get(1).and_then(|v| v.as_str().ok()),
                    args.get(2),
                ) else {
                    return InvokeResult::InvalidArgs(
                        "generate(session-id, prompt, config)".into(),
                    );
                };
                let gen_cfg = match self.parse_gen_config(cfg_val) {
                    Ok(c) => c,
                    Err(e) => return InvokeResult::InvalidArgs(e),
                };

                let mut map = self.workers.lock().unwrap();
                let Some(session) = map
                    .get_mut(&worker_id)
                    .and_then(|w| w.sessions.get_mut(&session_id))
                else {
                    return InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown or unauthorized Pinot session handle {session_id}"
                    )));
                };

                let fuel_per_tok = self.cfg.fuel_per_token;
                let host = &self.host;
                let gen_res: Result<GenerationOutput, GenerateError> = match session {
                    PluginSession::Dense(s) => s.generate(prompt, &gen_cfg, |tokens| {
                        let cost = (tokens as u64).saturating_mul(fuel_per_tok);
                        host.debit_fuel(worker_id, cost).map_err(|_| ())
                    }),
                    #[cfg(feature = "wgpu")]
                    PluginSession::Sommelier {
                        engine,
                        tokenizer,
                        pool,
                        routing_cfg,
                        system_prompt,
                        history,
                    } => {
                        let mut full = String::new();
                        if let Some(sys) = system_prompt {
                            full.push_str("<|im_start|>system\n");
                            full.push_str(sys);
                            full.push_str("<|im_end|>\n");
                        }
                        for (role, content) in history.iter() {
                            full.push_str("<|im_start|>");
                            full.push_str(role);
                            full.push('\n');
                            full.push_str(content);
                            full.push_str("<|im_end|>\n");
                        }
                        full.push_str("<|im_start|>user\n");
                        full.push_str(prompt);
                        full.push_str("<|im_end|>\n<|im_start|>assistant\n");
                        let p_toks = tokenizer.encode(&full);
                        let p_len = p_toks.len() as u32;
                        if host
                            .debit_fuel(worker_id, (p_len as u64).saturating_mul(fuel_per_tok))
                            .is_err()
                        {
                            Err(GenerateError::OutOfFuel)
                        } else {
                            let mut pg = pool.lock().unwrap();
                            let mut out_of_fuel = false;
                            let mut debited_gen = 0usize;
                            match engine.generate_streaming_v8(
                                &p_toks,
                                gen_cfg.max_tokens as usize,
                                &mut pg,
                                routing_cfg.clone(),
                                gen_cfg.temperature,
                                gen_cfg.top_p,
                                |prefilling, _, _, _, n_gen| {
                                    if !prefilling && n_gen > debited_gen {
                                        let delta = (n_gen - debited_gen) as u64;
                                        debited_gen = n_gen;
                                        if host
                                            .debit_fuel(worker_id, delta.saturating_mul(fuel_per_tok))
                                            .is_err()
                                        {
                                            out_of_fuel = true;
                                            return false;
                                        }
                                    }
                                    true
                                },
                            ) {
                                Ok((gen_ids, text, _tel, _pre, _dec, reason)) => {
                                    if out_of_fuel {
                                        Err(GenerateError::OutOfFuel)
                                    } else {
                                        history.push(("user".to_string(), prompt.to_string()));
                                        history.push(("assistant".to_string(), text.clone()));
                                        Ok(GenerationOutput {
                                            text,
                                            tokens_generated: gen_ids.len() as u32,
                                            prompt_tokens: p_len,
                                            finish_reason: reason,
                                            tool_calls: Vec::new(),
                                        })
                                    }
                                }
                                Err(e) => Err(GenerateError::Runtime(e.to_string())),
                            }
                        }
                    }
                };
                match gen_res {
                    Ok(out) => {
                        let tool_calls = out
                            .tool_calls
                            .into_iter()
                            .map(|tc| {
                                SolidValue::Record(vec![
                                    ("id".into(), SolidValue::String(tc.id)),
                                    ("name".into(), SolidValue::String(tc.name)),
                                    (
                                        "arguments-json".into(),
                                        SolidValue::String(tc.arguments_json),
                                    ),
                                ])
                            })
                            .collect();
                        InvokeResult::ok_one(SolidValue::ok(SolidValue::Record(vec![
                            ("text".into(), SolidValue::String(out.text)),
                            (
                                "tokens-generated".into(),
                                SolidValue::U32(out.tokens_generated),
                            ),
                            ("prompt-tokens".into(), SolidValue::U32(out.prompt_tokens)),
                            ("finish-reason".into(), SolidValue::String(out.finish_reason)),
                            ("tool-calls".into(), SolidValue::List(tool_calls)),
                        ])))
                    }
                    Err(GenerateError::OutOfFuel) => InvokeResult::OutOfFuel,
                    Err(GenerateError::Runtime(msg)) => {
                        InvokeResult::ok_one(SolidValue::err_str(msg))
                    }
                }
            }
            "append-tool-result" => {
                let (Some(session_id), Some(call_id), Some(result_json)) = (
                    args.first().and_then(|v| v.as_u64().ok()),
                    args.get(1).and_then(|v| v.as_str().ok()),
                    args.get(2).and_then(|v| v.as_str().ok()),
                ) else {
                    return InvokeResult::InvalidArgs(
                        "append-tool-result(session-id, call-id, result-json)".into(),
                    );
                };
                let mut map = self.workers.lock().unwrap();
                let Some(session) = map
                    .get_mut(&worker_id)
                    .and_then(|w| w.sessions.get_mut(&session_id))
                else {
                    return InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown or unauthorized Pinot session handle {session_id}"
                    )));
                };
                match session {
                    PluginSession::Dense(s) => s.append_tool_result(call_id, result_json),
                    #[cfg(feature = "wgpu")]
                    PluginSession::Sommelier { history, .. } => {
                        history.push((
                            "tool".to_string(),
                            format!("[tool_result id={call_id}]\n{result_json}"),
                        ));
                    }
                }
                InvokeResult::ok_one(SolidValue::ok_unit())
            }
            "close-session" => {
                let Some(session_id) = args.first().and_then(|v| v.as_u64().ok()) else {
                    return InvokeResult::InvalidArgs("close-session(session-id)".into());
                };
                let removed = self
                    .workers
                    .lock()
                    .unwrap()
                    .get_mut(&worker_id)
                    .and_then(|w| w.sessions.remove(&session_id))
                    .is_some();
                if removed {
                    InvokeResult::ok_one(SolidValue::ok_unit())
                } else {
                    InvokeResult::ok_one(SolidValue::err_str(format!(
                        "unknown or unauthorized Pinot session handle {session_id}"
                    )))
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
            "list" | "cellar" => {
                let mut out = String::from("Pinot — The Cellar (Dense + Sommelier v8 MoE Lineup)\n");
                for b in canonical_cellar_catalog() {
                    out.push_str(&format!(
                        "  - {:<16} {:>4}M  ~{:>4} MB (Q4)  {}\n",
                        b.id,
                        b.params_millions,
                        b.approx_q4_mb,
                        b.size.character()
                    ));
                }
                let installed = self.cellar.list_installed();
                if !installed.is_empty() {
                    out.push_str(&format!(
                        "\nInstalled locally ({}):\n",
                        self.cellar.dir().display()
                    ));
                    for inst in installed {
                        out.push_str(&format!(
                            "  * {} [{}] sha256={}...\n",
                            inst.id,
                            inst.quantization.wit_name(),
                            &inst.sha256[..12.min(inst.sha256.len())]
                        ));
                    }
                }
                Ok(out)
            }
            "info" => Ok(format!(
                "solid-pinot native plugin (cellar='{}', bottles={}, sommelier_v8=true, wgpu_feature={})\n",
                self.cellar.dir().display(),
                BottleSize::ALL.len(),
                cfg!(feature = "wgpu")
            )),
            other => Err(format!(
                "unknown solid-pinot plugin command '{other}' (supported: list, info; use `solid pinot --help` for full CLI)"
            )),
        }
    }
}

export_solid_native_plugin!(SolidPinotPlugin);
