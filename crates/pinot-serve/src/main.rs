//! **pinot-serve** — Open-Source Self-Hosted OpenAI-Compatible GPU Inference Server for Pinot & Sommelier v8.
//!
//! Serves dense Pinot bottles (`riesling`, `merlot`, `malbec`), paged **Sommelier `SOMM01` MoE**
//! bottles (`olmoe`, `shiraz` 30B, `amarone` 80B), and optional co-resident **Pinot Firewater**
//! JSON decision scoring over:
//! - `GET /` — Built-in zero-dependency streaming Web Chat UI
//! - `GET /ping`, `GET /health`, `GET /v1/models`, `GET /metrics`
//! - `POST /v1/chat/completions` (both standard JSON and `"stream": true` OpenAI SSE!)
//! - `POST /v1/firewater/score` (when `--firewater` is loaded)

use anyhow::{bail, Context, Result};
use bytes::Bytes;
use clap::Parser;
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use solid_firewater::{FirewaterBottle, FirewaterModel, FirewaterRequest};
use solid_pinot::{
    parse_byte_budget, GenerationConfig, LocalCellar, PagingPolicy, PinotBottle, PinotModel,
    PinotSession, PinotTokenizer, SommelierFile, SommelierGpuEngine, SommelierPersistentSlabPool,
    SommelierRoutingConfig, ToolSpec, SOMMELIER_MAGIC,
};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncRead, AsyncWrite};

type RespBody = BoxBody<Bytes, std::convert::Infallible>;

const SELF_HOSTED_UI_HTML: &str = include_str!("ui.html");

struct ChannelBody {
    rx: tokio::sync::mpsc::UnboundedReceiver<Bytes>,
}

impl hyper::body::Body for ChannelBody {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<std::result::Result<hyper::body::Frame<Self::Data>, Self::Error>>>
    {
        match self.rx.poll_recv(cx) {
            std::task::Poll::Ready(Some(b)) => {
                std::task::Poll::Ready(Some(Ok(hyper::body::Frame::data(b))))
            }
            std::task::Poll::Ready(None) => std::task::Poll::Ready(None),
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "pinot-serve",
    about = "Open-source self-hosted OpenAI-compatible GPU inference server for Pinot and Sommelier v8"
)]
struct Args {
    /// Cellar bottle slug (e.g. `amarone`, `shiraz`, `malbec`, `olmoe`), local path, or HTTPS URL.
    #[arg(long, env = "PINOT_MODEL", default_value = "amarone")]
    model: String,

    /// Optional local path or HTTPS URL to a co-resident Firewater bottle (`none` to disable).
    #[arg(long, env = "PINOT_FIREWATER", default_value = "none")]
    firewater: String,

    /// Local cache directory for downloaded bottles.
    #[arg(long, env = "PINOT_CACHE_DIR", default_value = "/tmp/pinot-cache")]
    cache_dir: PathBuf,

    /// Listen address (e.g. `127.0.0.1:8080` for local-only, `0.0.0.0:8080` for LAN/tunnel).
    #[arg(long, env = "BIND_ADDR", default_value = "127.0.0.1:8080")]
    bind: String,

    /// Optional Bearer API key protecting `/v1/*` endpoints (unset = open local access).
    #[arg(long, env = "PINOT_API_KEY")]
    api_key: Option<String>,

    /// Hard resident GPU memory budget for Sommelier `SOMM01` slab pool (e.g. `8GiB` or `20GiB`;
    /// `auto` picks a zero-swap 4.69 GiB expert pool on 16 GiB Apple Silicon unified memory).
    #[arg(long, env = "SOMMELIER_RESIDENT_BUDGET", default_value = "auto")]
    vram_budget: String,

    /// Sommelier routing mode (`transparent` | `sparse-p88` | `sparse-p90` | `sparse-p92` | `sparse` | `adaptive`).
    #[arg(long, env = "SOMMELIER_ROUTING", default_value = "sparse-p88")]
    sommelier_routing: String,

    /// Optional co-resident speculative draft bottle (e.g. `riesling__2026-q4.pinot`, `auto` to
    /// discover from `~/.solid/cellar`, or `none` to disable speculative decoding).
    #[arg(long, env = "PINOT_DRAFT_MODEL", default_value = "auto")]
    draft: String,

    /// Speculative lookahead window `k` when a draft bottle is attached (Sommelier v8 default: `7`).
    #[arg(long, env = "SOMMELIER_SPEC_K", default_value_t = 7)]
    spec_k: usize,

    /// Enforce strict `F_NOCACHE` direct SSD I/O on Sommelier expert reads.
    #[arg(long, env = "SOMMELIER_NOCACHE", default_value_t = false)]
    nocache: bool,

    /// Optional idle self-shutdown timeout in seconds (0 = disabled).
    #[arg(long, env = "IDLE_SHUTDOWN_SECS", default_value_t = 0)]
    idle_shutdown_secs: u64,
}

enum LoadedPrimary {
    Dense {
        model: Arc<PinotModel>,
    },
    Sommelier {
        model_id: String,
        engine: Arc<SommelierGpuEngine>,
        persistent_pool: Arc<Mutex<SommelierPersistentSlabPool>>,
        routing_cfg: SommelierRoutingConfig,
    },
    FirewaterOnly(Arc<FirewaterModel>),
}

impl LoadedPrimary {
    fn model_id(&self) -> &str {
        match self {
            Self::Dense { model } => &model.info.id,
            Self::Sommelier { model_id, .. } => model_id,
            Self::FirewaterOnly(f) => &f.info.id,
        }
    }

    fn kind_str(&self) -> &'static str {
        match self {
            Self::Dense { .. } => "pinot-dense",
            Self::Sommelier { .. } => "pinot-sommelier-moe",
            Self::FirewaterOnly(_) => "pinot-firewater",
        }
    }
}

struct ServeState {
    started_at: Instant,
    last_active_epoch_ms: AtomicU64,
    total_requests: AtomicU64,
    total_tokens_generated: AtomicU64,
    primary: LoadedPrimary,
    firewater: Option<Arc<FirewaterModel>>,
    api_key: Option<String>,
    resident_vram_budget_bytes: u64,
    gpu_backend: String,
}

impl ServeState {
    fn touch(&self) {
        self.last_active_epoch_ms.store(now_ms(), Ordering::Relaxed);
        self.total_requests.fetch_add(1, Ordering::Relaxed);
    }

    fn idle_seconds(&self) -> u64 {
        let last = self.last_active_epoch_ms.load(Ordering::Relaxed);
        now_ms().saturating_sub(last) / 1000
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.cache_dir)?;

    let vram_bytes = if args.vram_budget.eq_ignore_ascii_case("auto") {
        if cfg!(target_vendor = "apple") {
            7_500 * 1024 * 1024u64
        } else {
            20 * 1024 * 1024 * 1024u64
        }
    } else {
        parse_byte_budget(&args.vram_budget).unwrap_or(8 * 1024 * 1024 * 1024)
    };
    let gpu_backend = solid_pinot::active_gpu_backend().unwrap_or_else(|| "CPU".to_string());

    let primary_path = resolve_artifact(&args.model, &args.cache_dir, "primary.pinot").await?;
    let primary = if is_sommelier_file(&primary_path) {
        let somm = SommelierFile::open(&primary_path, args.nocache)?;
        let model_id = somm.header.info.id.clone();
        let skel = somm.header.resident_byte_len;
        let slab = somm.header.arch.expert_q4_bytes().max(1);
        let headroom = if cfg!(target_vendor = "apple") {
            1_024 * 1024 * 1024u64
        } else {
            1_536 * 1024 * 1024u64
        };
        let pool_bytes = vram_bytes
            .saturating_sub(skel)
            .saturating_sub(headroom)
            .max(256 * 1024 * 1024);
        let cap = ((pool_bytes / slab) as usize).clamp(64, somm.header.arch.total_experts());
        let min_k_v8 = (somm.header.arch.top_k / 2).max(4);
        let routing_cfg = match args.sommelier_routing.as_str() {
            "sparse-p88" | "v8" => SommelierRoutingConfig::native_sparse(min_k_v8, 0.88),
            "sparse-p90" => SommelierRoutingConfig::native_sparse(min_k_v8, 0.90),
            "sparse-p92" => SommelierRoutingConfig::native_sparse(min_k_v8, 0.92),
            "sparse-p94" => SommelierRoutingConfig::native_sparse(min_k_v8, 0.94),
            "sparse" | "sparse-p85" => SommelierRoutingConfig::native_sparse(4, 0.85),
            "adaptive" | "self-adjusting" => {
                SommelierRoutingConfig::adaptive(8, 2, 0.90, 0.35, 4, 0.85)
            }
            _ => SommelierRoutingConfig::transparent(),
        };
        drop(somm);
        let eng = SommelierGpuEngine::open(&primary_path, args.nocache)?;
        let mut persistent_pool = eng.create_persistent_slab_pool(cap, PagingPolicy::Lru);

        let draft_candidate: Option<PathBuf> = match args.draft.trim() {
            "" | "none" | "off" => None,
            "auto" => {
                let cellar_draft = LocalCellar::open_default()
                    .dir()
                    .join("riesling__2026-q4.pinot");
                if cellar_draft.is_file() {
                    Some(cellar_draft)
                } else {
                    None
                }
            }
            explicit => resolve_artifact(explicit, &args.cache_dir, "draft.pinot")
                .await
                .ok(),
        };
        if let Some(dp) = draft_candidate {
            match persistent_pool.attach_draft_bottle(&dp, args.spec_k) {
                Ok(did) => println!(
                    "[pinot-serve] Attached Sommelier v8 GPU draft '{}' (k={}, Q4_0 lm_head, exact greedy parity)",
                    did, args.spec_k
                ),
                Err(e) => eprintln!("[pinot-serve] Draft bottle warning ({}): {e}", dp.display()),
            }
        }
        println!(
            "[pinot-serve] Loaded Sommelier v8 {} (skel={:.2} GiB, persistent pool={} slabs / {:.2} GiB, metal_v8={}, draft={:?}, routing={}, gpu={})",
            model_id,
            skel as f64 / (1024.0 * 1024.0 * 1024.0),
            cap,
            (cap as f64 * slab as f64) / (1024.0 * 1024.0 * 1024.0),
            persistent_pool.is_metal_v8_active(),
            persistent_pool.draft_id(),
            args.sommelier_routing,
            gpu_backend
        );
        LoadedPrimary::Sommelier {
            model_id,
            engine: Arc::new(eng),
            persistent_pool: Arc::new(Mutex::new(persistent_pool)),
            routing_cfg,
        }
    } else if primary_path.to_string_lossy().ends_with(".firewater") {
        let b = FirewaterBottle::from_bytes(&std::fs::read(&primary_path)?)?;
        let m = Arc::new(FirewaterModel::from_bottle(&b)?);
        println!(
            "[pinot-serve] Loaded Firewater {} (backend={})",
            m.info.id,
            m.backend_name()
        );
        LoadedPrimary::FirewaterOnly(m)
    } else {
        let b = PinotBottle::from_bytes(&std::fs::read(&primary_path)?)?;
        let m = Arc::new(PinotModel::from_bottle(&b)?);
        println!(
            "[pinot-serve] Loaded Pinot {} (gpu={}, lm_head_quant={})",
            m.info.id,
            gpu_backend,
            solid_pinot::LmHeadQuant::from_env().label()
        );
        LoadedPrimary::Dense { model: m }
    };

    let firewater = match &primary {
        LoadedPrimary::FirewaterOnly(f) => Some(f.clone()),
        _ if args.firewater == "none" || args.firewater == "off" || args.firewater.is_empty() => {
            None
        }
        _ => match resolve_artifact(&args.firewater, &args.cache_dir, "firewater.firewater").await {
            Ok(fw_path) => match std::fs::read(&fw_path)
                .map_err(anyhow::Error::from)
                .and_then(|bytes| FirewaterBottle::from_bytes(&bytes))
                .and_then(|b| FirewaterModel::from_bottle(&b))
            {
                Ok(m) => {
                    println!(
                        "[pinot-serve] Co-loaded Firewater {} (backend={})",
                        m.info.id,
                        m.backend_name()
                    );
                    Some(Arc::new(m))
                }
                Err(e) => {
                    eprintln!("[pinot-serve] Firewater load warning: {e}");
                    None
                }
            },
            Err(e) => {
                eprintln!("[pinot-serve] Firewater unavailable ({e}); continuing without Firewater");
                None
            }
        },
    };

    let state = Arc::new(ServeState {
        started_at: Instant::now(),
        last_active_epoch_ms: AtomicU64::new(now_ms()),
        total_requests: AtomicU64::new(0),
        total_tokens_generated: AtomicU64::new(0),
        primary,
        firewater,
        api_key: args.api_key.filter(|k| !k.trim().is_empty()),
        resident_vram_budget_bytes: vram_bytes,
        gpu_backend,
    });

    if args.idle_shutdown_secs > 0 {
        let st = state.clone();
        let max_idle = args.idle_shutdown_secs;
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_secs(15)).await;
                if st.idle_seconds() >= max_idle {
                    println!("[pinot-serve] Idle {max_idle}s reached; exiting cleanly.");
                    std::process::exit(0);
                }
            }
        });
    }

    let addr: SocketAddr = args
        .bind
        .parse()
        .with_context(|| format!("invalid bind '{}'", args.bind))?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!(
        "[pinot-serve] Listening on http://{} (Web UI at /, OpenAI API at /v1/chat/completions)",
        listener.local_addr()?
    );

    loop {
        let (stream, _) = listener.accept().await?;
        let io = TokioIoAdapter(stream);
        let st = state.clone();
        tokio::spawn(async move {
            let svc = service_fn(move |req: Request<Incoming>| {
                let st = st.clone();
                async move { Ok::<_, hyper::Error>(handle_http(req, st).await) }
            });
            let _ = http1::Builder::new().serve_connection(io, svc).await;
        });
    }
}

async fn resolve_artifact(spec: &str, cache_dir: &Path, fallback_name: &str) -> Result<PathBuf> {
    if spec.starts_with("http://") || spec.starts_with("https://") {
        let fname = spec
            .rsplit('/')
            .next()
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_name);
        let dest = cache_dir.join(fname);
        if dest.is_file() && std::fs::metadata(&dest).map(|m| m.len() > 1024).unwrap_or(false) {
            return Ok(dest);
        }
        let tmp = cache_dir.join(format!("{fname}.part"));
        println!("[pinot-serve] Downloading {spec} -> {}...", dest.display());
        let status = tokio::process::Command::new("curl")
            .args(["-fsSL", "--retry", "3", "-o", &tmp.to_string_lossy(), spec])
            .status()
            .await?;
        if !status.success() {
            bail!("failed to download artifact from {spec}");
        }
        std::fs::rename(&tmp, &dest)?;
        return Ok(dest);
    }
    let p = PathBuf::from(spec);
    if p.is_file() {
        return Ok(p);
    }
    if let Ok(resolved) = LocalCellar::open_default().resolve_bottle_path(spec) {
        return Ok(resolved);
    }
    bail!(
        "bottle '{}' not found on disk or in local Cellar (~/.solid/cellar or ~/.solid/sommelier)",
        spec
    )
}

fn is_sommelier_file(p: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = std::fs::File::open(p) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == SOMMELIER_MAGIC
}

async fn handle_http(req: Request<Incoming>, st: Arc<ServeState>) -> Response<RespBody> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    if method == Method::OPTIONS {
        return Response::builder()
            .status(StatusCode::NO_CONTENT)
            .header("access-control-allow-origin", "*")
            .header("access-control-allow-methods", "GET, POST, OPTIONS")
            .header("access-control-allow-headers", "Content-Type, Authorization")
            .body(Full::new(Bytes::new()).boxed())
            .unwrap();
    }

    if let Some(expected) = &st.api_key {
        if path.starts_with("/v1/") {
            let ok = req
                .headers()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                .and_then(|h| {
                    h.strip_prefix("Bearer ")
                        .or_else(|| h.strip_prefix("bearer "))
                })
                .map(|tok| tok.trim() == expected.trim())
                .unwrap_or(false);
            if !ok {
                return json_resp(
                    StatusCode::UNAUTHORIZED,
                    json!({ "error": { "message": "Invalid or missing Bearer API key", "type": "authentication_error" } }),
                );
            }
        }
    }

    match (&method, path.as_str()) {
        (&Method::GET | &Method::HEAD, "/") | (&Method::GET | &Method::HEAD, "/index.html") => {
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/html; charset=utf-8")
                .body(Full::new(Bytes::from_static(SELF_HOSTED_UI_HTML.as_bytes())).boxed())
                .unwrap()
        }
        (&Method::GET, "/ping") | (&Method::GET, "/health") => json_resp(
            StatusCode::OK,
            json!({
                "status": "ok",
                "service": "pinot-serve",
                "model": st.primary.model_id(),
                "model_kind": st.primary.kind_str(),
                "gpu_backend": st.gpu_backend,
                "firewater_loaded": st.firewater.as_ref().map(|f| f.info.id.clone()),
                "resident_vram_budget_gb": ((st.resident_vram_budget_bytes as f64) / (1024.0 * 1024.0 * 1024.0) * 100.0).round() / 100.0,
                "idle_seconds": st.idle_seconds(),
                "uptime_seconds": st.started_at.elapsed().as_secs(),
            }),
        ),
        (&Method::GET, "/v1/models") => json_resp(
            StatusCode::OK,
            json!({
                "object": "list",
                "data": [{ "id": st.primary.model_id(), "object": "model", "owned_by": "pinot", "kind": st.primary.kind_str() }],
            }),
        ),
        (&Method::GET, "/metrics") => {
            let body = format!(
                "pinot_idle_seconds {}\npinot_requests_total {}\npinot_tokens_generated_total {}\n",
                st.idle_seconds(),
                st.total_requests.load(Ordering::Relaxed),
                st.total_tokens_generated.load(Ordering::Relaxed),
            );
            Response::builder()
                .status(StatusCode::OK)
                .header("content-type", "text/plain; version=0.0.4")
                .body(Full::new(Bytes::from(body)).boxed())
                .unwrap()
        }
        (&Method::POST, "/v1/chat/completions") => {
            st.touch();
            let Ok(body) = read_json_body(req).await else {
                return json_resp(StatusCode::BAD_REQUEST, json!({ "error": "invalid JSON" }));
            };
            if body["stream"].as_bool().unwrap_or(false) {
                handle_chat_sse_stream(&st, &body).await
            } else {
                handle_chat_payload(&st, &body).await
            }
        }
        (&Method::POST, "/v1/firewater/score") | (&Method::POST, "/v1/score") => {
            st.touch();
            let Ok(body) = read_json_body(req).await else {
                return json_resp(StatusCode::BAD_REQUEST, json!({ "error": "invalid JSON" }));
            };
            handle_firewater_payload(&st, &body).await
        }
        _ => json_resp(StatusCode::NOT_FOUND, json!({ "error": "not found" })),
    }
}

async fn handle_firewater_payload(st: &Arc<ServeState>, body: &Value) -> Response<RespBody> {
    let Some(fw) = st.firewater.clone() else {
        return json_resp(
            StatusCode::SERVICE_UNAVAILABLE,
            json!({ "error": "Firewater not loaded (pass --firewater <path>)" }),
        );
    };
    let force_s1 = body["system_one"].as_bool().unwrap_or(false);
    let inner = body.get("request").unwrap_or(body);
    let parsed = match FirewaterRequest::parse_json(&inner.to_string(), force_s1) {
        Ok(r) => r,
        Err(e) => return json_resp(StatusCode::BAD_REQUEST, json!({ "error": e.to_string() })),
    };
    match tokio::task::spawn_blocking(move || fw.evaluate(&parsed).to_json_value()).await {
        Ok(val) => json_resp(StatusCode::OK, val),
        Err(e) => json_resp(
            StatusCode::INTERNAL_SERVER_ERROR,
            json!({ "error": format!("{e}") }),
        ),
    }
}

struct ParsedChatInput {
    system: Option<String>,
    history: Vec<(String, String)>,
    last_user: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
}

fn parse_chat_input(body: &Value) -> Result<ParsedChatInput, &'static str> {
    let mut system = body["system"].as_str().map(String::from);
    let mut history: Vec<(String, String)> = Vec::new();
    let mut last_user = body["prompt"].as_str().unwrap_or("").to_string();

    if let Some(msgs) = body["messages"].as_array() {
        let mut turns: Vec<(String, String)> = Vec::new();
        for m in msgs {
            let role = m["role"].as_str().unwrap_or("user").to_string();
            let content = m["content"].as_str().unwrap_or("").to_string();
            if role == "system" {
                if !content.trim().is_empty() {
                    system = Some(content);
                }
            } else if !content.trim().is_empty() {
                turns.push((role, content));
            }
        }
        if let Some(idx) = turns.iter().rposition(|(r, _)| r == "user") {
            last_user = turns[idx].1.clone();
            history = turns[..idx].to_vec();
        } else if let Some((_, c)) = turns.pop() {
            last_user = c;
            history = turns;
        }
    }

    if last_user.trim().is_empty() {
        return Err("missing prompt or messages");
    }

    let max_tokens = body["max_tokens"].as_u64().unwrap_or(512).clamp(1, 2048) as usize;
    let temperature = body["temperature"].as_f64().unwrap_or(0.0) as f32;
    let top_p = body["top_p"].as_f64().unwrap_or(0.9) as f32;

    Ok(ParsedChatInput {
        system,
        history,
        last_user,
        max_tokens,
        temperature,
        top_p,
    })
}

fn build_chatml_prompt(
    system: Option<&str>,
    history: &[(String, String)],
    last_user: &str,
) -> String {
    let mut s = String::new();
    if let Some(sys) = system {
        if !sys.trim().is_empty() {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
    }
    for (role, content) in history {
        s.push_str("<|im_start|>");
        s.push_str(role);
        s.push('\n');
        s.push_str(content);
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>user\n");
    s.push_str(last_user);
    s.push_str("<|im_end|>\n<|im_start|>assistant\n");
    s
}

async fn handle_chat_sse_stream(st: &Arc<ServeState>, body: &Value) -> Response<RespBody> {
    let input = match parse_chat_input(body) {
        Ok(i) => i,
        Err(msg) => return json_resp(StatusCode::BAD_REQUEST, json!({ "error": msg })),
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<Bytes>();
    let st_bg = st.clone();
    let cmpl_id = format!("chatcmpl-pinot-{}", now_ms());
    let created_s = now_ms() / 1000;
    let model_id = st.primary.model_id().to_string();

    tokio::spawn(async move {
        let send_chunk = |tx: &tokio::sync::mpsc::UnboundedSender<Bytes>, val: Value| -> bool {
            tx.send(Bytes::from(format!("data: {val}\n\n"))).is_ok()
        };
        if !send_chunk(
            &tx,
            json!({
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created_s,
                "model": model_id,
                "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "" }, "finish_reason": Value::Null }],
            }),
        ) {
            return;
        }

        let t0 = Instant::now();
        let max_tokens = input.max_tokens;
        let temperature = input.temperature;
        let top_p = input.top_p;

        match &st_bg.primary {
            LoadedPrimary::Sommelier {
                engine,
                persistent_pool,
                routing_cfg,
                ..
            } => {
                let eng = engine.clone();
                let pool_arc = persistent_pool.clone();
                let rcfg = routing_cfg.clone();
                let full_prompt =
                    build_chatml_prompt(input.system.as_deref(), &input.history, &input.last_user);
                let tx_cb = tx.clone();
                let id_cb = cmpl_id.clone();
                let model_cb = model_id.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let codec = PinotTokenizer::from_data(&eng.somm_file.header.tokenizer);
                    let p_toks = codec.encode(&full_prompt);
                    let p_len = p_toks.len();
                    let mut pg = pool_arc.lock().unwrap();
                    let mut emitted_len = 0usize;
                    let (gen_ids, _text, tel, pre_ms, dec_ms, reason) = eng.generate_streaming_v8(
                        &p_toks,
                        max_tokens,
                        &mut pg,
                        rcfg,
                        temperature,
                        top_p,
                        |prefilling, _, _, partial, _| {
                            if prefilling {
                                return !tx_cb.is_closed();
                            }
                            if partial.len() > emitted_len && partial.is_char_boundary(emitted_len)
                            {
                                let delta = &partial[emitted_len..];
                                emitted_len = partial.len();
                                let chunk = json!({
                                    "id": id_cb,
                                    "object": "chat.completion.chunk",
                                    "created": created_s,
                                    "model": model_cb,
                                    "choices": [{ "index": 0, "delta": { "content": delta }, "finish_reason": Value::Null }],
                                });
                                return tx_cb.send(Bytes::from(format!("data: {chunk}\n\n"))).is_ok();
                            }
                            !tx_cb.is_closed()
                        },
                    )?;
                    Ok::<_, anyhow::Error>((p_len, gen_ids.len(), tel, pre_ms, dec_ms, reason))
                })
                .await;

                if let Ok(Ok((p_len, g_len, tel, pre_ms, dec_ms, reason))) = res {
                    st_bg
                        .total_tokens_generated
                        .fetch_add(g_len as u64, Ordering::Relaxed);
                    let tps = if dec_ms > 0.0 {
                        g_len as f64 / (dec_ms / 1000.0)
                    } else {
                        0.0
                    };
                    let hit_tot = tel.bytes_hit + tel.bytes_miss;
                    let hit_pct = if hit_tot > 0 {
                        tel.bytes_hit as f64 / hit_tot as f64 * 100.0
                    } else {
                        0.0
                    };
                    let _ = send_chunk(
                        &tx,
                        json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created_s,
                            "model": model_id,
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
                            "usage": {
                                "prompt_tokens": p_len,
                                "completion_tokens": g_len,
                                "total_tokens": p_len + g_len,
                                "tok_per_sec": (tps * 10.0).round() / 10.0,
                            },
                            "sommelier": {
                                "prefill_ms": (pre_ms * 10.0).round() / 10.0,
                                "decode_ms": (dec_ms * 10.0).round() / 10.0,
                                "cache_hit_rate_pct": (hit_pct * 10.0).round() / 10.0,
                                "ssd_mb_per_tok": ((tel.ssd_bytes_read as f64 / (1024.0 * 1024.0)) / g_len.max(1) as f64 * 10.0).round() / 10.0,
                            }
                        }),
                    );
                }
            }
            LoadedPrimary::Dense { model } => {
                let m = model.clone();
                let sys = input.system.clone();
                let hist = input.history.clone();
                let up = input.last_user.clone();
                let tx_cb = tx.clone();
                let id_cb = cmpl_id.clone();
                let model_cb = model_id.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let mut sess = PinotSession::new(m, sys, Vec::<ToolSpec>::new());
                    let cfg = GenerationConfig {
                        max_tokens: max_tokens as u32,
                        temperature,
                        top_p,
                        top_k: 40,
                        ..Default::default()
                    };
                    let mut stream = sess.begin_stream_with_history(&hist, &up, cfg)?;
                    let mut emitted_len = 0usize;
                    let mut p_toks;
                    let mut g_toks;
                    let mut reason = "stop".to_string();
                    loop {
                        let step = sess.next_stream_token(&mut stream)?;
                        p_toks = step.prompt_tokens;
                        g_toks = step.tokens_generated;
                        if !step.prefilling
                            && step.text.len() > emitted_len
                            && step.text.is_char_boundary(emitted_len)
                        {
                            let delta = &step.text[emitted_len..];
                            emitted_len = step.text.len();
                            let chunk = json!({
                                "id": id_cb,
                                "object": "chat.completion.chunk",
                                "created": created_s,
                                "model": model_cb,
                                "choices": [{ "index": 0, "delta": { "content": delta }, "finish_reason": Value::Null }],
                            });
                            if tx_cb
                                .send(Bytes::from(format!("data: {chunk}\n\n")))
                                .is_err()
                            {
                                reason = "cancelled".to_string();
                                break;
                            }
                        }
                        if step.done {
                            break;
                        }
                    }
                    Ok::<_, solid_pinot::GenerateError>((p_toks as usize, g_toks as usize, reason))
                })
                .await;

                if let Ok(Ok((p_len, g_len, reason))) = res {
                    st_bg
                        .total_tokens_generated
                        .fetch_add(g_len as u64, Ordering::Relaxed);
                    let tps = g_len as f64 / t0.elapsed().as_secs_f64().max(1e-6);
                    let _ = send_chunk(
                        &tx,
                        json!({
                            "id": cmpl_id,
                            "object": "chat.completion.chunk",
                            "created": created_s,
                            "model": model_id,
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": reason }],
                            "usage": {
                                "prompt_tokens": p_len,
                                "completion_tokens": g_len,
                                "total_tokens": p_len + g_len,
                                "tok_per_sec": (tps * 10.0).round() / 10.0,
                            },
                        }),
                    );
                }
            }
            LoadedPrimary::FirewaterOnly(_) => {}
        }
        let _ = tx.send(Bytes::from_static(b"data: [DONE]\n\n"));
    });

    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/event-stream; charset=utf-8")
        .header("cache-control", "no-cache")
        .header("access-control-allow-origin", "*")
        .body(ChannelBody { rx }.boxed())
        .unwrap()
}

async fn handle_chat_payload(st: &Arc<ServeState>, body: &Value) -> Response<RespBody> {
    let input = match parse_chat_input(body) {
        Ok(i) => i,
        Err(msg) => return json_resp(StatusCode::BAD_REQUEST, json!({ "error": msg })),
    };
    let max_tokens = input.max_tokens;
    let temperature = input.temperature;
    let top_p = input.top_p;
    let t0 = Instant::now();

    let (reply_text, prompt_toks, completion_toks, tok_per_sec, sommelier_meta) = match &st.primary
    {
        LoadedPrimary::Dense { model } => {
            let m = model.clone();
            let sys = input.system.clone();
            let hist = input.history.clone();
            let up = input.last_user.clone();
            match tokio::task::spawn_blocking(move || {
                let mut sess = PinotSession::new(m, sys, Vec::<ToolSpec>::new());
                let cfg = GenerationConfig {
                    max_tokens: max_tokens as u32,
                    temperature,
                    top_p,
                    top_k: 40,
                    ..Default::default()
                };
                let mut stream = sess.begin_stream_with_history(&hist, &up, cfg)?;
                let mut text = String::new();
                let mut p_toks;
                let mut g_toks;
                loop {
                    let step = sess.next_stream_token(&mut stream)?;
                    p_toks = step.prompt_tokens;
                    g_toks = step.tokens_generated;
                    if !step.prefilling {
                        text = step.text;
                    }
                    if step.done {
                        break;
                    }
                }
                Ok::<_, solid_pinot::GenerateError>((text, p_toks, g_toks))
            })
            .await
            {
                Ok(Ok((text, p_toks, g_toks))) => {
                    let secs = t0.elapsed().as_secs_f64().max(1e-6);
                    (
                        text,
                        p_toks as usize,
                        g_toks as usize,
                        g_toks as f64 / secs,
                        Value::Null,
                    )
                }
                Ok(Err(e)) => {
                    return json_resp(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({ "error": format!("{e:?}") }),
                    )
                }
                Err(e) => {
                    return json_resp(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({ "error": format!("{e}") }),
                    )
                }
            }
        }
        LoadedPrimary::Sommelier {
            engine,
            persistent_pool,
            routing_cfg,
            ..
        } => {
            let eng = engine.clone();
            let pool_arc = persistent_pool.clone();
            let rcfg = routing_cfg.clone();
            let full_prompt =
                build_chatml_prompt(input.system.as_deref(), &input.history, &input.last_user);
            match tokio::task::spawn_blocking(move || {
                let codec = PinotTokenizer::from_data(&eng.somm_file.header.tokenizer);
                let p_toks = codec.encode(&full_prompt);
                let p_len = p_toks.len();
                let mut pool_guard = pool_arc.lock().unwrap();
                let (gen_ids, text, tel, pre_ms, dec_ms, _reason) = eng.generate_streaming_v8(
                    &p_toks,
                    max_tokens,
                    &mut pool_guard,
                    rcfg,
                    temperature,
                    top_p,
                    |_, _, _, _, _| true,
                )?;
                let tps = if dec_ms > 0.0 {
                    gen_ids.len() as f64 / (dec_ms / 1000.0)
                } else {
                    0.0
                };
                let hit_tot = tel.bytes_hit + tel.bytes_miss;
                let hit_pct = if hit_tot > 0 {
                    tel.bytes_hit as f64 / hit_tot as f64 * 100.0
                } else {
                    0.0
                };
                let meta = json!({
                    "prefill_ms": (pre_ms * 10.0).round() / 10.0,
                    "decode_ms": (dec_ms * 10.0).round() / 10.0,
                    "cache_hit_rate_pct": (hit_pct * 10.0).round() / 10.0,
                    "ssd_mb_per_tok": ((tel.ssd_bytes_read as f64 / (1024.0 * 1024.0)) / gen_ids.len().max(1) as f64 * 10.0).round() / 10.0,
                });
                Ok::<_, anyhow::Error>((text, p_len, gen_ids.len(), tps, meta))
            })
            .await
            {
                Ok(Ok(t)) => t,
                Ok(Err(e)) => {
                    return json_resp(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({ "error": e.to_string() }),
                    )
                }
                Err(e) => {
                    return json_resp(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        json!({ "error": format!("{e}") }),
                    )
                }
            }
        }
        LoadedPrimary::FirewaterOnly(_) => {
            return json_resp(
                StatusCode::BAD_REQUEST,
                json!({ "error": "Firewater-only node" }),
            );
        }
    };

    st.total_tokens_generated
        .fetch_add(completion_toks as u64, Ordering::Relaxed);

    json_resp(
        StatusCode::OK,
        json!({
            "id": format!("chatcmpl-pinot-{}", now_ms()),
            "object": "chat.completion",
            "model": st.primary.model_id(),
            "backend": st.gpu_backend,
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": reply_text }, "finish_reason": "stop" }],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": completion_toks,
                "total_tokens": prompt_toks + completion_toks,
                "tok_per_sec": (tok_per_sec * 10.0).round() / 10.0,
                "elapsed_ms": (t0.elapsed().as_secs_f64() * 1000.0).round() as u64,
            },
            "sommelier": sommelier_meta,
        }),
    )
}

async fn read_json_body(req: Request<Incoming>) -> Result<Value> {
    let bytes = req.into_body().collect().await?.to_bytes();
    Ok(serde_json::from_slice(&bytes)?)
}

fn json_resp(status: StatusCode, val: Value) -> Response<RespBody> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("access-control-allow-origin", "*")
        .body(Full::new(Bytes::from(val.to_string())).boxed())
        .unwrap()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

struct TokioIoAdapter(tokio::net::TcpStream);
impl hyper::rt::Read for TokioIoAdapter {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        mut buf: hyper::rt::ReadBufCursor<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        let mut rb = tokio::io::ReadBuf::uninit(unsafe { buf.as_mut() });
        match std::pin::Pin::new(&mut self.0).poll_read(cx, &mut rb) {
            std::task::Poll::Ready(Ok(())) => {
                let n = rb.filled().len();
                unsafe { buf.advance(n) };
                std::task::Poll::Ready(Ok(()))
            }
            other => other,
        }
    }
}
impl hyper::rt::Write for TokioIoAdapter {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        std::pin::Pin::new(&mut self.0).poll_write(cx, buf)
    }
    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut self.0).poll_flush(cx)
    }
    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::pin::Pin::new(&mut self.0).poll_shutdown(cx)
    }
}
