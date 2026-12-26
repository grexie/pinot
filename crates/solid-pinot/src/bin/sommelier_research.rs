//! Local Apple Metal Research & Gate-Verification CLI for **Pinot Sommelier v7/v8**.
//!
//! Subcommands:
//! - `capture-calib`: Capture a ~1,200-token 6-domain disjoint calibration trace + per-layer
//!   input-channel diagonal Hessian `E[x_c^2]` (zero overlap with held-out PPL or Rust coding suite).
//! - `repack-tiered` / `repack-3tier`: Trans-quantize a `SOMM01` bottle into 2-tier (`Q4/Q2`) or
//!   Sommelier v8 3-tier (`Q4_0` hot + `Q3_G64` warm + `Q2_G64` cold) with boundary-layer guarding
//!   and Hessian-weighted 2-iteration ALS quantization.
//! - `eval-tiered`: Exact held-out PPL, `KL(P_q4 || P_cand)`, Top-1 agreement, swap delta,
//!   `F_NOCACHE` SSD MB/tok, byte hit rate, GPU stall ms/tok, and live Apple Metal `decode_tok/s`.
//! - `bench-spec`: Live Speculative Sommelier (`k=1..16`) with `QD=6` NVMe, Zero-Overflow
//!   Scratch-Stream Bypass, and compute-overlapped async next-layer prefetch.
//! - `diagnose-quality`: Per-token `ΔNLL` vs `KL`, teacher entropy, held-out tier mass, and
//!   per-layer routing Jaccard cascade vs `Q4_0` teacher.
//! - `bench-code`: 10-problem executable `rustc`-compiled Rust coding accuracy harness comparing
//!   exact pass rate and decode throughput against the `Q4_0` teacher.

use anyhow::{anyhow, bail, Result};
use serde_json::json;
use solid_pinot::{
    repack_sommelier_3tier_precision, repack_sommelier_pbp4, repack_sommelier_tiered_precision,
    CachePartitionStrategy, ExpertKey, PagingPolicy, Pbp4PrecisionMode, PinotBottle, PinotModel,
    PinotTokenizer, SommelierBottleEvalResult, SommelierGpuEngine, SommelierRoutingConfig,
    WorkloadActivationTrace,
};
use std::collections::HashSet;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

/// Disjoint held-out multi-domain evaluation passage (NEVER used in any calibration trace!).
const HELD_OUT_EVAL_TEXT: &str = "\
Distributed consensus protocols such as Raft and Paxos maintain linearizable state machine \
replication across asynchronous networks subject to message reordering, transient partitions, \
and crash-recovery faults. Each replica persists term numbers and log entries to write-ahead \
storage before acknowledging AppendEntries RPCs, ensuring that any committed prefix survives \
quorum intersection across leader elections. In modern NVMe storage engines, bypassing the \
operating system page cache with direct asynchronous reads avoids double buffering and lets \
application-level caches enforce strict per-partition memory isolation under skewed workloads. \
When solving dynamic programming problems over directed acyclic graphs, topological ordering \
guarantees that every predecessor subproblem finishes before relaxing outgoing edges in O(V + E) \
time and O(V) auxiliary space. Meanwhile, garbage collectors with generational write barriers \
track old-to-young references in card tables so minor collections scan only mutated nursery \
roots rather than traversing the entire tenured heap graph during latency-sensitive pauses.";

/// Standard Rust coding generation prompt matching prior Sommelier benchmarks.
const CODING_GEN_PROMPT: &str = "<|im_start|>system\nYou are a concise expert Rust engineer.<|im_end|>\n<|im_start|>user\nWrite a clean Rust function `fn is_prime(n: u64) -> bool` using integer-only arithmetic and include 4 unit assertions in `fn main()`.<|im_end|>\n<|im_start|>assistant\n";

/// Rich ~1,200-token 6-domain completely disjoint calibration corpus (ZERO overlap with the
/// held-out consensus/DP/NVMe/GC eval text or the 10-problem Rust coding benchmark!).
const DISJOINT_CALIB_CORPUS: &str = "\
The Renaissance began in Florence during the fourteenth century as maritime trade enriched \
Italian city-states and patrons funded architecture, sculpture, and classical scholarship. \
Brunelleschi engineered the self-supporting octagonal dome of Santa Maria del Fiore using \
herringbone brickwork and twin concentric shells without wooden centering. Bankers in Venice \
and Genoa standardized double-entry bookkeeping, bills of exchange, and maritime insurance \
contracts that financed voyages across the Mediterranean and later the Atlantic. Printing \
presses with movable metal type dramatically lowered the marginal cost of copying treatises \
on anatomy, astronomy, botany, and vernacular poetry, allowing workshops in Mainz, Basel, \
Antwerp, and Lyon to circulate revised editions within months rather than decades.

In planetary geophysics, oceanic thermohaline circulation transports warm equatorial surface \
waters poleward while dense saline currents sink near Greenland and Antarctica, regulating \
planetary heat budgets across millennia. Stratospheric ozone absorbs ultraviolet radiation \
between 200 and 315 nanometers through the Chapman photochemical cycle, creating a thermal \
inversion above the tropopause that stabilizes vertical mixing. Meanwhile, stellar evolution \
on the main sequence balances inward gravitational pressure against radiative outward flux \
from proton-proton chains in low-mass stars and the carbon-nitrogen-oxygen cycle in hotter \
massive stars. Once core hydrogen depletes, helium ignition via the triple-alpha process \
expands the envelope into a red giant before shedding planetary nebulae or detonating as \
core-collapse supernovae that seed interstellar clouds with iron-peak and r-process nuclei.

In cellular biochemistry, catalytic hydrogenation saturates alkene double bonds on platinum \
or palladium surfaces via syn-addition, whereas enzymatic glycolysis converts six-carbon \
glucose into two three-carbon pyruvate molecules yielding two net ATP and two NADH inside \
the eukaryotic cytosol. Within the mitochondrial matrix, pyruvate dehydrogenase bridges \
glycolysis to the citric acid cycle, whose electron carriers feed Complexes I through IV of \
the inner membrane respiratory chain. The resulting electrochemical proton gradient drives \
rotary ATP synthase subunits through conformational states that phosphorylate ADP. Parallel \
signaling cascades mediated by G-protein-coupled receptors and cyclic AMP modulate glycogen \
phosphorylase activity in hepatocytes and skeletal myocytes within seconds of hormonal cueing.

In macroeconomics and commercial law, central banks manage short-term nominal interest rates \
through open-market operations, standing repo facilities, and reserve remuneration corridors. \
When inflation expectations become unanchored, nominal yield curves steepen as bondholders \
demand higher term premia to compensate for purchasing-power erosion. Under comparative \
advantage, two trading nations both expand their consumption possibility frontiers when each \
specializes in goods with lower domestic opportunity cost, even if one nation holds absolute \
productivity advantages across every sector. Corporate governance frameworks balance board \
oversight, fiduciary duties of care and loyalty, minority shareholder protections, and \
audited quarterly disclosures so external capital markets price idiosyncratic risk transparently.

Consider a Python analytics pipeline for regional hydrologists monitoring alpine snowpack:
```python
import csv, heapq, json
from collections import defaultdict

def summarize_stations(csv_path: str) -> dict:
    buckets = defaultdict(list)
    with open(csv_path, newline='') as fh:
        for row in csv.DictReader(fh):
            if row.get('status') != 'OK':
                continue
            station = row['station_id'].strip()
            swe_mm = float(row['snow_water_equiv_mm'])
            temp_c = float(row['air_temp_c'])
            buckets[station].append((swe_mm, temp_c))
    summary = {}
    for station, samples in buckets.items():
        if not samples:
            continue
        top3 = heapq.nlargest(3, (s[0] for s in samples))
        mean_t = sum(s[1] for s in samples) / len(samples)
        summary[station] = {
            'count': len(samples),
            'peak_swe_mm': round(sum(top3) / len(top3), 2),
            'mean_temp_c': round(mean_t, 2),
        }
    return summary
```
And a companion SQL query joining telemetry readings with watershed elevation bands:
```sql
SELECT w.basin_name,
       COUNT(r.reading_id) AS valid_readings,
       ROUND(AVG(r.snow_water_equiv_mm), 1) AS avg_swe_mm,
       MAX(r.observed_at) AS latest_timestamp
FROM watershed_stations w
JOIN snow_readings r ON r.station_id = w.station_id
WHERE r.quality_flag = 'VERIFIED'
  AND r.observed_at >= CURRENT_DATE - INTERVAL '30 days'
GROUP BY w.basin_name
HAVING COUNT(r.reading_id) >= 24
ORDER BY avg_swe_mm DESC;
```

In pure mathematics, a compact Hausdorff topological space is always normal: any two disjoint \
closed subsets can be separated by disjoint open neighborhoods, which in turn enables Urysohn's \
lemma to construct continuous real-valued separating functions. In linear algebra, the spectral \
theorem guarantees that every finite-dimensional real symmetric matrix admits an orthonormal \
eigenbasis with purely real eigenvalues, allowing quadratic forms to be diagonalized without \
shear distortion. Similarly, the singular value decomposition factors any rectangular matrix \
into orthogonal left and right singular vectors weighted by non-negative singular values, \
providing the optimal Eckart-Young low-rank approximation under both Frobenius and operator norms. \
In probability theory, martingales capture fair sequential games where conditional expectation \
of the next state given the full filtration equals the present value, and Azuma-Hoeffding \
inequalities bound tail deviations exponentially whenever increments remain uniformly bounded.";

fn parse_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn read_macos_swap_used_mb() -> f64 {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "vm.swapusage"]).output() {
            let s = String::from_utf8_lossy(&out.stdout);
            // Example: "total = 2048.00M  used = 123.50M  free = 1924.50M  (encrypted)"
            if let Some(pos) = s.find("used =") {
                let rest = &s[pos + 6..].trim_start();
                let tok = rest.split_whitespace().next().unwrap_or("0M");
                if let Some(num) = tok.strip_suffix('M') {
                    return num.parse::<f64>().unwrap_or(0.0);
                } else if let Some(num) = tok.strip_suffix('G') {
                    return num.parse::<f64>().unwrap_or(0.0) * 1024.0;
                }
            }
        }
    }
    0.0
}

fn parse_partition(spec: &str, n_layers: usize) -> Result<CachePartitionStrategy> {
    match spec {
        "global-lru" => Ok(CachePartitionStrategy::GlobalLru),
        "pinned-hot" => Ok(CachePartitionStrategy::PinnedHotStreaming),
        "per-layer" => Ok(CachePartitionStrategy::PerLayerReserved { n_layers }),
        "adaptive-per-layer" => Ok(CachePartitionStrategy::AdaptivePerLayer { n_layers }),
        "shelf-aware" => Ok(CachePartitionStrategy::ShelfAwareReserved {
            n_layers,
            n_groups: 16,
            active_shelves: 4,
        }),
        other => bail!("unknown --partition '{other}'"),
    }
}

fn parse_routing(spec: &str, top_k: usize) -> Result<SommelierRoutingConfig> {
    match spec {
        "transparent" => Ok(SommelierRoutingConfig::transparent()),
        "sparse-p85" => Ok(SommelierRoutingConfig::native_sparse((top_k / 2).max(2), 0.85)),
        "sparse-p88" => Ok(SommelierRoutingConfig::native_sparse((top_k / 2).max(2), 0.88)),
        "sparse-p90" => Ok(SommelierRoutingConfig::native_sparse((top_k / 2).max(2), 0.90)),
        "sparse-p92" => Ok(SommelierRoutingConfig::native_sparse((top_k / 2).max(2), 0.92)),
        "sparse-p94" => Ok(SommelierRoutingConfig::native_sparse((top_k / 2).max(2), 0.94)),
        other => bail!("unknown --routing '{other}'"),
    }
}

fn parse_policy(spec: &str) -> Result<PagingPolicy> {
    match spec {
        "lru" => Ok(PagingPolicy::Lru),
        "lfu" => Ok(PagingPolicy::Lfu),
        "markov-h1-p4" => Ok(PagingPolicy::MarkovTransition {
            lookahead: 1,
            prefetch_k: 4,
        }),
        "markov-h1-p6" => Ok(PagingPolicy::MarkovTransition {
            lookahead: 1,
            prefetch_k: 6,
        }),
        "markov-h1-p8" => Ok(PagingPolicy::MarkovTransition {
            lookahead: 1,
            prefetch_k: 8,
        }),
        "markov-h2-p4" => Ok(PagingPolicy::MarkovTransition {
            lookahead: 2,
            prefetch_k: 4,
        }),
        other => bail!("unknown --policy '{other}'"),
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1).map(|s| s.as_str()) else {
        bail!("usage: sommelier_research <capture-calib|repack-tiered|repack-3tier|repack-pbp4|eval-tiered|bench-spec|diagnose-quality|bench-code|bench-sustained|bench-pbp4> ...");
    };

    match cmd {
        "repack-tiered" => cmd_repack_tiered(&args[2..]),
        "repack-3tier" => cmd_repack_3tier(&args[2..]),
        "repack-pbp4" => cmd_repack_pbp4(&args[2..]),
        "eval-tiered" => cmd_eval_tiered(&args[2..]),
        "bench-spec" => cmd_bench_spec(&args[2..]),
        "capture-trace" | "capture-calib" => cmd_capture_calib(&args[2..]),
        "diagnose-quality" => cmd_diagnose_quality(&args[2..]),
        "bench-code" => cmd_bench_code(&args[2..]),
        "bench-sustained" => cmd_bench_sustained(&args[2..]),
        "bench-pbp4" => cmd_bench_pbp4(&args[2..]),
        other => bail!("unknown subcommand '{other}'"),
    }
}

fn cmd_repack_tiered(args: &[String]) -> Result<()> {
    let src = PathBuf::from(parse_arg(args, "--src").ok_or_else(|| anyhow!("--src required"))?);
    let dst = PathBuf::from(parse_arg(args, "--dst").ok_or_else(|| anyhow!("--dst required"))?);
    let hot: f64 = parse_arg(args, "--hot")
        .unwrap_or_else(|| "0.25".into())
        .parse()?;
    let mut loaded_traces: Vec<WorkloadActivationTrace> = Vec::new();
    if let Some(tlist) = parse_arg(args, "--traces") {
        for p in tlist.split(',').filter(|s| !s.trim().is_empty()) {
            let txt = std::fs::read_to_string(p.trim())?;
            let tr: WorkloadActivationTrace = serde_json::from_str(&txt)?;
            loaded_traces.push(tr);
        }
    }
    let trace_refs: Vec<&WorkloadActivationTrace> = loaded_traces.iter().collect();
    let (_hdr, rep) = repack_sommelier_tiered_precision(&src, &dst, &trace_refs, hot, 2)?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, serde_json::to_string_pretty(&rep)?)?;
    }
    Ok(())
}

fn cmd_repack_3tier(args: &[String]) -> Result<()> {
    let src = PathBuf::from(parse_arg(args, "--src").ok_or_else(|| anyhow!("--src required"))?);
    let dst = PathBuf::from(parse_arg(args, "--dst").ok_or_else(|| anyhow!("--dst required"))?);
    let hot: f64 = parse_arg(args, "--hot")
        .unwrap_or_else(|| "0.20".into())
        .parse()?;
    let warm: f64 = parse_arg(args, "--warm")
        .unwrap_or_else(|| "0.80".into())
        .parse()?;
    let guard_layers = has_flag(args, "--guard-layers");
    let mut loaded_traces: Vec<WorkloadActivationTrace> = Vec::new();
    if let Some(tlist) = parse_arg(args, "--traces") {
        for p in tlist.split(',').filter(|s| !s.trim().is_empty()) {
            let txt = std::fs::read_to_string(p.trim())?;
            let tr: WorkloadActivationTrace = serde_json::from_str(&txt)?;
            eprintln!(
                "[repack-3tier] loaded train trace {} ({} tokens)",
                p.trim(),
                tr.tokens.len()
            );
            loaded_traces.push(tr);
        }
    }
    let hess: Option<Vec<Vec<f32>>> = if let Some(hp) = parse_arg(args, "--hessian") {
        let txt = std::fs::read_to_string(&hp)?;
        let h: Vec<Vec<f32>> = serde_json::from_str(&txt)?;
        eprintln!("[repack-3tier] loaded Hessian diag {} ({} layers)", hp, h.len());
        Some(h)
    } else {
        None
    };
    let trace_refs: Vec<&WorkloadActivationTrace> = loaded_traces.iter().collect();
    let (_hdr, rep) = repack_sommelier_3tier_precision(
        &src,
        &dst,
        &trace_refs,
        hot,
        warm,
        guard_layers,
        hess.as_deref(),
        2,
    )?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, serde_json::to_string_pretty(&rep)?)?;
    }
    Ok(())
}

fn cmd_repack_pbp4(args: &[String]) -> Result<()> {
    let src = PathBuf::from(parse_arg(args, "--src").ok_or_else(|| anyhow!("--src required"))?);
    let dst = PathBuf::from(parse_arg(args, "--dst").ok_or_else(|| anyhow!("--dst required"))?);
    let gamma_q2: f32 = parse_arg(args, "--gamma-q2")
        .unwrap_or_else(|| "0.90".into())
        .parse()?;
    let gamma_q3: f32 = parse_arg(args, "--gamma-q3")
        .unwrap_or_else(|| "0.99".into())
        .parse()?;
    let level_weights: [f32; 3] = if let Some(ws) = parse_arg(args, "--weights") {
        let parts: Vec<f32> = ws
            .split(',')
            .map(|s| s.trim().parse::<f32>())
            .collect::<std::result::Result<_, _>>()?;
        if parts.len() != 3 {
            bail!("--weights must have 3 comma-separated floats (e.g. 0.45,0.40,0.15)");
        }
        [parts[0], parts[1], parts[2]]
    } else {
        [0.45, 0.40, 0.15]
    };
    let hess: Option<Vec<Vec<f32>>> = if let Some(hp) = parse_arg(args, "--hessian") {
        let txt = std::fs::read_to_string(&hp)?;
        let h: Vec<Vec<f32>> = serde_json::from_str(&txt)?;
        eprintln!("[repack-pbp4] loaded Hessian diag {} ({} layers)", hp, h.len());
        Some(h)
    } else {
        None
    };
    let (_hdr, rep) = repack_sommelier_pbp4(
        &src,
        &dst,
        hess.as_deref(),
        level_weights,
        gamma_q2,
        gamma_q3,
    )?;
    println!("{}", serde_json::to_string_pretty(&rep)?);
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, serde_json::to_string_pretty(&rep)?)?;
    }
    Ok(())
}

fn cmd_eval_tiered(args: &[String]) -> Result<()> {
    let teacher_path =
        PathBuf::from(parse_arg(args, "--teacher").ok_or_else(|| anyhow!("--teacher required"))?);
    let candidates_arg = parse_arg(args, "--candidates").unwrap_or_default();
    let cap: usize = parse_arg(args, "--cap")
        .ok_or_else(|| anyhow!("--cap required"))?
        .parse()?;
    let eval_tokens: usize = parse_arg(args, "--eval-tokens")
        .unwrap_or_else(|| "160".into())
        .parse()?;
    let gen_tokens: usize = parse_arg(args, "--gen-tokens")
        .unwrap_or_else(|| "64".into())
        .parse()?;
    let part_spec = parse_arg(args, "--partition").unwrap_or_else(|| "per-layer".into());
    let routing_spec = parse_arg(args, "--routing").unwrap_or_else(|| "transparent".into());
    let policy_spec = parse_arg(args, "--policy").unwrap_or_else(|| "lru".into());
    let nocache = has_flag(args, "--nocache");
    let swap_start_mb = read_macos_swap_used_mb();

    eprintln!("[eval-tiered] loading teacher Q4_0: {}", teacher_path.display());
    let teacher_eng = SommelierGpuEngine::open(&teacher_path, nocache)?;
    let n_layers = teacher_eng.arch.n_layers;
    let top_k = teacher_eng.arch.top_k;
    let part = parse_partition(&part_spec, n_layers)?;
    let rcfg = parse_routing(&routing_spec, top_k)?;
    let pol = parse_policy(&policy_spec)?;
    let (teacher_res, teacher_lps_opt) = teacher_eng.eval_bottle_quality_and_speed(
        "q4_teacher",
        HELD_OUT_EVAL_TEXT,
        eval_tokens,
        CODING_GEN_PROMPT,
        gen_tokens,
        cap,
        pol.clone(),
        part.clone(),
        SommelierRoutingConfig::transparent(),
        None,
        true,
    )?;
    let teacher_lps = teacher_lps_opt.unwrap();
    eprintln!(
        "[eval-tiered] teacher (transparent Q4): ppl={:.3} hit={:.1}% ssd_dec={:.1}MB/tok stall_dec={:.1}ms/tok dec={:.2}tok/s",
        teacher_res.perplexity,
        teacher_res.decode_byte_hit_rate * 100.0,
        teacher_res.decode_ssd_mb_per_tok,
        teacher_res.decode_gpu_stall_ms_per_tok,
        teacher_res.decode_tok_per_sec,
    );
    drop(teacher_eng);

    let mut results: Vec<SommelierBottleEvalResult> = vec![teacher_res];

    for spec in candidates_arg.split(',').filter(|s| !s.trim().is_empty()) {
        let (label, rhs) = spec
            .split_once('=')
            .ok_or_else(|| anyhow!("candidate must be label=path[@pbp4_mode], got '{spec}'"))?;
        let (path_str, pbp4_mode_opt) = match rhs.trim().rsplit_once('@') {
            Some((p, m)) => (p.trim(), Some(Pbp4PrecisionMode::parse_cli(m.trim())?)),
            None => (rhs.trim(), None),
        };
        eprintln!(
            "[eval-tiered] loading candidate '{label}': {path_str}{}",
            pbp4_mode_opt
                .as_ref()
                .map(|m| format!(" (pbp4={})", m.label()))
                .unwrap_or_default()
        );
        let mut cand_eng = SommelierGpuEngine::open(path_str, nocache)?;
        if let Some(m) = pbp4_mode_opt {
            cand_eng.set_pbp4_mode(m);
        }
        let (cand_res, _) = cand_eng.eval_bottle_quality_and_speed(
            label.trim(),
            HELD_OUT_EVAL_TEXT,
            eval_tokens,
            CODING_GEN_PROMPT,
            gen_tokens,
            cap,
            pol.clone(),
            part.clone(),
            rcfg.clone(),
            Some(&teacher_lps),
            false,
        )?;
        let pbp4_note = cand_res
            .pbp4_eval
            .as_ref()
            .map(|p| {
                format!(
                    " | pbp4[eval]: bpp={:.2} L2/3/4={}/{}/{} prom={}/{} dem={}/{}",
                    p.effective_mean_bpp,
                    p.dispatches_l2,
                    p.dispatches_l3,
                    p.dispatches_l4,
                    p.promotions_l2_to_l3,
                    p.promotions_l3_to_l4,
                    p.demotions_l4_to_l3,
                    p.demotions_l3_to_l2,
                )
            })
            .unwrap_or_default();
        eprintln!(
            "[eval-tiered] {label}: ppl={:.3} ({:.4}x) KL={:.4} top1={:.1}% hit={:.1}% ssd_dec={:.1}MB/tok stall_dec={:.1}ms/tok dec={:.2}tok/s{pbp4_note}",
            cand_res.perplexity,
            cand_res.perplexity / results[0].perplexity.max(1e-6),
            cand_res.mean_kl_vs_q4_teacher,
            cand_res.top1_agreement_vs_q4_teacher * 100.0,
            cand_res.decode_byte_hit_rate * 100.0,
            cand_res.decode_ssd_mb_per_tok,
            cand_res.decode_gpu_stall_ms_per_tok,
            cand_res.decode_tok_per_sec,
        );
        results.push(cand_res);
        drop(cand_eng);
    }

    let swap_end_mb = read_macos_swap_used_mb();
    let report = json!({
        "teacher": teacher_path.display().to_string(),
        "nvme_qd": std::env::var("SOMMELIER_NVME_QD").unwrap_or_else(|_| "6".into()),
        "direct_io_nocache": nocache,
        "cache_capacity_q4_equiv": cap,
        "partition": part_spec,
        "policy": policy_spec,
        "routing": routing_spec,
        "swap_start_mb": swap_start_mb,
        "swap_end_mb": swap_end_mb,
        "swap_delta_mb": (swap_end_mb - swap_start_mb).max(0.0),
        "results": results,
    });
    let pretty = serde_json::to_string_pretty(&report)?;
    println!("{pretty}");
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, &pretty)?;
    }
    Ok(())
}

fn cmd_bench_spec(args: &[String]) -> Result<()> {
    let bottle_path =
        PathBuf::from(parse_arg(args, "--bottle").ok_or_else(|| anyhow!("--bottle required"))?);
    let draft_path =
        PathBuf::from(parse_arg(args, "--draft").ok_or_else(|| anyhow!("--draft required"))?);
    let cap: usize = parse_arg(args, "--cap")
        .ok_or_else(|| anyhow!("--cap required"))?
        .parse()?;
    let k: usize = parse_arg(args, "--k")
        .unwrap_or_else(|| "6".into())
        .parse()?;
    let max_tokens: usize = parse_arg(args, "--max-tokens")
        .unwrap_or_else(|| "64".into())
        .parse()?;
    let part_spec = parse_arg(args, "--partition").unwrap_or_else(|| "per-layer".into());
    let routing_spec = parse_arg(args, "--routing").unwrap_or_else(|| "transparent".into());
    let policy_spec = parse_arg(args, "--policy").unwrap_or_else(|| "lru".into());
    let nocache = has_flag(args, "--nocache");
    let cache_aware = has_flag(args, "--cache-aware");
    let adaptive_k = has_flag(args, "--adaptive-k");
    let swap_start_mb = read_macos_swap_used_mb();

    eprintln!(
        "[bench-spec] bottle={} draft={} cap={} k={} part={} pol={} routing={} nocache={}",
        bottle_path.display(),
        draft_path.display(),
        cap,
        k,
        part_spec,
        policy_spec,
        routing_spec,
        nocache
    );
    let use_gpu_draft = !has_flag(args, "--cpu-draft");
    let (draft_gpu, draft_cpu, draft_id, draft_eos) = {
        let draft_bytes = std::fs::read(&draft_path)?;
        let draft_bottle = PinotBottle::from_bytes(&draft_bytes)?;
        let id = draft_bottle.header.info.id.clone();
        let eos = draft_bottle.header.tokenizer.eos_ids.clone();
        if use_gpu_draft {
            // Quantizing the draft model's 151,936-vocab F16 lm_head to Q4_0 saves ~195 MiB VRAM
            // (eliminating macOS swap!) and ~2x draft bandwidth while target verification keeps
            // 100% exact target greedy parity!
            if let Some(gpu_m) = solid_pinot::gpu_engine::PinotGpuModel::try_from_bottle_with_lm_quant(
                &draft_bottle,
                solid_pinot::LmHeadQuant::Q4_0,
            )? {
                (Some(Arc::new(gpu_m)), None, id, eos)
            } else {
                (None, Some(Arc::new(PinotModel::from_bottle(&draft_bottle)?)), id, eos)
            }
        } else {
            (None, Some(Arc::new(PinotModel::from_bottle(&draft_bottle)?)), id, eos)
        }
    };
    let mut eng = SommelierGpuEngine::open(&bottle_path, nocache)?;
    if let Some(m) = parse_arg(args, "--pbp4-mode") {
        eng.set_pbp4_mode(Pbp4PrecisionMode::parse_cli(&m)?);
    }
    if has_flag(args, "--no-context-budget") {
        eng.set_context_budgeter(false);
    }
    let part = parse_partition(&part_spec, eng.arch.n_layers)?;
    let rcfg = parse_routing(&routing_spec, eng.arch.top_k)?;
    let pol = parse_policy(&policy_spec)?;

    let rep = if let Some(gpu_m) = draft_gpu {
        eng.benchmark_live_speculative_with_gpu_draft(
            gpu_m,
            &draft_id,
            &draft_eos,
            CODING_GEN_PROMPT,
            max_tokens,
            k,
            adaptive_k,
            cache_aware,
            cap,
            pol,
            part,
            None,
            None,
            rcfg,
        )?
    } else {
        eng.benchmark_live_speculative_with_cache_policy(
            draft_cpu.unwrap(),
            CODING_GEN_PROMPT,
            max_tokens,
            k,
            adaptive_k,
            cache_aware,
            cap,
            pol,
            part,
            None,
            None,
            rcfg,
        )?
    };
    let swap_end_mb = read_macos_swap_used_mb();
    let mut val = serde_json::to_value(&rep)?;
    if let Some(obj) = val.as_object_mut() {
        obj.insert("swap_start_mb".into(), json!(swap_start_mb));
        obj.insert("swap_end_mb".into(), json!(swap_end_mb));
        obj.insert("swap_delta_mb".into(), json!((swap_end_mb - swap_start_mb).max(0.0)));
    }
    let pretty = serde_json::to_string_pretty(&val)?;
    println!("{pretty}");
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, &pretty)?;
    }
    Ok(())
}

fn cmd_capture_calib(args: &[String]) -> Result<()> {
    let bottle_path =
        PathBuf::from(parse_arg(args, "--bottle").ok_or_else(|| anyhow!("--bottle required"))?);
    let out_path =
        PathBuf::from(parse_arg(args, "--out").ok_or_else(|| anyhow!("--out required"))?);
    let hess_out = parse_arg(args, "--hessian-out").map(PathBuf::from);
    let cap: usize = parse_arg(args, "--cap")
        .unwrap_or_else(|| "2560".into())
        .parse()?;
    let max_tokens: usize = parse_arg(args, "--max-tokens")
        .unwrap_or_else(|| "1200".into())
        .parse()?;

    let eng = SommelierGpuEngine::open(&bottle_path, false)?;
    eprintln!(
        "[capture-calib] capturing disjoint 6-domain calibration trace + Hessian (up to {} tokens) on {}",
        max_tokens,
        bottle_path.display()
    );
    let (trace, hess) =
        eng.capture_calibration_trace_and_hessian(DISJOINT_CALIB_CORPUS, max_tokens, cap)?;
    std::fs::write(&out_path, serde_json::to_string(&trace)?)?;
    eprintln!(
        "[capture-calib] saved {} token records to {}",
        trace.tokens.len(),
        out_path.display()
    );
    if let Some(hp) = hess_out {
        std::fs::write(&hp, serde_json::to_string(&hess)?)?;
        eprintln!(
            "[capture-calib] saved {}x{} diagonal Hessian to {}",
            hess.len(),
            hess.first().map(|v| v.len()).unwrap_or(0),
            hp.display()
        );
    }
    Ok(())
}

fn log_softmax_f64(logits: &[f32]) -> (Vec<f64>, usize, f64, f64) {
    let mut max_v = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            best_i = i;
        }
    }
    let max64 = max_v as f64;
    let sum_e: f64 = logits.iter().map(|&v| ((v as f64) - max64).exp()).sum();
    let log_z = max64 + sum_e.max(1e-30).ln();
    let mut lp = Vec::with_capacity(logits.len());
    let mut ent = 0.0f64;
    let mut top1_p = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let l = (v as f64) - log_z;
        let p = l.exp();
        if p > 1e-15 {
            ent -= p * l;
        }
        if i == best_i {
            top1_p = p;
        }
        lp.push(l);
    }
    (lp, best_i, ent, top1_p)
}

fn cmd_diagnose_quality(args: &[String]) -> Result<()> {
    let teacher_path =
        PathBuf::from(parse_arg(args, "--teacher").ok_or_else(|| anyhow!("--teacher required"))?);
    let cand_path =
        PathBuf::from(parse_arg(args, "--candidate").ok_or_else(|| anyhow!("--candidate required"))?);
    let cap: usize = parse_arg(args, "--cap")
        .ok_or_else(|| anyhow!("--cap required"))?
        .parse()?;
    let eval_tokens: usize = parse_arg(args, "--eval-tokens")
        .unwrap_or_else(|| "160".into())
        .parse()?;

    let t_eng = SommelierGpuEngine::open(&teacher_path, false)?;
    let n_layers = t_eng.arch.n_layers;
    let tok_codec = PinotTokenizer::from_data(&t_eng.somm_file.header.tokenizer);
    let (toks, t_logits, t_trace) = t_eng.capture_eval_diagnostics(HELD_OUT_EVAL_TEXT, eval_tokens, cap)?;
    drop(t_eng);

    let c_eng = SommelierGpuEngine::open(&cand_path, false)?;
    let (_, c_logits, c_trace) = c_eng.capture_eval_diagnostics(HELD_OUT_EVAL_TEXT, eval_tokens, cap)?;

    let n = t_logits.len();
    let mut per_layer_jaccard = vec![0.0f64; n_layers];
    let mut per_layer_q2_mass = vec![0.0f64; n_layers];
    let mut per_layer_q3_mass = vec![0.0f64; n_layers];
    let mut per_layer_q4_mass = vec![0.0f64; n_layers];

    let mut delta_nlls = Vec::with_capacity(n);
    let mut kls = Vec::with_capacity(n);
    let mut token_rows = Vec::with_capacity(n);
    let mut sum_nll_t = 0.0f64;
    let mut sum_nll_c = 0.0f64;
    let mut sum_ent_t = 0.0f64;
    let mut sum_q2_mass = 0.0f64;
    let mut sum_q3_mass = 0.0f64;
    let mut top1_match = 0usize;

    let mut low_surp_dnll = 0.0f64;
    let mut low_surp_kl = 0.0f64;
    let mut low_surp_n = 0usize;
    let mut high_surp_dnll = 0.0f64;
    let mut high_surp_kl = 0.0f64;
    let mut high_surp_n = 0usize;

    for t in 0..n {
        let target = toks[t + 1] as usize;
        let (lp_t, top1_t, ent_t, top1_p_t) = log_softmax_f64(&t_logits[t]);
        let (lp_c, top1_c, _ent_c, _top1_p_c) = log_softmax_f64(&c_logits[t]);
        let nll_t = -lp_t[target];
        let nll_c = -lp_c[target];
        let dnll = nll_c - nll_t;
        let mut kl = 0.0f64;
        for v in 0..lp_t.len().min(lp_c.len()) {
            let pt = lp_t[v].exp();
            if pt > 1e-12 {
                kl += pt * (lp_t[v] - lp_c[v]);
            }
        }
        kl = kl.max(0.0);
        if top1_t == top1_c {
            top1_match += 1;
        }
        sum_nll_t += nll_t;
        sum_nll_c += nll_c;
        sum_ent_t += ent_t;

        if nll_t >= 3.0 {
            high_surp_dnll += dnll;
            high_surp_kl += kl;
            high_surp_n += 1;
        } else {
            low_surp_dnll += dnll;
            low_surp_kl += kl;
            low_surp_n += 1;
        }

        let mut tok_q2_mass = 0.0f64;
        let mut tok_q3_mass = 0.0f64;
        let mut tok_jacc = 0.0f64;
        for l in 0..n_layers {
            let te: HashSet<u16> = t_trace.tokens[t].layer_experts[l].iter().copied().collect();
            let ce: HashSet<u16> = c_trace.tokens[t].layer_experts[l].iter().copied().collect();
            let inter = te.intersection(&ce).count() as f64;
            let uni = te.union(&ce).count().max(1) as f64;
            let j = inter / uni;
            per_layer_jaccard[l] += j;
            tok_jacc += j;

            let mut w_tot = 0.0f64;
            let mut w_q2 = 0.0f64;
            let mut w_q3 = 0.0f64;
            let mut w_q4 = 0.0f64;
            for (&eid, &wt) in c_trace.tokens[t].layer_experts[l]
                .iter()
                .zip(c_trace.tokens[t].layer_weights[l].iter())
            {
                let wf = wt as f64;
                w_tot += wf;
                let tier = c_eng
                    .somm_file
                    .expert_entry(ExpertKey::new(l, eid as usize))
                    .map(|e| e.quant_tier)
                    .unwrap_or_default();
                if tier.is_q2() {
                    w_q2 += wf;
                } else if tier.is_q3() {
                    w_q3 += wf;
                } else {
                    w_q4 += wf;
                }
            }
            if w_tot > 0.0 {
                per_layer_q2_mass[l] += w_q2 / w_tot;
                per_layer_q3_mass[l] += w_q3 / w_tot;
                per_layer_q4_mass[l] += w_q4 / w_tot;
                tok_q2_mass += w_q2 / w_tot;
                tok_q3_mass += w_q3 / w_tot;
            }
        }
        tok_q2_mass /= n_layers as f64;
        tok_q3_mass /= n_layers as f64;
        tok_jacc /= n_layers as f64;
        sum_q2_mass += tok_q2_mass;
        sum_q3_mass += tok_q3_mass;

        delta_nlls.push(dnll);
        kls.push(kl);
        token_rows.push(json!({
            "pos": t,
            "tok": tok_codec.decode(&[toks[t + 1]], true),
            "nll_q4": (nll_t * 1000.0).round() / 1000.0,
            "nll_cand": (nll_c * 1000.0).round() / 1000.0,
            "delta_nll": (dnll * 1000.0).round() / 1000.0,
            "kl": (kl * 1000.0).round() / 1000.0,
            "ent_q4": (ent_t * 1000.0).round() / 1000.0,
            "p_q4_target": (lp_t[target].exp() * 10000.0).round() / 10000.0,
            "top1_p_q4": (top1_p_t * 10000.0).round() / 10000.0,
            "q2_mass": (tok_q2_mass * 1000.0).round() / 1000.0,
            "q3_mass": (tok_q3_mass * 1000.0).round() / 1000.0,
            "routing_jacc": (tok_jacc * 1000.0).round() / 1000.0,
        }));
    }

    for l in 0..n_layers {
        per_layer_jaccard[l] /= n as f64;
        per_layer_q2_mass[l] /= n as f64;
        per_layer_q3_mass[l] /= n as f64;
        per_layer_q4_mass[l] /= n as f64;
    }

    let mut sorted_dnll = delta_nlls.clone();
    sorted_dnll.sort_by(|a, b| a.total_cmp(b));
    let total_dnll: f64 = delta_nlls.iter().sum();
    let top10_dnll_sum: f64 = sorted_dnll.iter().rev().take(10).sum();
    let top5_dnll_sum: f64 = sorted_dnll.iter().rev().take(5).sum();

    let mut worst_tokens = token_rows.clone();
    worst_tokens.sort_by(|a, b| {
        b["delta_nll"]
            .as_f64()
            .unwrap_or(0.0)
            .total_cmp(&a["delta_nll"].as_f64().unwrap_or(0.0))
    });
    worst_tokens.truncate(15);

    let ppl_t = (sum_nll_t / n as f64).exp();
    let ppl_c = (sum_nll_c / n as f64).exp();
    let mean_kl = kls.iter().sum::<f64>() / n as f64;
    let mean_dnll = total_dnll / n as f64;

    let report = json!({
        "teacher": teacher_path.display().to_string(),
        "candidate": cand_path.display().to_string(),
        "eval_tokens": n,
        "ppl_q4": ppl_t,
        "ppl_cand": ppl_c,
        "rel_ppl": ppl_c / ppl_t,
        "mean_delta_nll": mean_dnll,
        "median_delta_nll": sorted_dnll[n / 2],
        "p90_delta_nll": sorted_dnll[(n * 9) / 10],
        "p95_delta_nll": sorted_dnll[(n * 19) / 20],
        "max_delta_nll": *sorted_dnll.last().unwrap_or(&0.0),
        "top5_tokens_share_of_total_dnll": if total_dnll.abs() > 1e-9 { top5_dnll_sum / total_dnll } else { 0.0 },
        "top10_tokens_share_of_total_dnll": if total_dnll.abs() > 1e-9 { top10_dnll_sum / total_dnll } else { 0.0 },
        "mean_kl": mean_kl,
        "dnll_over_kl_ratio": if mean_kl > 1e-9 { mean_dnll / mean_kl } else { 0.0 },
        "mean_teacher_entropy": sum_ent_t / n as f64,
        "top1_agreement": top1_match as f64 / n as f64,
        "heldout_mean_q2_mass": sum_q2_mass / n as f64,
        "heldout_mean_q3_mass": sum_q3_mass / n as f64,
        "heldout_mean_q4_mass": 1.0 - (sum_q2_mass + sum_q3_mass) / n as f64,
        "mean_layer_routing_jaccard": per_layer_jaccard.iter().sum::<f64>() / n_layers as f64,
        "min_layer_routing_jaccard": per_layer_jaccard.iter().copied().fold(1.0f64, f64::min),
        "low_surprise_nll_lt_3": {
            "count": low_surp_n,
            "mean_dnll": low_surp_dnll / low_surp_n.max(1) as f64,
            "mean_kl": low_surp_kl / low_surp_n.max(1) as f64,
        },
        "high_surprise_nll_ge_3": {
            "count": high_surp_n,
            "mean_dnll": high_surp_dnll / high_surp_n.max(1) as f64,
            "mean_kl": high_surp_kl / high_surp_n.max(1) as f64,
            "share_of_total_dnll": if total_dnll.abs() > 1e-9 { high_surp_dnll / total_dnll } else { 0.0 },
        },
        "per_layer_routing_jaccard": per_layer_jaccard.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
        "per_layer_heldout_q2_mass": per_layer_q2_mass.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
        "per_layer_heldout_q3_mass": per_layer_q3_mass.iter().map(|v| (v * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
        "worst_15_tokens": worst_tokens,
    });
    let pretty = serde_json::to_string_pretty(&report)?;
    println!("{pretty}");
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, &pretty)?;
    }
    Ok(())
}

struct RustCodeTask {
    id: &'static str,
    prompt: &'static str,
    test_main: &'static str,
}

const RUST_CODE_SUITE: &[RustCodeTask] = &[
    RustCodeTask {
        id: "is_prime",
        prompt: "Write ONLY the Rust function `fn is_prime(n: u64) -> bool` using integer-only arithmetic inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert!(!is_prime(0));
    assert!(!is_prime(1));
    assert!(is_prime(2));
    assert!(is_prime(3));
    assert!(!is_prime(4));
    assert!(is_prime(97));
    assert!(!is_prime(99));
    assert!(is_prime(1_000_003));
}
"#,
    },
    RustCodeTask {
        id: "binary_search",
        prompt: "Write ONLY the Rust function `fn binary_search(arr: &[i32], target: i32) -> Option<usize>` implementing binary search on a sorted slice inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(binary_search(&[], 5), None);
    assert_eq!(binary_search(&[1], 1), Some(0));
    assert_eq!(binary_search(&[1], 2), None);
    assert_eq!(binary_search(&[1, 3, 5, 7, 9], 1), Some(0));
    assert_eq!(binary_search(&[1, 3, 5, 7, 9], 7), Some(3));
    assert_eq!(binary_search(&[1, 3, 5, 7, 9], 9), Some(4));
    assert_eq!(binary_search(&[1, 3, 5, 7, 9], 6), None);
}
"#,
    },
    RustCodeTask {
        id: "gcd",
        prompt: "Write ONLY the Rust function `fn gcd(mut a: u64, mut b: u64) -> u64` computing the greatest common divisor using Euclid's algorithm inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(gcd(0, 0), 0);
    assert_eq!(gcd(0, 7), 7);
    assert_eq!(gcd(12, 18), 6);
    assert_eq!(gcd(1071, 462), 21);
    assert_eq!(gcd(17, 31), 1);
}
"#,
    },
    RustCodeTask {
        id: "is_balanced",
        prompt: "Write ONLY the Rust function `fn is_balanced(s: &str) -> bool` that checks if parentheses `()`, brackets `[]`, and braces `{}` in `s` are properly balanced (ignoring non-bracket chars) inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert!(is_balanced(""));
    assert!(is_balanced("()[]{}"));
    assert!(is_balanced("{[a + (b * c)]}"));
    assert!(!is_balanced("(]"));
    assert!(!is_balanced("([)]"));
    assert!(!is_balanced("((("));
    assert!(!is_balanced(")"));
}
"#,
    },
    RustCodeTask {
        id: "rle_encode",
        prompt: "Write ONLY the Rust function `fn rle_encode(s: &str) -> String` performing run-length encoding where each contiguous run of identical chars becomes `<char><count>` (e.g. `\"aaabbc\" -> \"a3b2c1\"`, `\"\" -> \"\"`) inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(rle_encode(""), "");
    assert_eq!(rle_encode("a"), "a1");
    assert_eq!(rle_encode("aaabbc"), "a3b2c1");
    assert_eq!(rle_encode("wwwwaaadexxxxxx"), "w4a3d1e1x6");
}
"#,
    },
    RustCodeTask {
        id: "fib",
        prompt: "Write ONLY the Rust function `fn fib(n: u32) -> u64` computing the n-th Fibonacci number iteratively with `fib(0) == 0` and `fib(1) == 1` inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(fib(0), 0);
    assert_eq!(fib(1), 1);
    assert_eq!(fib(2), 1);
    assert_eq!(fib(10), 55);
    assert_eq!(fib(50), 12586269025);
}
"#,
    },
    RustCodeTask {
        id: "merge_sorted",
        prompt: "Write ONLY the Rust function `fn merge_sorted(a: &[i32], b: &[i32]) -> Vec<i32>` merging two ascending sorted slices into one ascending sorted Vec in O(n+m) time inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(merge_sorted(&[], &[]), vec![]);
    assert_eq!(merge_sorted(&[1, 3, 5], &[]), vec![1, 3, 5]);
    assert_eq!(merge_sorted(&[1, 3, 5], &[2, 4, 6]), vec![1, 2, 3, 4, 5, 6]);
    assert_eq!(merge_sorted(&[-2, 0, 2], &[-1, 0, 3]), vec![-2, -1, 0, 0, 2, 3]);
}
"#,
    },
    RustCodeTask {
        id: "transpose",
        prompt: "Write ONLY the Rust function `fn transpose(m: &[Vec<i32>]) -> Vec<Vec<i32>>` returning the transpose of a rectangular matrix (returning empty Vec if `m` or `m[0]` is empty) inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(transpose(&[]), Vec::<Vec<i32>>::new());
    assert_eq!(transpose(&[vec![1, 2, 3], vec![4, 5, 6]]), vec![vec![1, 4], vec![2, 5], vec![3, 6]]);
    assert_eq!(transpose(&[vec![7]]), vec![vec![7]]);
}
"#,
    },
    RustCodeTask {
        id: "longest_common_prefix",
        prompt: "Write ONLY the Rust function `fn longest_common_prefix(strs: &[&str]) -> String` returning the longest common prefix string among a slice of string slices (or empty String if empty) inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(longest_common_prefix(&[]), "");
    assert_eq!(longest_common_prefix(&["flower", "flow", "flight"]), "fl");
    assert_eq!(longest_common_prefix(&["dog", "racecar", "car"]), "");
    assert_eq!(longest_common_prefix(&["alone"]), "alone");
}
"#,
    },
    RustCodeTask {
        id: "roman_to_int",
        prompt: "Write ONLY the Rust function `fn roman_to_int(s: &str) -> i32` converting a standard Roman numeral string (handling IV, IX, XL, XC, CD, CM) to an integer inside a ```rust code block. Do not write fn main().",
        test_main: r#"
fn main() {
    assert_eq!(roman_to_int("III"), 3);
    assert_eq!(roman_to_int("IV"), 4);
    assert_eq!(roman_to_int("IX"), 9);
    assert_eq!(roman_to_int("LVIII"), 58);
    assert_eq!(roman_to_int("MCMXCIV"), 1994);
}
"#,
    },
];

fn extract_rust_code(text: &str) -> String {
    // Strip optional <think>...</think>
    let body = if let Some(idx) = text.find("</think>") {
        &text[idx + 8..]
    } else {
        text
    };
    if let Some(start) = body.find("```rust") {
        let rest = &body[start + 7..];
        let code = if let Some(end) = rest.find("```") {
            &rest[..end]
        } else {
            rest
        };
        return strip_fn_main(code.trim());
    }
    if let Some(start) = body.find("```") {
        let rest = &body[start + 3..];
        let rest = rest.trim_start_matches(|c: char| c.is_ascii_alphabetic());
        let code = if let Some(end) = rest.find("```") {
            &rest[..end]
        } else {
            rest
        };
        return strip_fn_main(code.trim());
    }
    strip_fn_main(body.trim())
}

fn strip_fn_main(code: &str) -> String {
    if let Some(pos) = code.find("fn main(") {
        code[..pos].trim().to_string()
    } else {
        code.to_string()
    }
}

fn cmd_bench_code(args: &[String]) -> Result<()> {
    let bottle_path =
        PathBuf::from(parse_arg(args, "--bottle").ok_or_else(|| anyhow!("--bottle required"))?);
    let cap: usize = parse_arg(args, "--cap")
        .ok_or_else(|| anyhow!("--cap required"))?
        .parse()?;
    let max_tokens: usize = parse_arg(args, "--max-tokens")
        .unwrap_or_else(|| "220".into())
        .parse()?;
    let routing_spec = parse_arg(args, "--routing").unwrap_or_else(|| "transparent".into());
    let policy_spec = parse_arg(args, "--policy").unwrap_or_else(|| "lru".into());
    let nocache = has_flag(args, "--nocache");
    let swap_start_mb = read_macos_swap_used_mb();

    let mut eng = SommelierGpuEngine::open(&bottle_path, nocache)?;
    if let Some(m) = parse_arg(args, "--pbp4-mode") {
        eng.set_pbp4_mode(Pbp4PrecisionMode::parse_cli(&m)?);
    }
    let ctx_budget_enabled = !has_flag(args, "--no-context-budget");
    eng.set_context_budgeter(ctx_budget_enabled);
    let tok_codec = PinotTokenizer::from_data(&eng.somm_file.header.tokenizer);
    let rcfg = parse_routing(&routing_spec, eng.arch.top_k)?;
    let pol = parse_policy(&policy_spec)?;

    let tmp_dir = std::env::temp_dir().join(format!("somm_rustc_suite_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    let mut passed = 0usize;
    let mut compiled = 0usize;
    let mut total_gen_toks = 0usize;
    let mut total_dec_ms = 0.0f64;
    let mut task_reports = Vec::new();

    for task in RUST_CODE_SUITE {
        let full_prompt = format!(
            "<|im_start|>system\nYou are a concise expert Rust engineer. Respond ONLY with valid Rust code inside a single ```rust code block.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            task.prompt
        );
        let prompt_toks = tok_codec.encode(&full_prompt);
        let t0 = Instant::now();
        let (gen_ids, text, _trace, _tel, _pre_ms, dec_ms) = eng.generate_metal_paged_with_routing(
            &prompt_toks,
            max_tokens,
            task.id,
            pol.clone(),
            cap,
            None,
            None,
            rcfg.clone(),
        )?;
        let wall_s = t0.elapsed().as_secs_f64();
        total_gen_toks += gen_ids.len();
        total_dec_ms += dec_ms;

        let extracted = extract_rust_code(&text);
        let src_path = tmp_dir.join(format!("{}.rs", task.id));
        let bin_path = tmp_dir.join(format!("{}_bin", task.id));
        let full_rs = format!("#![allow(dead_code, unused_variables, unused_mut)]\n{}\n{}\n", extracted, task.test_main);
        std::fs::write(&src_path, &full_rs)?;

        let compile_out = Command::new("rustc")
            .args([
                "--edition=2021",
                src_path.to_str().unwrap(),
                "-o",
                bin_path.to_str().unwrap(),
            ])
            .output()?;
        let ok_compile = compile_out.status.success();
        let mut ok_run = false;
        let mut err_msg = String::new();
        if ok_compile {
            compiled += 1;
            let run_out = Command::new(&bin_path).output()?;
            ok_run = run_out.status.success();
            if ok_run {
                passed += 1;
            } else {
                err_msg = String::from_utf8_lossy(&run_out.stderr)
                    .chars()
                    .take(220)
                    .collect();
            }
        } else {
            err_msg = String::from_utf8_lossy(&compile_out.stderr)
                .chars()
                .take(220)
                .collect();
        }
        eprintln!(
            "[bench-code] {:22} compile={} pass={} toks={} dec={:.2}tok/s wall={:.1}s {}",
            task.id,
            ok_compile,
            ok_run,
            gen_ids.len(),
            gen_ids.len() as f64 / (dec_ms / 1000.0).max(1e-6),
            wall_s,
            if ok_run { "" } else { err_msg.lines().next().unwrap_or("") }
        );
        task_reports.push(json!({
            "id": task.id,
            "compiled": ok_compile,
            "passed": ok_run,
            "generated_tokens": gen_ids.len(),
            "decode_tok_s": gen_ids.len() as f64 / (dec_ms / 1000.0).max(1e-6),
            "error": err_msg,
        }));
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let swap_end_mb = read_macos_swap_used_mb();
    let pass_rate = 100.0 * passed as f64 / RUST_CODE_SUITE.len() as f64;
    let report = json!({
        "bottle": bottle_path.display().to_string(),
        "routing": routing_spec,
        "policy": policy_spec,
        "cache_capacity_q4_equiv": cap,
        "direct_io_nocache": nocache,
        "swap_start_mb": swap_start_mb,
        "swap_end_mb": swap_end_mb,
        "swap_delta_mb": (swap_end_mb - swap_start_mb).max(0.0),
        "tasks_total": RUST_CODE_SUITE.len(),
        "tasks_compiled": compiled,
        "tasks_passed": passed,
        "pass_rate_pct": pass_rate,
        "mean_decode_tok_s": total_gen_toks as f64 / (total_dec_ms / 1000.0).max(1e-6),
        "tasks": task_reports,
    });
    let pretty = serde_json::to_string_pretty(&report)?;
    println!("{pretty}");
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, &pretty)?;
    }
    Ok(())
}

const SUSTAINED_LONG_CONTEXT_PROMPT: &str = "<|im_start|>system
You are an expert distributed systems and ML inference architect. Be precise, structured, and concise.<|im_end|>
<|im_start|>user
Analyze the following self-hosted Sommelier v8 MoE architecture specification and identify the top 3 concrete engineering bottlenecks and mitigations:

SPECIFICATION — PINOT SOMMELIER v8 SELF-HOSTED RUNTIME:
1. Target Hardware Envelope:
   - Consumer Apple Silicon M2 with 16 GiB unified RAM (LPDDR5, ~75 GB/s sustained Metal bandwidth) and internal NVMe SSD (~2.6 GB/s under strict F_NOCACHE direct I/O at QD=8).
   - Host OS + desktop environment occupy ~7.5 GiB active/wired memory, leaving ~7.8 GiB headroom before macOS swaps pages to SSD. Zero additional swap (`swap_delta_mb == 0.0`) is a hard requirement.
2. Model Skeleton & Expert Paging:
   - Pinot Amarone 80B-A3B uses 48 layers (36 GatedDeltaNet linear-attention layers + 12 full GQA layers), 512 routed experts per layer (top-10 active per token), plus 1 always-on shared expert (`d_model=2048, d_ff=512`).
   - Resident skeleton (token embeddings, LM head, norms, DeltaNet weights, GQA weights, shared experts, routers) totals ~2.05 GiB uploaded via streaming tensor-by-tensor `pread` (peak staging buffer 185 MiB).
   - Routed experts total 24,576 slabs. In Q4_0 (`1.875 MiB/slab`), total expert storage is 45.0 GiB. In Sommelier v8 Hessian-weighted asymmetric mixed precision (`20% Hot Q4_0 + 80% Hessian-Q3_G64` at 3.50 bpp, 0% Q2), total expert storage shrinks to 34.19 GiB while held-out PPL stays within 1.0385x of Q4 and KL(Q4 || v8) = 0.0360.
3. GPU Expert Slab Pool & Metal Execution:
   - Bounded persistent slab pool capped at `2560` Q4-equivalent slots (`4.6875 GiB`) using zero-compaction per-tier fixed-slot partitioning (`[Q4, Q3, Q2]` O(1) free lists -> 0 buddy compactions).
   - Zero-copy direct-to-MTLBuffer `pread` eliminates CPU heap staging and memcpy (`sync = 0.0 ms`).
   - Mega-batched multi-expert Metal kernels (`simdgroup_half8x8` FP16 inputs + FP32 accumulation) dispatch all active experts across all pool chunks and precision tiers in <= 4 compute launches per layer.
4. Speculative Decoding & Recurrent Rollback:
   - Co-resident Pinot Riesling 500M draft model with `Q4_0` LM head (`~300 MiB` VRAM, ~8 ms/tok on Metal) proposes `k=7` tokens per cycle (~72% acceptance -> 5.25 tokens/verify).
   - Instead of storing `k` full FP32 DeltaNet recurrent copies (`527.6 MiB`), v8 stores 1 pre-batch snapshot (`75.4 MiB`) + compact `(qkv, b, a)` replay buffers (`8.3 MiB`) = `83.3 MiB` total and replays `accepted + 1` fused DeltaNet steps on partial acceptance (~1 ms total, bit-exact greedy parity).
5. Distribution & Self-Hosted Topology:
   - Grexie AI acts as a lightweight frontend pointing at the user's self-hosted Sentinel instance. Bottles distribute via BitTorrent v2 (`solid-bt2`) seeded from Sentinel on community seed at a 2 Mbps egress cap with zero cloud bandwidth fees.

Question: Given this exact architecture, (a) calculate the exact steady-state NVMe vs GPU time split if 75% of expert bytes hit the 4.69 GiB pool at 10.5 tok/s, (b) identify the 3 highest-leverage bottlenecks when scaling from 80B (1.875 MiB/slab) to Port 235B (94L x 128E, 11.25 MiB/slab), and (c) recommend concrete v9 mitigations.<|im_end|>
<|im_start|>assistant
";

const SUSTAINED_CODING_PROMPT: &str = "<|im_start|>system
You are a concise expert Rust engineer. Respond ONLY with valid, complete Rust code inside a single ```rust code block.<|im_end|>
<|im_start|>user
Implement a generic `LruCache<K, V>` in Rust (standard library only, `K: Eq + std::hash::Hash + Clone`) with:
- `pub fn new(cap: usize) -> Self`
- `pub fn len(&self) -> usize`
- `pub fn get(&mut self, key: &K) -> Option<&V>` (marks key as most-recently-used)
- `pub fn put(&mut self, key: K, val: V)` (inserts or updates, evicting the least-recently-used key when exceeding `cap`; if `cap == 0`, does nothing).
Do not include `fn main()`.<|im_end|>
<|im_start|>assistant
";

const SUSTAINED_CODING_TEST_MAIN: &str = r#"
fn main() {
    let mut c = LruCache::new(2);
    assert_eq!(c.len(), 0);
    c.put("a", 1);
    c.put("b", 2);
    assert_eq!(c.len(), 2);
    assert_eq!(c.get(&"a"), Some(&1)); // "a" is now MRU, "b" is LRU
    c.put("c", 3); // evicts "b"
    assert_eq!(c.get(&"b"), None);
    assert_eq!(c.get(&"a"), Some(&1));
    assert_eq!(c.get(&"c"), Some(&3));
    c.put("a", 10); // update existing key without eviction
    assert_eq!(c.len(), 2);
    assert_eq!(c.get(&"a"), Some(&10));
    c.put("d", 4); // evicts "c"
    assert_eq!(c.get(&"c"), None);
    assert_eq!(c.get(&"d"), Some(&4));
    let mut z: LruCache<i32, i32> = LruCache::new(0);
    z.put(1, 2);
    assert_eq!(z.len(), 0);
    assert_eq!(z.get(&1), None);
}
"#;

const SUSTAINED_REASONING_PROMPT: &str = "<|im_start|>system
You are a quantitative systems analyst. Show concise, step-by-step arithmetic and end with a clear summary of your final numbers.<|im_end|>
<|im_start|>user
Solve this three-part systems sizing problem step by step:
1. A MoE model activates 10 experts per layer across 48 layers. Each expert slab is 1.3125 MiB in Q3_G64. If the GPU slab cache achieves a 78% byte hit rate during single-token decode, how many MiB must be read from NVMe per token?
2. At a sustained F_NOCACHE NVMe bandwidth of 2,600 MiB/s, what is the NVMe I/O time per token in milliseconds? If GPU compute adds 78 ms per token, what is the single-token decode throughput (tok/s)?
3. Now suppose speculative decoding proposes k=7 draft tokens taking 42 ms total, verifies all 8 tokens in 470 ms (including NVMe I/O), and accepts 4.25 draft tokens on average (yielding 5.25 committed tokens per pass). What is the effective throughput in tok/s and speedup over single-token decode?<|im_end|>
<|im_start|>assistant
";

/// Validates sustained multi-workload generation (long context, executable coding, multi-step
/// reasoning) over the everyday persistent `SommelierPersistentSlabPool` + live speculative v8 path!
fn cmd_bench_sustained(args: &[String]) -> Result<()> {
    let bottle_path =
        PathBuf::from(parse_arg(args, "--bottle").ok_or_else(|| anyhow!("--bottle required"))?);
    let draft_path = parse_arg(args, "--draft").map(PathBuf::from);
    let cap: usize = parse_arg(args, "--cap")
        .unwrap_or_else(|| "2560".into())
        .parse()?;
    let k: usize = parse_arg(args, "--k")
        .unwrap_or_else(|| "7".into())
        .parse()?;
    let routing_spec = parse_arg(args, "--routing").unwrap_or_else(|| "sparse-p88".into());
    let nocache = has_flag(args, "--nocache");
    let swap_start_mb = read_macos_swap_used_mb();

    let mut eng = SommelierGpuEngine::open(&bottle_path, nocache)?;
    if let Some(m) = parse_arg(args, "--pbp4-mode") {
        eng.set_pbp4_mode(Pbp4PrecisionMode::parse_cli(&m)?);
    }
    let ctx_budget_enabled = !has_flag(args, "--no-context-budget");
    eng.set_context_budgeter(ctx_budget_enabled);
    let tok_codec = PinotTokenizer::from_data(&eng.somm_file.header.tokenizer);
    let rcfg = parse_routing(&routing_spec, eng.arch.top_k)?;
    let mut persistent = eng.create_persistent_slab_pool(cap, PagingPolicy::Lru);
    let draft_attached = if let Some(dp) = draft_path {
        Some(persistent.attach_draft_bottle(&dp, k)?)
    } else {
        None
    };

    let workloads: Vec<(&str, &str, usize, bool)> = vec![
        ("long_context_analysis", SUSTAINED_LONG_CONTEXT_PROMPT, 224, false),
        ("sustained_rust_lru_coding", SUSTAINED_CODING_PROMPT, 384, true),
        ("multistep_systems_reasoning", SUSTAINED_REASONING_PROMPT, 256, false),
    ];

    let tmp_dir = std::env::temp_dir().join(format!("somm_sustained_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    let mut results = Vec::new();
    let mut total_gen_toks = 0usize;
    let mut total_dec_ms = 0.0f64;

    for (name, prompt, max_toks, run_rustc) in workloads {
        let p_toks = tok_codec.encode(prompt);
        let swap_w0 = read_macos_swap_used_mb();
        let mut streamed_callbacks = 0usize;
        let (gen_ids, text, tel, pre_ms, dec_ms, finish_reason) = eng.generate_streaming_v8(
            &p_toks,
            max_toks,
            &mut persistent,
            rcfg.clone(),
            0.0,
            1.0,
            |prefilling, _, _, _, _| {
                if !prefilling {
                    streamed_callbacks += 1;
                }
                true
            },
        )?;
        let swap_w1 = read_macos_swap_used_mb();
        let tps = gen_ids.len() as f64 / (dec_ms / 1000.0).max(1e-6);
        let hit_tot = tel.bytes_hit + tel.bytes_miss;
        let hit_pct = if hit_tot > 0 {
            100.0 * tel.bytes_hit as f64 / hit_tot as f64
        } else {
            0.0
        };
        let ssd_mb_tok = (tel.ssd_bytes_read as f64 / (1024.0 * 1024.0)) / gen_ids.len().max(1) as f64;
        total_gen_toks += gen_ids.len();
        total_dec_ms += dec_ms;

        let mut rustc_compiled = None;
        let mut rustc_passed = None;
        let mut rustc_err = String::new();
        if run_rustc {
            let extracted = extract_rust_code(&text);
            let src_path = tmp_dir.join("lru_cache.rs");
            let bin_path = tmp_dir.join("lru_cache_bin");
            let full_rs = format!(
                "#![allow(dead_code, unused_variables, unused_mut)]\n{}\n{}\n",
                extracted, SUSTAINED_CODING_TEST_MAIN
            );
            std::fs::write(&src_path, &full_rs)?;
            let cout = Command::new("rustc")
                .args(["--edition=2021", src_path.to_str().unwrap(), "-o", bin_path.to_str().unwrap()])
                .output()?;
            let c_ok = cout.status.success();
            let mut r_ok = false;
            if c_ok {
                let rout = Command::new(&bin_path).output()?;
                r_ok = rout.status.success();
                if !r_ok {
                    rustc_err = String::from_utf8_lossy(&rout.stderr).chars().take(240).collect();
                }
            } else {
                rustc_err = String::from_utf8_lossy(&cout.stderr).chars().take(240).collect();
            }
            rustc_compiled = Some(c_ok);
            rustc_passed = Some(r_ok);
        }

        let ctx_note = tel
            .context_budget
            .as_ref()
            .map(|cb| {
                format!(
                    " ctx_reclaim={:.0}MB",
                    cb.physically_reclaimed_bytes as f64 / (1024.0 * 1024.0)
                )
            })
            .unwrap_or_default();
        let pbp4_note = tel
            .pbp4
            .as_ref()
            .map(|p| {
                format!(
                    " bpp={:.2} prom={}/{} dem={}/{}",
                    p.effective_mean_bpp,
                    p.promotions_l2_to_l3,
                    p.promotions_l3_to_l4,
                    p.demotions_l4_to_l3,
                    p.demotions_l3_to_l2,
                )
            })
            .unwrap_or_default();
        eprintln!(
            "[bench-sustained] {:28} prompt={:>3}t gen={:>3}t pre={:>6.0}ms dec={:>6.0}ms ({:>5.2} tok/s) hit={:>5.1}% ssd={:>5.1}MB/t swap_d={:.1}MB{ctx_note}{pbp4_note} finish={} rustc={:?}/{:?}",
            name,
            p_toks.len(),
            gen_ids.len(),
            pre_ms,
            dec_ms,
            tps,
            hit_pct,
            ssd_mb_tok,
            (swap_w1 - swap_w0).max(0.0),
            finish_reason,
            rustc_compiled,
            rustc_passed
        );
        results.push(json!({
            "workload": name,
            "prompt_tokens": p_toks.len(),
            "generated_tokens": gen_ids.len(),
            "total_context_tokens": p_toks.len() + gen_ids.len(),
            "prefill_ms": pre_ms,
            "decode_ms": dec_ms,
            "decode_tok_s": tps,
            "cache_hit_rate_pct": hit_pct,
            "ssd_mb_per_tok": ssd_mb_tok,
            "streamed_callbacks": streamed_callbacks,
            "finish_reason": finish_reason,
            "swap_delta_mb": (swap_w1 - swap_w0).max(0.0),
            "pbp4": tel.pbp4,
            "context_budget": tel.context_budget,
            "rustc_compiled": rustc_compiled,
            "rustc_passed": rustc_passed,
            "rustc_error": rustc_err,
            "output_preview": text.chars().take(600).collect::<String>(),
        }));
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let swap_end_mb = read_macos_swap_used_mb();
    let report = json!({
        "bottle": bottle_path.display().to_string(),
        "draft_bottle": draft_attached,
        "spec_k": k,
        "metal_v8_active": persistent.is_metal_v8_active(),
        "routing": routing_spec,
        "cache_capacity_q4_equiv": cap,
        "cache_capacity_gb": (cap as f64 * eng.arch.expert_q4_bytes() as f64) / (1024.0 * 1024.0 * 1024.0),
        "direct_io_nocache": nocache,
        "swap_start_mb": swap_start_mb,
        "swap_end_mb": swap_end_mb,
        "swap_delta_mb": (swap_end_mb - swap_start_mb).max(0.0),
        "total_generated_tokens": total_gen_toks,
        "aggregate_decode_tok_s": total_gen_toks as f64 / (total_dec_ms / 1000.0).max(1e-6),
        "workloads": results,
    });
    let pretty = serde_json::to_string_pretty(&report)?;
    println!("{pretty}");
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, &pretty)?;
    }
    Ok(())
}

/// Empirical **Sommelier v9 Progressive Bit-Plane Precision (`PBP4_G64`)** benchmark on real
/// Q4_0 MoE expert weights + real diagonal Hessian `E[x_c^2]`, comparing single-stream progressive
/// `P2 (2.50 bpp) -> P2+P3 (3.50 bpp) -> P2+P3+P4 (4.50 bpp)` against standalone `Q2_G64` / `Q3_G64`!
fn cmd_bench_pbp4(args: &[String]) -> Result<()> {
    use solid_pinot_core::{
        dequantize_pbp4_g64_to_f32, dequantize_q2_g64_to_f32, dequantize_q3_g64_to_f32,
        dequantize_q4_0_to_f32, quantize_f32_to_pbp4_g64_weighted, quantize_f32_to_q2_g64_weighted,
        quantize_f32_to_q3_g64_weighted,
    };

    let bottle_path =
        PathBuf::from(parse_arg(args, "--bottle").ok_or_else(|| anyhow!("--bottle required"))?);
    let hess_path = parse_arg(args, "--hessian").map(PathBuf::from);
    let n_per_layer: usize = parse_arg(args, "--experts-per-layer")
        .unwrap_or_else(|| "8".into())
        .parse()?;

    let sf = solid_pinot::SommelierFile::open(&bottle_path, false)?;
    let arch = sf.header.arch.clone();
    let hess: Option<Vec<Vec<f32>>> = match hess_path {
        Some(p) => Some(serde_json::from_str(&std::fs::read_to_string(p)?)?),
        None => None,
    };

    // Sample representative early / mid / late layers across the model
    let sample_layers: Vec<usize> = [0, 3, arch.n_layers / 4, arch.n_layers / 2, (3 * arch.n_layers) / 4, arch.n_layers - 1]
        .into_iter()
        .filter(|&l| l < arch.n_layers)
        .collect();

    let d = arch.dim;
    let hd = arch.moe_intermediate_size;
    let n_gate = hd * d;
    let gate_q4_bytes = n_gate.div_ceil(32) * 20;
    let down_q4_bytes = n_gate.div_ceil(32) * 20;

    struct Acc {
        hmse: f64,
        hnorm: f64,
        mse: f64,
        w2: f64,
        d2: f64,
        wd: f64,
        n: u64,
    }
    impl Acc {
        fn new() -> Self {
            Self { hmse: 0.0, hnorm: 0.0, mse: 0.0, w2: 0.0, d2: 0.0, wd: 0.0, n: 0 }
        }
        fn add(&mut self, orig: &[f32], deq: &[f32], cols: usize, cw: Option<&[f32]>) {
            for (i, (&w, &hat)) in orig.iter().zip(deq.iter()).enumerate() {
                let wt = cw.map(|c| c[i % cols].max(1e-6) as f64).unwrap_or(1.0);
                let diff = (w - hat) as f64;
                self.hmse += wt * diff * diff;
                self.hnorm += wt * (w as f64) * (w as f64);
                self.mse += diff * diff;
                self.w2 += (w as f64) * (w as f64);
                self.d2 += (hat as f64) * (hat as f64);
                self.wd += (w as f64) * (hat as f64);
                self.n += 1;
            }
        }
        fn summary(&self) -> serde_json::Value {
            let rel_hmse_pct = 100.0 * self.hmse / self.hnorm.max(1e-12);
            let rmse = (self.mse / self.n.max(1) as f64).sqrt();
            let cos = self.wd / (self.w2.sqrt() * self.d2.sqrt()).max(1e-12);
            json!({
                "rel_hessian_mse_pct": (rel_hmse_pct * 1000.0).round() / 1000.0,
                "rmse": (rmse * 1e6).round() / 1e6,
                "cosine": (cos * 100000.0).round() / 100000.0,
            })
        }
    }

    let configs: Vec<(&str, [f32; 3], f32, f32)> = vec![
        ("pbp4_pure_q4_g100", [1.0, 0.0, 0.0], 1.0, 1.0),
        ("pbp4_joint_g100", [0.45, 0.40, 0.15], 1.0, 1.0),
        ("pbp4_joint_shrink_90_96", [0.45, 0.40, 0.15], 0.90, 0.96),
        ("pbp4_joint_shrink_88_95", [0.45, 0.40, 0.15], 0.88, 0.95),
    ];

    let mut acc_q2 = Acc::new();
    let mut acc_q3 = Acc::new();
    let mut acc_pbp: Vec<(Acc, Acc, Acc)> = configs.iter().map(|_| (Acc::new(), Acc::new(), Acc::new())).collect();

    let mut slabs_evaluated = 0usize;
    for &l in &sample_layers {
        let cw_in = hess.as_ref().and_then(|h| h.get(l)).map(|v| v.as_slice());
        let step = (arch.n_experts / n_per_layer.max(1)).max(1);
        for k_i in 0..n_per_layer {
            let e = (k_i * step) % arch.n_experts;
            let slab = sf.read_expert_slab(ExpertKey::new(l, e), false)?;
            let mats = [
                (&slab.data[0..gate_q4_bytes], n_gate, d, cw_in),
                (&slab.data[gate_q4_bytes..2 * gate_q4_bytes], n_gate, d, cw_in),
                (&slab.data[2 * gate_q4_bytes..2 * gate_q4_bytes + down_q4_bytes], n_gate, hd, None),
            ];
            for (raw, n_el, cols, cw) in mats {
                let w = dequantize_q4_0_to_f32(raw, n_el)?;
                let q2 = quantize_f32_to_q2_g64_weighted(&w, cols, cw);
                let d2 = dequantize_q2_g64_to_f32(&q2, n_el)?;
                acc_q2.add(&w, &d2, cols, cw);

                let q3 = quantize_f32_to_q3_g64_weighted(&w, cols, cw);
                let d3 = dequantize_q3_g64_to_f32(&q3, n_el)?;
                acc_q3.add(&w, &d3, cols, cw);

                for (ci, &(_, lw, g2, g3)) in configs.iter().enumerate() {
                    let pl = quantize_f32_to_pbp4_g64_weighted(&w, cols, cw, lw, g2, g3);
                    let p2 = dequantize_pbp4_g64_to_f32(&pl.base_q2, None, None, 2, g2, g3, n_el)?;
                    let p3 = dequantize_pbp4_g64_to_f32(&pl.base_q2, Some(&pl.delta_q3), None, 3, g2, g3, n_el)?;
                    let p4 = dequantize_pbp4_g64_to_f32(&pl.base_q2, Some(&pl.delta_q3), Some(&pl.delta_q4), 4, g2, g3, n_el)?;
                    acc_pbp[ci].0.add(&w, &p2, cols, cw);
                    acc_pbp[ci].1.add(&w, &p3, cols, cw);
                    acc_pbp[ci].2.add(&w, &p4, cols, cw);
                }
            }
            slabs_evaluated += 1;
        }
    }

    let raw_exp_gb = (arch.total_experts() as f64 * arch.expert_q4_bytes() as f64) / (1024.0 * 1024.0 * 1024.0);
    let mut cfg_reports = Vec::new();
    for (ci, &(name, lw, g2, g3)) in configs.iter().enumerate() {
        cfg_reports.push(json!({
            "config": name,
            "level_weights": lw,
            "gamma_q2": g2,
            "gamma_q3": g3,
            "level_2_base_2_50bpp": acc_pbp[ci].0.summary(),
            "level_3_plus1_3_50bpp": acc_pbp[ci].1.summary(),
            "level_4_plus2_4_50bpp": acc_pbp[ci].2.summary(),
        }));
    }

    let report = json!({
        "bottle": bottle_path.display().to_string(),
        "model_id": sf.header.info.id,
        "slabs_evaluated": slabs_evaluated,
        "sample_layers": sample_layers,
        "hessian_weighted": hess.is_some(),
        "storage_comparison_gb": {
            "q4_0_5_00bpp": (raw_exp_gb * 100.0).round() / 100.0,
            "v8_h20_q3_80_mixed": (raw_exp_gb * 0.76 * 100.0).round() / 100.0,
            "v9_pbp4_base_q2_2_50bpp": (raw_exp_gb * 0.50 * 100.0).round() / 100.0,
            "v9_pbp4_plus_q3_3_50bpp": (raw_exp_gb * 0.70 * 100.0).round() / 100.0,
            "v9_pbp4_full_q4_4_50bpp": (raw_exp_gb * 0.90 * 100.0).round() / 100.0,
        },
        "standalone_q2_g64_2_50bpp": acc_q2.summary(),
        "standalone_q3_g64_3_50bpp": acc_q3.summary(),
        "pbp4_variants": cfg_reports,
    });
    let pretty = serde_json::to_string_pretty(&report)?;
    println!("{pretty}");
    if let Some(out_path) = parse_arg(args, "--out") {
        std::fs::write(&out_path, &pretty)?;
    }
    Ok(())
}
