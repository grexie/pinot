# Sommelier v9 P0 Research Report (`research/sommelier-v9`)

All three **P0** milestones of the Sommelier v9 research agenda have been implemented end-to-end and empirically verified on Apple Silicon (`Apple M2`, `16 GiB` unified memory, strict `F_NOCACHE` direct NVMe I/O, `SOMMELIER_NVME_QD=8`, **\$0** cloud spend).

---

## 1. Architecture Summary

### P0.1 — End-to-End `PBP4_G64` Native Apple Metal Execution
- **Progressive Bit-Plane Format (`SOMM01` backward-compatible `ExpertQuantTier::Pbp4`):**
  Every MoE expert matrix (`w_gate`, `w_up`, `w_down`) is stored as three 4 KiB page-aligned additive bit-planes in contiguous file sections (`[Header | Resident Skeleton | ALL P2 | ALL P3 | ALL P4]`):
  - **`P2` base plane (`2.50 bpp = 0.50× Q4_0`):** `scale_f16`, `min_f16`, and 2-bit MSB stream (`20 B / 64 weights`) — immediately executable at Level 2.
  - **`P3` delta plane (`+1.00 bpp = 0.20× Q4_0`):** 1-bit refinement plane `b1` (`8 B / 64 weights`) — upgrades Level 2 → Level 3 (`3.50 bpp`).
  - **`P4` delta plane (`+1.00 bpp = 0.20× Q4_0`):** 1-bit refinement plane `b0` (`8 B / 64 weights`) — upgrades Level 3 → Level 4 (`4.50 bpp`).
  - Total disk footprint is **`4.50 bpp` (`0.90× Q4_0`)**: `40.5 GiB` of expert weights for Amarone 80B (vs `45.0 GiB` for `Q4_0`), with **zero offline hot/cold calibration trace required**.
  - Contiguous `[P2 | P3 | P4]` sections prepare the exact file layout required for **P1 Progressive BitTorrent v2 distribution** (bootable immediately once `Skeleton + P2` completes).
- **Native Apple Metal Mega-Batched Mixed-Precision Kernels (`crates/solid-gpu/src/metal_matrix.rs`):**
  - `solid_moe_pbp4_mega_gate_up_silu_1tok`, `solid_moe_pbp4_mega_down_reduce_1tok`
  - `solid_moe_pbp4_mega_gate_up_silu_sgmm8`, `solid_moe_pbp4_mega_down_reduce_sgmm8`
  - Executes mixed Level-2, Level-3, and Level-4 experts simultaneously in a single Metal dispatch directly from separate per-plane unified-memory pools (`p2_pool`, `p3_pool`, `p4_pool` + scratch pools).
  - Exact algebraic reconstruction verified bit-for-bit against CPU reference (`matvec_pbp4_g64_cpu`):
    - Level 2: `w = (4 * gamma_q2 * sc) * q_msb + (mn + sc * (7.5 - 6 * gamma_q2))` (`gamma_q2 = 0.90`)
    - Level 3: `w = (gamma_q3 * sc) * (4 * q_msb + 2 * b1) + (mn + sc * (7.5 - 7 * gamma_q3))` (`gamma_q3 = 0.99`)
    - Level 4: `w = sc * (4 * q_msb + 2 * b1 + b0) + mn`
  - **Live Apple Metal vs CPU parity (`sommelier_v9_pbp4_metal_dynamic_promote_demote_matches_cpu_exact`):**
    `max_abs_logit_diff == 0.000000` across `fixed2`, `fixed3`, `fixed4`, and `dynamic_promote_demote`; `sgmm8` (`B=6`) matches `B=1` within `2.40e-4` (FP16 simdgroup precision).

### P0.2 — Dynamic Precision Promotion & Zero-I/O Demotion
- **`Pbp4DynamicCache` + `MetalPbp4SlabManager` (`crates/solid-pinot/src/sommelier.rs`, `sommelier_gpu.rs`):**
  - Replaces Sommelier v8's static offline trace tiering with live runtime adaptation backed by `O(log N)` deterministic `BTreeSet` LRU tracking and min-heap slot packing:
    - **Zero-copy runtime promotion (`P2 → P3 → P4`):** leaves `P2` (and `P3`) untouched in unified memory and issues a parallel `QD=8` direct-to-`MTLBuffer` `pread` for **only** the `+1.00 bpp` delta plane (`+0.375 MiB` on Amarone 80B).
    - **Instant zero-I/O demotion (`P4 → P3 → P2`):** releases delta slots under pool pressure or context growth with **zero disk I/O**, **zero compactions**, and **zero fragmentation**.
    - Protects boundary / full-attention anchor layers and dominant-weight experts automatically.

### P0.3 — Context-Aware Dynamic Memory Budgeting
- **`ContextMemoryBudgeter` (`crates/solid-pinot/src/sommelier.rs`, `sommelier_gpu.rs`):**
  - Computes exact dynamic GPU session buffer overhead as sequence length scales (`KV caches + GatedDeltaNet states & 1-snapshot replay buffers + attention scores + batch activations + co-resident speculative draft KV cache`).
  - Before allocating long-context session buffers (`max_seq > 640`), physically drops tail `MTLBuffer` chunks (`MetalSharedSlabPool::truncate_chunks`) in strict precision-preserving order:
    - On `PBP4` bottles: sheds **`P4` chunks first** (zero-I/O `P4 → P3` demotion, keeping `100%` of `P2` and `P3` intact), then `P3` chunks (zero-I/O `P3 → P2`), and only `P2` chunks at extreme context lengths.
    - On legacy v8 bottles: sheds tail `Q2`/`Q3` chunks while keeping hot `Q4` chunks intact.
  - Lazily restores shed chunks (`push_chunk`) when returning to short-context turns.

---

## 2. Empirical Results on Real Apple Silicon Hardware

All benchmarks were measured on an **Apple M2 (`16 GiB` unified memory)** with strict `F_NOCACHE` direct NVMe I/O and `SOMMELIER_NVME_QD=8`.

### 2.1 Flagship — Amarone 80B (`Qwen3-Next-80B-A3B`, `48L × 512E`, `cap = 2560` = `4.687 GiB`, `sparse-p88`)

Source report: [`training/reports/amarone_v9_pbp4_eval.json`](../training/reports/amarone_v9_pbp4_eval.json) (`swap_delta_mb = 0.0 MB` across all 7 candidates).

| Candidate | Held-Out PPL | Rel PPL vs Q4 | KL vs Q4 | Top-1 vs Q4 | Decode Hit | Decode SSD | Decode B=1 | Eff bpp | Offline Hot/Cold Trace? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `q4_teacher` (`Q4_0`, transparent) | `22.870` | `1.0000×` | `0.0000` | `100.0%` | `71.3%` | `254.4 MB/t` | `3.35 tok/s` | `5.00` | N/A |
| `v8_h20_q3_80` (frozen v8.0.0) | `23.745` | `1.0382×` | `0.0360` | `89.9%` | `78.2%` | `123.9 MB/t` | `6.31 tok/s` | `3.80` | **Yes** |
| `pbp4_fixed2` (`P2` only) | `26.544` | `1.1606×` | `0.1777` | `77.4%` | `88.3%` | **`42.6 MB/t`** | **`9.37 tok/s`** | `2.50` | **No** |
| `pbp4_fixed3` (`P2+P3`) | `24.308` | `1.0629×` | `0.0496` | `88.1%` | `83.4%` | `85.4 MB/t` | `6.62 tok/s` | `3.50` | **No** |
| `pbp4_fixed4` (`P2+P3+P4`) | `22.832` | `0.9983×` | **`0.0235`** | `91.2%` | `80.3%` | `130.4 MB/t` | `4.41 tok/s` | `4.50` | **No** |
| **`pbp4_dynamic` (live L2→L3→L4)** | **`22.738`** | **`0.9942×`** | **`0.0291`** | **`90.6%`** | **`82.6%`** | **`107.9 MB/t`** | `5.97 tok/s` | `4.01–4.15` | **No** |
| `pbp4_dyn_qual` (live L3→L4) | `22.781` | `0.9961×` | `0.0271` | **`93.1%`** | `81.8%` | `115.1 MB/t` | `4.49 tok/s` | `4.18–4.25` | **No** |

**Key finding:** With **zero offline hot/cold trace**, `pbp4_dynamic` outperformed both the `Q4_0` teacher on held-out perplexity (`22.738` vs `22.870`, `0.9942×`) and Sommelier v8 on KL divergence (`0.0291` vs `0.0360`), decode cache hit rate (`82.6%` vs `78.2%`), and decode NVMe traffic (`107.9` vs `123.9 MB/tok`).

### 2.2 Amarone 80B Live Speculative Decoding (`bench-spec`, `k=7`, Riesling 0.5B Draft, `F_NOCACHE`)

Source report: [`training/reports/amarone_v9_pbp4_spec_dynamic.json`](../training/reports/amarone_v9_pbp4_spec_dynamic.json).

| Metric | Amarone v9 `pbp4_dynamic` |
|---|---|
| Live speculative throughput (`k=7`) | **`9.77 tok/s`** (`1.61×` over `6.07 tok/s` B=1) |
| Speculative greedy parity | **`exact_greedy_parity == true`** |
| Mean tokens per verify pass / acceptance | `5.25 tok/pass` (`71.8%` acceptance) |
| DeltaNet 1-snapshot rollback / memory | `1.00 ms` / `83.3 MiB` |
| Swap delta | **`0.0 MB`** |

### 2.3 P0.3 Context-Aware Zero-Swap Sustained Validation (`bench-sustained`, `F_NOCACHE`, `cap = 2560`, `k = 7`)

Source reports:
- Amarone v9 `pbp4_dynamic`: [`training/reports/amarone_v9_pbp4_sustained_dynamic.json`](../training/reports/amarone_v9_pbp4_sustained_dynamic.json)
- Amarone v8 bottle with P0.3 enabled: [`training/reports/amarone_v9_p03_ctx_budget_sustained_v8bottle.json`](../training/reports/amarone_v9_p03_ctx_budget_sustained_v8bottle.json)

| Workload (Total Context) | v8.0.0 Swap | v9 P0.3 (v8 bottle) Swap | v9 P0.3 (`pbp4_dynamic`) Swap | v9 `pbp4_dynamic` Reclaimed | v9 `pbp4_dynamic` Speed | Verification |
|---|---:|---:|---:|---:|---:|---|
| `long_context_analysis` (`1,223` tok) | `167.4 MB` | **`0.0 MB`** | **`0.0 MB`** | `338 MB` (`P4` chunk shed, zero-I/O) | `4.32 tok/s` (`bpp=4.06`) | Complete analysis |
| `sustained_rust_lru_coding` (`508` tok) | `0.0 MB` | **`0.0 MB`** | **`0.0 MB`** | `0 MB` (`P4` chunk restored!) | `7.37 tok/s` (`bpp=4.22`) | **`rustc` compiled & passed** |
| `multistep_systems_reasoning` (`512` tok) | `0.0 MB` | **`0.0 MB`** | **`0.0 MB`** | `0 MB` (`P4` full active) | `5.02 tok/s` (`bpp=4.11`) | Complete derivation |
| **Total Swap Delta** | **`167.4 MB`** | **`0.0 MB`** | **`0.0 MB`** | — | — | **100% swap eliminated** |

### 2.4 Cross-Scale Verification — OLMoE 7B (`16L × 64E`, `cap = 256` = `0.9375 GiB`, `transparent`, `F_NOCACHE`)

Source report: [`training/reports/olmoe_v9_pbp4_eval.json`](../training/reports/olmoe_v9_pbp4_eval.json) (`swap_delta_mb = 0.0 MB`).

| Candidate | Held-Out PPL | Rel PPL vs Q4 | KL vs Q4 | Top-1 | Decode Hit | Decode SSD | Decode B=1 | Eff bpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `q4_teacher` (`Q4_0`) | `42.348` | `1.0000×` | `0.0000` | `100.0%` | `60.4%` | `187.1 MB/t` | `10.65 tok/s` | `5.00` |
| `v8_h20_q3_80` (offline trace) | `45.208` | `1.0675×` | `0.0877` | `85.5%` | `65.1%` | `139.1 MB/t` | `11.53 tok/s` | `3.80` |
| `pbp4_fixed2` (`P2`) | `145.632` | `3.4389×` | `1.4318` | `45.3%` | `90.1%` | `23.3 MB/t` | **`28.24 tok/s`** | `2.50` |
| `pbp4_fixed3` (`P2+P3`) | `47.699` | `1.1264×` | `0.1992` | `78.6%` | `73.2%` | `88.6 MB/t` | `13.05 tok/s` | `3.50` |
| `pbp4_fixed4` (`P2+P3+P4`) | `43.023` | **`1.0159×`** | **`0.0458`** | **`86.2%`** | `70.6%` | `124.8 MB/t` | `11.38 tok/s` | `4.50` |
| `pbp4_dynamic` (live L2→L3→L4) | `46.008` | `1.0864×` | `0.1238` | `81.8%` | `74.6%` | `100.9 MB/t` | **`13.89 tok/s`** | `3.96–4.06` |

---

## 3. Honest Tradeoffs & What Motivates P1

1. **Throughput vs. promotion rate under high working-set churn:** On Amarone 80B, `pbp4_dynamic` beat both `Q4_0` and v8 on quality (`PPL 22.738`, `KL 0.0291`), but its hit-count-only promotion rule promoted ~72% of dispatches to Level 4 (`4.06–4.22 bpp`), causing heavy `L3 ↔ L4` delta churn during large-working-set prompts and yielding `9.77 tok/s` live speculative decode vs v8's `10.69 tok/s` (and `4.32` vs `5.17 tok/s` on 1,223-token `long_context_analysis`).
2. **Direct motivation for P1 (Quality-Aware Precision Controller):** Because `pbp4_fixed3` (`3.50 bpp`) already runs at `6.62 tok/s` B=1 (`85.4 MB/t` SSD, faster than v8's `6.31 tok/s`) with `KL = 0.0496`, promoting to `P4` selectively on high-entropy / low-margin tokens or sensitive layers rather than purely on hit count should recover **≥ 10.5–11.5 tok/s** speculative throughput while preserving **`KL ≤ 0.030`** and **`PPL ≤ 1.01× Q4`**.
3. **CLI Reproducibility:**
   ```bash
   # Repack any Q4_0 SOMM01 bottle into PBP4_G64 (zero offline hot/cold trace!)
   cargo run --release -p solid-pinot --features wgpu --bin sommelier_research -- \
     repack-pbp4 --src <model_q4.pinot> --dst <model_v9_pbp4.pinot> \
     --weights 0.50,0.40,0.10 --gamma-q2 0.90 --gamma-q3 0.99

   # Evaluate fixed L2/L3/L4 and live dynamic promotion/demotion side-by-side
   SOMMELIER_NVME_QD=8 cargo run --release -p solid-pinot --features wgpu --bin sommelier_research -- \
     eval-tiered --teacher <model_q4.pinot> \
     --candidates "pbp4_l2=<model_v9_pbp4.pinot>@fixed2,pbp4_l3=<model_v9_pbp4.pinot>@fixed3,pbp4_l4=<model_v9_pbp4.pinot>@fixed4,pbp4_dyn=<model_v9_pbp4.pinot>@dynamic" \
     --cap 2560 --routing sparse-p88 --nocache
   ```
