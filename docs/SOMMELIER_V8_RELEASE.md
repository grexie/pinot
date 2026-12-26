# Sommelier v8.0.0 — Frozen Release Notes & Technical Summary

**Release status:** Frozen stable release (`tag: v8.0.0`, branch: `release/v8`). All subsequent precision, dynamic cache, and Port 235B research is conducted separately on `research/sommelier-v9`.

---

## 1. What Changed in Sommelier v8

Sommelier v7 proved that bounded-VRAM paged MoE inference could cut SSD traffic by 2.5×–3.0× using asymmetric `Q4_0 / Q2_G64` tiers, but revealed an important quality anomaly: while KL divergence improved with scale, relative perplexity worsened at 80B (`1.151×` Q4) because rare technical tokens hitting cold `Q2` experts caused `86.1%` of `ΔNLL`.

Sommelier v8 makes **quality recovery + zero-swap live throughput** its primary objective:

1. **Hessian-Weighted 3-Bit `Q3_G64` (`3.50 bpp`, `0.70×` `Q4_0`) & Zero-`Q2` Policy:**
   - Replaces cold 2-bit experts with bit-plane-separable `Q3_G64` quantized via 2-iteration diagonal-Hessian-weighted alternating least squares (`E[x_c^2]` captured on a disjoint 6-domain 1,183-token calibration corpus).
   - `20% Hot Q4_0 + 80% Hessian Q3_G64 + 0% Q2` outperforms every 3-tier `Q4/Q3/Q2` mix on **both** quality and speed by eliminating 2-bit outlier spikes and avoiding 3-way cache fragmentation.
2. **Apple Metal Mega-Batched MoE + `simdgroup_half8x8`:**
   - Executes all active experts across all slab chunks and precision tiers in `≤ 4` compute launches per layer using FP16 matrix inputs with exact FP32 accumulation (zero parity drift).
   - Fuses multi-token GatedDeltaNet convolutions and recurrent steps into 2 launches per layer.
3. **Zero-Compaction Tier-Partitioned Pool + Zero-Copy Direct `pread`:**
   - Fixed-slot per-tier O(1) free lists eliminate all chunk buddy compactions (`0` compactions, `sync = 0.0 ms`).
   - Direct-to-`MTLBuffer` `pread` (`QD=8`) removes `~750 MB` of CPU heap staging per verify pass.
4. **Zero-Swap Memory Engineering (`-2.30 GiB` peak reduction):**
   - Streaming tensor-by-tensor skeleton upload removes the `2.05 GiB` duplicate CPU staging blob (`-1.86 GiB` peak startup RAM).
   - 1-snapshot + compact `(qkv, b, a)` GPU replay reduces GatedDeltaNet speculative checkpoint memory `6.3×` (`527.6 MiB → 83.3 MiB`, `0.84 ms` rollback, exact greedy parity).
   - Co-resident `Pinot Riesling 500M` draft model uses `LmHeadQuant::Q4_0` (`~300 MiB` VRAM, `-195 MiB` vs FP16 head).
5. **Adaptive Speculative Auto-Bypass:**
   - Sustains `k=7` (`8.60–10.69 tok/s`) on high-agreement code/structured output and automatically falls back to direct `B=1` on low-agreement prose/reasoning (`+24.9%` to `+52.1%` over fixed `k=7`).

---

## 2. Cross-Scale Empirical Results (Apple M2 16 GiB, `F_NOCACHE`, `QD=8`)

| Scale | v8 Release Bottle | Size (GiB) | v7 KL (`Q4/Q2`) | **v8 KL (`Q4/Q3`)** | v7 Top-1 | **v8 Top-1** | **v8 PPL Ratio** | **Swap Delta** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **OLMoE 7B** (`16L×64E`) | `olmoe_v8_h20_q3_80.pinot` | `3.14` | `0.2075` | **`0.0877`** (`-57.7%`) | `74.0%` | **`85.5%`** | `1.0675×` | **`0.0 MB`** |
| **Shiraz 30B** (`48L×128E`) | `shiraz_v8_h20_q3_80.pinot` | `13.79` | `0.1822` | **`0.1026`** (`-43.7%`) | `81.9%` | **`86.8%`** | `1.0612×` | **`0.0 MB`** |
| **Amarone 80B** (trans) | `amarone_v8_h20_q3_80.pinot` | `35.77` | `0.0965` | **`0.0245`** (`-74.6%`) | `81.1%` | **`93.1%`** | **`1.0382×`** | **`0.0 MB`** |
| **Amarone 80B** (`sparse-p88`) | `amarone_v8_h20_q3_80.pinot` | `35.77` | `0.1123` | **`0.0360`** (`-67.9%`) | `79.9%` | **`89.9%`** | **`1.0382×`** | **`0.0 MB`** |

All raw JSON reports and header SHA-256 checksums are recorded in [`training/reports/sommelier_v8_cellar_manifest.json`](../training/reports/sommelier_v8_cellar_manifest.json).

---

## 3. Honest Limitations of v8.0.0

- **Coding benchmark sample size:** `amarone_v8_h20_q3_80` + `sparse-p88` passed `10/10` (`100%`) of our `rustc`-compiled Rust problems vs `9/10` (`90%`) for Q4 teacher, plus a standalone 355-token generic `LruCache<K, V>` test. While encouraging, **10 tasks are insufficient to claim general superiority over Q4**; treat this strictly as regression verification until broader v9 evaluations land.
- **Draft-model sensitivity:** Riesling 500M achieves `~72%` acceptance on Rust code (`10.69 tok/s` burst / `8.60 tok/s` sustained) but lower acceptance on long prose and multi-step math (`5.17–5.81 tok/s` with adaptive bypass).
- **Fixed pool budget across context lengths:** On 16 GiB unified memory, `cap=2560` (`4.69 GiB`) yields `0.0 MB` swap at standard prompt lengths, but a `1,000`-token prompt (`1,224` total tokens) added `~125 MiB` of KV buffers and `167 MB` swap. Context-aware dynamic pool sizing is a **P0** item in v9.
- **Static offline precision assignment:** v8 assigns `Q4` vs `Q3` at repack time from a disjoint calibration trace. Live runtime precision promotion/demotion via `PBP4_G64` is **P0** in v9.

---

## 4. Reproducing All v8 Benchmarks

```bash
./scripts/bench_sommelier_v8.sh
```

Environment overrides: `SOMMELIER_DIR`, `SOLID_CELLAR_DIR`, `SOMMELIER_CAP` (default `2560`), `SOMMELIER_SPEC_K` (default `7`), `SOMMELIER_ROUTING` (default `sparse-p88`).
