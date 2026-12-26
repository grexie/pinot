# Sommelier v9 Research Roadmap (`research/sommelier-v9`)

Sommelier v8 is frozen at `v8.0.0` (`release/v8`) as a stable, open-source self-hosted runtime. All ambitious v9 research runs separately on `research/sommelier-v9`.

---

## Prioritized Research Agenda

| Priority | Status | Research Objective | Concrete Deliverables & Success Criteria |
|---|---|---|---|
| **P0** | **Done** | **End-to-end `PBP4` Metal execution** | Implemented backward-compatible `SOMM01` `ExpertQuantTier::Pbp4` progressive format (`[P2 \| P3 \| P4]`, `4.50 bpp = 0.90× Q4_0`) + 4 native Apple Metal mega-batched mixed-precision kernels (`1tok` & `sgmm8`) with `0.000000` bit-exact CPU parity. See [`docs/SOMMELIER_V9_P0_REPORT.md`](SOMMELIER_V9_P0_REPORT.md). |
| **P0** | **Done** | **Dynamic precision promotion and demotion** | Implemented `Pbp4DynamicCache` (`O(log N)` deterministic `BTreeSet` LRU) + `MetalPbp4SlabManager` live `+1.00 bpp` delta promotion (`P2 → P3 → P4`) and instant zero-I/O demotion (`P4 → P3 → P2`). On Amarone 80B (`F_NOCACHE`, zero offline trace): **`22.738` PPL (`0.9942× Q4`)**, **`KL = 0.0291`**, `9.77 tok/s` live speculative decode (`exact_greedy_parity == true`). |
| **P0** | **Done** | **Context-aware memory budgeting** | Implemented `ContextMemoryBudgeter` + physical tail `MTLBuffer` chunk shedding (`P4 → P3 → P2` on `PBP4`, `Q2 → Q3 → Q4` on legacy v8) and lazy restoration. Eliminated v8's `167.4 MB` long-context swap down to **`0.0 MB`** across all 3 `bench-sustained` workloads (`1,223`-token long context + `rustc` coding + reasoning). |
| **P1** | Next | **Quality-aware precision controller** | Closed-loop online controller promoting high-entropy / low-margin / early-layer tokens to `P2+P3` or `P2+P3+P4` while keeping high-confidence tokens on `P2`/`P3`, targeting `≥ 10.5–11.5 tok/s` speculative decode with `KL(Q4 \|\| v9) ≤ 0.03` automatically across domain shifts. |
| **P1** | Planned | **Progressive BitTorrent distribution** | Separate `PBP4` bit-planes into ordered BitTorrent v2 files (`skeleton + P2` runnable prefix first, `P3` and `P4` delta planes background-streamed) so Amarone boots after `24.6 GiB` and Port 235B boots after `69.5 GiB` instead of `137.0 GiB`. |
| **P1** | Planned | **Longer coding and reasoning evaluations** | Expand beyond v8's 10-problem Rust sanity suite to a **50+ problem multi-language executable coding benchmark** + **structured multi-step math/reasoning evaluation** comparing Q4, v8, and v9 with statistical confidence intervals. |
| **P2** | Planned | **Live Port 235B inference** | Implement `Q3_G64` skeleton compression (`4.81 → 3.43 GiB`), `CacheAwareSpecController` tuned for partial-cache `128E` NVMe regimes (avoiding `B=8` NVMe amplification identified in `training/reports/port_235b_empirical_research.json`), and validate live Port 235B (`Qwen3-235B-A22B`) across 16–128 GiB Apple Silicon & 24 GiB GPU nodes. |
| **P2** | Planned | **Multi-node Pinot execution** | Layer-pipelined and expert-sharded execution across multiple self-hosted nodes (e.g., two 16–64 GiB Mac minis over Thunderbolt / 10GbE) to run Port 235B / Madeira 397B / Sherry 480B resident across LAN peers. |

---

## v9 Empirical Reports Captured

- **v9 P0 End-to-End Report (`PBP4` Metal, Dynamic Promotion/Demotion, Context-Aware Zero-Swap):** [`docs/SOMMELIER_V9_P0_REPORT.md`](SOMMELIER_V9_P0_REPORT.md)
- **Amarone 80B `PBP4` 7-way `eval-tiered` (`F_NOCACHE`, `QD=8`):** [`training/reports/amarone_v9_pbp4_eval.json`](../training/reports/amarone_v9_pbp4_eval.json)
- **Amarone 80B `PBP4` live speculative (`k=7`, exact greedy parity):** [`training/reports/amarone_v9_pbp4_spec_dynamic.json`](../training/reports/amarone_v9_pbp4_spec_dynamic.json)
- **Amarone 80B `PBP4` & v8 P0.3 zero-swap sustained validation:** [`training/reports/amarone_v9_pbp4_sustained_dynamic.json`](../training/reports/amarone_v9_pbp4_sustained_dynamic.json), [`training/reports/amarone_v9_p03_ctx_budget_sustained_v8bottle.json`](../training/reports/amarone_v9_p03_ctx_budget_sustained_v8bottle.json)
- **OLMoE 7B `PBP4` 7-way `eval-tiered`:** [`training/reports/olmoe_v9_pbp4_eval.json`](../training/reports/olmoe_v9_pbp4_eval.json)
- **v9 `PBP4_G64` real-weight benchmark (48 Amarone 80B slabs + real diagonal Hessian):** [`training/reports/sommelier_v9_pbp4_empirical.json`](../training/reports/sommelier_v9_pbp4_empirical.json)
- **Port 235B exact byte budget & `128E` trace-driven hardware scaling study:** [`training/reports/port_235b_empirical_research.json`](../training/reports/port_235b_empirical_research.json)
