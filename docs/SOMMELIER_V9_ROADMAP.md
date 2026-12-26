# Sommelier v9 Research Roadmap (`research/sommelier-v9`)

Sommelier v8 is frozen at `v8.0.0` (`release/v8`) as a stable, open-source self-hosted runtime. All ambitious v9 research runs separately on `research/sommelier-v9`.

---

## Prioritized Research Agenda

| Priority | Research Objective | Concrete Deliverables & Success Criteria |
|---|---|---|
| **P0** | **End-to-end `PBP4` Metal execution** | Build `SOMM02` / `PBP4_G64` bottle format + native Apple Metal bit-plane kernels executing `P2` (`2.50 bpp`), `P2+P3` (`3.50 bpp`), and `P2+P3+P4` (`4.50 bpp`) directly from separate additive plane buffers with bit-exact parity against CPU dequantization (`solid-pinot-core` already verified `0.9853` cosine at Level 3 and `0.9965` at Level 4 on real Amarone 80B slabs). |
| **P0** | **Dynamic precision promotion and demotion** | Replace offline calibration-trace tiering with live runtime promotion (`Q2 → Q3 → Q4`) by fetching only `+1.00 bpp` delta planes when an expert heats up, and instant zero-I/O demotion (`Q4 → Q3 → Q2`) by dropping refinement planes under memory pressure. |
| **P0** | **Context-aware memory budgeting** | Dynamically shrink the resident expert slab pool as KV cache & DeltaNet session buffers grow past `1K → 4K → 32K` tokens, guaranteeing `swap_delta_mb == 0.0` across long-context multi-turn conversations on 16 GiB Macs. |
| **P1** | **Quality-aware precision controller** | Closed-loop online controller promoting high-entropy / low-margin / early-layer tokens to `P2+P3` or `P2+P3+P4` while keeping high-confidence tokens on `P2`, bounding `KL(Q4 \|\| v9) ≤ 0.03` automatically across domain shifts. |
| **P1** | **Progressive BitTorrent distribution** | Separate `PBP4` bit-planes into ordered BitTorrent v2 files (`skeleton + P2` runnable prefix first, `P3` and `P4` delta planes background-streamed) so Amarone boots after `24.6 GiB` and Port 235B boots after `69.5 GiB` instead of `137.0 GiB`. |
| **P1** | **Longer coding and reasoning evaluations** | Expand beyond v8's 10-problem Rust sanity suite to a **50+ problem multi-language executable coding benchmark** + **structured multi-step math/reasoning evaluation** comparing Q4, v8, and v9 with statistical confidence intervals. |
| **P2** | **Live Port 235B inference** | Implement `Q3_G64` skeleton compression (`4.81 → 3.43 GiB`), `CacheAwareSpecController` tuned for partial-cache `128E` NVMe regimes (avoiding `B=8` NVMe amplification identified in `training/reports/port_235b_empirical_research.json`), and validate live Port 235B (`Qwen3-235B-A22B`) across 16–128 GiB Apple Silicon & 24 GiB GPU nodes. |
| **P2** | **Multi-node Pinot execution** | Layer-pipelined and expert-sharded execution across multiple self-hosted nodes (e.g., two 16–64 GiB Mac minis over Thunderbolt / 10GbE) to run Port 235B / Madeira 397B / Sherry 480B resident across LAN peers. |

---

## Baseline v9 Empirical Anchors Already Captured

- **v9 `PBP4_G64` real-weight benchmark (48 Amarone 80B slabs + real diagonal Hessian):** [`training/reports/sommelier_v9_pbp4_empirical.json`](../training/reports/sommelier_v9_pbp4_empirical.json)
- **Port 235B exact byte budget & `128E` trace-driven hardware scaling study:** [`training/reports/port_235b_empirical_research.json`](../training/reports/port_235b_empirical_research.json)
