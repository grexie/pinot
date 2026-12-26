# Pinot & Sommelier v8 — Open-Source Self-Hosted AI Platform

> **Run 30B–80B sparse Mixture-of-Experts models locally on commodity 16 GiB hardware — zero swap, zero cloud fees, OpenAI-compatible API, and built-in streaming chat UI.**
>
> Website: **[pinot.grexie.com](https://pinot.grexie.com)** · License: **MIT / Apache-2.0**

**Pinot** is a Rust-native local inference engine and **Pinot Sommelier** is its paged Mixture-of-Experts (MoE) runtime. Sommelier v8 (`v8.0.0`, frozen stable release) runs **Pinot Amarone 80B-A3B** (`Qwen3-Next-80B-A3B`, 48 layers × 512 experts, 36 GatedDeltaNet + 12 GQA layers) on a consumer **16 GiB Apple M2** under strict `F_NOCACHE` direct SSD I/O at **`10.69 tok/s`**, **`≤ 4.69 GiB` expert cache**, **`0.0 MB` additional swap**, and **`1.0382×` Q4 perplexity** (`KL = 0.0360`).

---

## Quickstart (5 Minutes)

### 1. Build the Self-Hosted Server
```bash
git clone https://github.com/grexie/pinot.git
cd pinot
cargo build --release -p pinot-serve
```

### 2. Place a Cellar Bottle Locally
Place any dense `.pinot` bottle (`riesling`, `merlot`, `malbec`) in `~/.solid/cellar/` or any paged `SOMM01` Sommelier bottle (`olmoe`, `shiraz`, `amarone`) in `~/.solid/sommelier/`. See [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) for converting Hugging Face MoE checkpoints or distributing Cellar bottles via BitTorrent v2.

### 3. Start Your Self-Hosted Node
```bash
# Automatically resolves ~/.solid/sommelier/amarone_v8_h20_q3_80.pinot,
# attaches ~/.solid/cellar/riesling__2026-q4.pinot as Q4_0-lm-head draft,
# and auto-sizes a zero-swap 4.69 GiB expert pool on 16 GiB Apple Silicon:
./target/release/pinot-serve --model amarone --bind 127.0.0.1:8080
```

Open **`http://127.0.0.1:8080`** for the built-in streaming Web Chat UI, or point any OpenAI-compatible client (Cursor, Open WebUI, Continue, Python/JS OpenAI SDK, or a Grexie AI frontend) at `http://127.0.0.1:8080/v1`:

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "amarone",
    "stream": true,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "Write a lock-free ring buffer in Rust."}]
  }'
```

To expose your instance safely over Tailscale, Cloudflare Tunnel, or LAN, set `--api-key <secret>` (or `PINOT_API_KEY=<secret>`).

---

## Sommelier v8.0.0 Frozen Benchmark Scorecard

Measured on **Apple M2 (16 GiB unified memory, Metal)** under strict **`F_NOCACHE`** direct SSD I/O (`QD=8`), comparing `amarone_v8_h20_q3_80.pinot` (`20% Hot Q4_0 + 80% Hessian-Weighted Q3_G64`, `0% Q2`, `sparse-p88`) against the full `45.0 GiB` `Q4_0` teacher:

| Metric | v8 Gate | Measured (`F_NOCACHE`) | Report |
|---|---|---|---|
| **Amarone held-out PPL** | `≤ 1.05×` Q4 | **`23.745` (`1.0382×` Q4 `22.870`)** | [`amarone_v8_official_eval`](training/reports/amarone_v8_official_eval_h20_q3_p88_cap2560.json) |
| **KL divergence `KL(Q4 \|\| v8)`** | `≤ 0.04` | **`0.0360`** (`0.0245` transparent) | [`amarone_v8_official_eval`](training/reports/amarone_v8_official_eval_h20_q3_p88_cap2560.json) |
| **Live speculative decode (`k=7`)** | `≥ 10.0 tok/s` | **`10.69 tok/s`** (`7.18 tok/s` B=1) | [`amarone_v8_official_spec`](training/reports/amarone_v8_official_spec_h20_q3_p88_cap2560_k7.json) |
| **Expert cache footprint** | `≤ 4.69 GiB` | **`4.686 GiB`** (`cap=2560`, `0` compactions) | [`amarone_v8_official_eval`](training/reports/amarone_v8_official_eval_h20_q3_p88_cap2560.json) |
| **Additional swap** | `0 MB` | **`0.0 MB`** across all 4 official gate runs | All official gate reports |
| **Executable coding (`rustc`, 10 tasks)** | Within `2 pp` of Q4 | **`10/10 (100%)`** vs Q4 **`9/10 (90%)`**\* | [`code_v8`](training/reports/amarone_v8_official_code_v8_h20_q3_p88.json) vs [`code_q4`](training/reports/amarone_v8_official_code_q4_teacher.json) |
| **Speculative parity** | Exact vs target | **`exact_greedy_parity == true`** | [`amarone_v8_official_spec`](training/reports/amarone_v8_official_spec_h20_q3_p88_cap2560_k7.json) |
| **Additional cloud spend** | `$0` | **`$0`** | Local Apple Silicon |

> \* **Honest scope & limitations:**
> 1. Ten executable Rust tasks verify there is no catastrophic coding regression, **not** general superiority over Q4; broader 50+ problem coding & reasoning evaluations are scheduled in v9 (P1).
> 2. Speculative decoding (`10.69 tok/s` on short coding, `8.60 tok/s` sustained over 355-token `LruCache<K, V>` coding) depends on draft acceptance; on lower-agreement long technical prose (`1,224` context tokens) and multi-step math, v8's adaptive auto-bypass sustains **`5.17–5.81 tok/s`**.
> 3. On 16 GiB Macs, `> 1,000`-token contexts add `~125 MiB` of KV buffers; leave `~200 MiB` cache headroom (`cap ≈ 2400`) when running multi-kilotoken contexts to preserve `0.0 MB` swap.

Reproduce all v8 benchmarks locally with [`scripts/bench_sommelier_v8.sh`](scripts/bench_sommelier_v8.sh).

---

## Documentation

- **[docs/SOMMELIER_V8_RELEASE.md](docs/SOMMELIER_V8_RELEASE.md)** — Frozen `v8.0.0` architecture, cross-scale results (`7B → 30B → 80B`), Cellar bottle manifest, and benchmark methodology.
- **[docs/SELF_HOSTING.md](docs/SELF_HOSTING.md)** — Self-hosted deployment guide (Apple Silicon, Linux Vulkan/NVIDIA, OpenAI clients, API keys, `launchd`/`systemd`, and BitTorrent v2 seeding).
- **[docs/SOMMELIER_V9_ROADMAP.md](docs/SOMMELIER_V9_ROADMAP.md)** — Separate v9 research agenda (`research/sommelier-v9` branch): `PBP4_G64` Metal execution, dynamic precision promotion/demotion, context-aware memory budgeting, Port 235B, and multi-node Pinot.

---

## Repository Layout

- `crates/solid-pinot-core` — `Q4_0`, `Q2_G64`, Hessian-weighted `Q3_G64`, and v9 `PBP4_G64` quantization primitives + BPE tokenizer.
- `crates/solid-gpu` — Cross-platform `wgpu` compute (Metal / Vulkan / DX12) + native Apple Metal mega-batched `simdgroup_half8x8` kernels & fused GatedDeltaNet.
- `crates/solid-pinot` — Dense `PINOT01` and paged `SOMM01` **Pinot Sommelier** runtime, `LocalCellar`, `SolidPinotPlugin`, and `sommelier_research` CLI.
- `crates/pinot-serve` — Self-hosted OpenAI-compatible HTTP + SSE streaming server, built-in Web Chat UI, optional Bearer auth, and Prometheus `/metrics`.
- `crates/solid-firewater` — Non-autoregressive JSON routing & classification engine (`output_tokens: 0`).
- `crates/solid-absinthe` — Local image synthesis runtime.
- `scripts/bench_sommelier_v8.sh` — End-to-end reproducible v8 gate verification suite.
- `training/` — Streaming Hugging Face -> `SOMM01` converters, Port 235B scaling analysis, and empirical JSON benchmark reports.

## License

Dual-licensed under **[MIT](LICENSE-MIT)** or **[Apache-2.0](LICENSE-APACHE)** at your option.
