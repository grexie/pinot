# Self-Hosting Pinot & Sommelier v8

This guide covers running **Pinot** and **Sommelier v8** on your own machine (Apple Silicon Mac or Linux Vulkan/NVIDIA GPU) as a private, OpenAI-compatible AI server with built-in streaming chat UI and zero cloud fees.

---

## 1. Hardware Sizing Guide

| Hardware | Recommended Models | Pool Budget (`--vram-budget`) | Expected Speed (`F_NOCACHE`) |
|---|---|---|---|
| **Apple M1/M2/M3/M4 (16 GiB)** | Malbec 7B, Shiraz 30B v8, **Amarone 80B v8** | `auto` (`~4.69 GiB` expert pool; use `7GiB` for `>1K` contexts) | Amarone: `8.6–10.7 tok/s` (code), `5.2–5.8 tok/s` (prose/math); Shiraz: `7.4+ tok/s` |
| **Apple M4 (24 GiB)** | Shiraz 30B v8, Amarone 80B v8 | `15GiB` | Higher hit rate (`85%+`), fewer NVMe stalls |
| **Apple M4 Pro/Max (48–64 GiB)** | Amarone 80B v8 (near-resident), Port 235B (v9) | `36GiB–50GiB` | Amarone `15–30+ tok/s`; Port 235B `11–29 tok/s` (v9 projection) |
| **Linux 24 GiB GPU (L4/3090/4090) + Gen4 NVMe** | Shiraz 30B, Amarone 80B | `20GiB` | Vulkan `wgpu` backend |

---

## 2. Build & Install

```bash
git clone https://github.com/grexie/pinot.git
cd pinot
git checkout v8.0.0
cargo build --release -p pinot-serve
```

The single binary is `./target/release/pinot-serve`.

---

## 3. Obtaining Cellar Bottles

### Directory Layout
- Dense `PINOT01` bottles (`riesling`, `merlot`, `malbec`): `~/.solid/cellar/`
- Paged `SOMM01` Sommelier bottles (`olmoe`, `shiraz`, `amarone`): `~/.solid/sommelier/`

### Option A — Convert Directly from Hugging Face (Constant O(1) RAM)
```bash
# Convert Qwen3-Next-80B-A3B -> indexed SOMM01 Q4_0 bottle (streams 1 shard at a time):
python3 training/convert_sommelier_moe.py --help

# Repack into Sommelier v8 (20% Hot Q4_0 + 80% Hessian Q3_G64, 0% Q2):
cargo build --release -p solid-pinot --features wgpu --bin sommelier_research
./target/release/sommelier_research capture-calib \
  --bottle ~/.solid/sommelier/amarone__0.1.0-q4.pinot \
  --cap 2560 --max-tokens 1200 \
  --out ~/.solid/sommelier/traces/amarone_calib_v8.json \
  --hessian-out ~/.solid/sommelier/traces/amarone_hess_v8.json

./target/release/sommelier_research repack-3tier \
  --src ~/.solid/sommelier/amarone__0.1.0-q4.pinot \
  --dst ~/.solid/sommelier/amarone_v8_h20_q3_80.pinot \
  --traces ~/.solid/sommelier/traces/amarone_calib_v8.json \
  --hessian ~/.solid/sommelier/traces/amarone_hess_v8.json \
  --hot 0.20 --warm 0.80
```

### Option B — BitTorrent v2 Distribution (Zero Cloud Egress)
All v8 release bottle sizes and header SHA-256 digests are listed in [`training/reports/sommelier_v8_cellar_manifest.json`](../training/reports/sommelier_v8_cellar_manifest.json). Primary seeding runs from community BitTorrent v2 seed (zero cloud egress) at a polite 2 Mbps upload cap, with community swarms accelerating multi-peer pulls.

---

## 4. Running `pinot-serve`

```bash
# Local-only with built-in Web Chat UI (http://127.0.0.1:8080):
./target/release/pinot-serve \
  --model amarone \
  --bind 127.0.0.1:8080

# Exposed over Tailscale / Cloudflare Tunnel with Bearer authentication:
PINOT_API_KEY="replace-with-random-token" \
./target/release/pinot-serve \
  --model amarone \
  --bind 0.0.0.0:8080 \
  --vram-budget auto \
  --sommelier-routing sparse-p88 \
  --draft auto \
  --spec-k 7
```

### Key CLI Flags & Environment Variables

| Flag | Env Var | Default | Purpose |
|---|---|---|---|
| `--model` | `PINOT_MODEL` | `amarone` | Cellar slug (`amarone`, `shiraz`, `malbec`, `olmoe`), file path, or HTTPS URL |
| `--bind` | `BIND_ADDR` | `0.0.0.0:8080` | Bind address and port |
| `--api-key` | `PINOT_API_KEY` | *(none)* | Require `Authorization: Bearer <key>` on `/v1/*` and `/invocations` |
| `--vram-budget` | `SOMMELIER_RESIDENT_BUDGET` | `auto` | Resident memory budget (`auto` = zero-swap `~7.5 GiB` on Apple Silicon, `20GiB` elsewhere) |
| `--sommelier-routing` | `SOMMELIER_ROUTING` | `sparse-p88` | `transparent`, `sparse-p88`, `sparse-p90`, `sparse-p92`, `sparse-p94`, `adaptive` |
| `--draft` | `PINOT_DRAFT_MODEL` | `auto` | `auto` loads `~/.solid/cellar/riesling__2026-q4.pinot` (`Q4_0` LM head); `none` disables |
| `--spec-k` | `SOMMELIER_SPEC_K` | `7` | Max speculative lookahead window (auto-adapts down on low-agreement prose) |
| `--nocache` | `SOMMELIER_NOCACHE` | `false` | Enforce `F_NOCACHE` direct SSD I/O (useful for benchmarking) |

---

## 5. Connecting OpenAI Clients & Frontends

Endpoints exposed:
- `GET /` — Built-in zero-dependency streaming Web Chat UI
- `GET /ping`, `GET /health` — Health, active model, and GPU backend JSON
- `GET /v1/models` — OpenAI model list
- `POST /v1/chat/completions` — OpenAI chat completions (**both `"stream": false` and `"stream": true` SSE**)
- `GET /metrics` — Prometheus counters

### Python OpenAI SDK Example
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="your-key-or-unused")
stream = client.chat.completions.create(
    model="amarone",
    stream=True,
    temperature=0.0,
    messages=[{"role": "user", "content": "Explain GatedDeltaNet in three bullet points."}],
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

---

## 6. Running as a Background Service

### macOS (`~/Library/LaunchAgents/com.grexie.pinot.plist`)
```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.grexie.pinot</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/local/bin/pinot-serve</string>
    <string>--model</string><string>amarone</string>
    <string>--bind</string><string>127.0.0.1:8080</string>
  </array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
</dict></plist>
```

### Linux (`systemd`)
```ini
[Unit]
Description=Pinot Sommelier v8 Self-Hosted Inference Server
After=network-online.target

[Service]
ExecStart=/usr/local/bin/pinot-serve --model /var/lib/pinot/amarone_v8_h20_q3_80.pinot --bind 127.0.0.1:8080
Restart=on-failure
Environment=PINOT_API_KEY=change-me

[Install]
WantedBy=multi-user.target
```
