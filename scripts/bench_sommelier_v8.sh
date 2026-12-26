#!/usr/bin/env bash
# Reproducible Benchmark & Gate Verification Suite for **Pinot Sommelier v8**
# Runs strictly under `F_NOCACHE` direct SSD I/O with `QD=8` NVMe paging on Apple Silicon.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SOMM_DIR="${SOMMELIER_DIR:-$HOME/.solid/sommelier}"
CELLAR_DIR="${SOLID_CELLAR_DIR:-$HOME/.solid/cellar}"
CAP="${SOMMELIER_CAP:-2560}"
SPEC_K="${SOMMELIER_SPEC_K:-7}"
ROUTING="${SOMMELIER_ROUTING:-sparse-p88}"
REPORT_DIR="${REPORT_DIR:-training/reports}"

Q4_BOTTLE="${SOMM_DIR}/amarone__0.1.0-q4.pinot"
V8_BOTTLE="${SOMM_DIR}/amarone_v8_h20_q3_80.pinot"
DRAFT_BOTTLE="${CELLAR_DIR}/riesling__2026-q4.pinot"

echo "==> Building release sommelier_research binary..."
cargo build --release -p solid-pinot --features wgpu --bin sommelier_research

BIN="./target/release/sommelier_research"
mkdir -p "$REPORT_DIR"

echo "==> [Gate 1,2,4,5] Held-out PPL, KL(Q4||v8), Cache Budget & Zero Swap (F_NOCACHE)..."
SOMMELIER_NVME_QD=8 "$BIN" eval-tiered \
  --teacher "$Q4_BOTTLE" \
  --candidates "v8_h20_q3_80_p88=${V8_BOTTLE}" \
  --cap "$CAP" --partition per-layer --policy lru --routing "$ROUTING" --nocache \
  --out "${REPORT_DIR}/amarone_v8_official_eval_h20_q3_p88_cap${CAP}.json"

echo "==> [Gate 3,4,5,7] Live Speculative Generation (>=10 tok/s, Exact Greedy Parity, Zero Swap)..."
SOMMELIER_NVME_QD=8 "$BIN" bench-spec \
  --bottle "$V8_BOTTLE" \
  --draft "$DRAFT_BOTTLE" \
  --cap "$CAP" --k "$SPEC_K" --partition per-layer --policy lru --routing "$ROUTING" --nocache \
  --out "${REPORT_DIR}/amarone_v8_official_spec_h20_q3_p88_cap${CAP}_k${SPEC_K}.json"

echo "==> [Gate 6] Objective Executable Rust Coding Accuracy (10 rustc-compiled tasks)..."
SOMMELIER_NVME_QD=8 "$BIN" bench-code \
  --bottle "$Q4_BOTTLE" \
  --cap "$CAP" --routing transparent --policy lru --nocache \
  --out "${REPORT_DIR}/amarone_v8_official_code_q4_teacher.json"

SOMMELIER_NVME_QD=8 "$BIN" bench-code \
  --bottle "$V8_BOTTLE" \
  --cap "$CAP" --routing "$ROUTING" --policy lru --nocache \
  --out "${REPORT_DIR}/amarone_v8_official_code_v8_h20_q3_p88.json"

echo "==> [Sustained Validation] Long Context + Rust LRU Coding + Multi-Step Reasoning..."
SOMMELIER_NVME_QD=8 "$BIN" bench-sustained \
  --bottle "$V8_BOTTLE" \
  --draft "$DRAFT_BOTTLE" \
  --cap "$CAP" --k "$SPEC_K" --routing "$ROUTING" --nocache \
  --out "${REPORT_DIR}/amarone_v8_official_sustained_cap${CAP}_k${SPEC_K}.json"

echo "==> Done! Reports written to ${REPORT_DIR}/amarone_v8_official_*.json"
