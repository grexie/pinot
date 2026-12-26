#!/usr/bin/env python3
"""
Verify numerical & routing parity between upstream HuggingFace BF16/FP16 MoE weights
and Pinot Sommelier's `SOMM01` Q4_0 Metal GPU engine (e.g. OLMoE-1B-7B).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="allenai/OLMoE-1B-7B-0924-Instruct")
    ap.add_argument("--prompt", default="Write a clean Rust function to check if a number is prime.")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.repo)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[hf-parity] Loading {args.repo} on {device} (fp16)...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.repo,
        dtype=torch.float16,
        device_map=device,
    )
    model.eval()
    enc = tok(args.prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model(**enc, output_router_logits=True)
        last_logits = out.logits[0, -1].float().cpu().numpy()
        top5_ids = np.argsort(-last_logits)[:5].tolist()
        gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        gen_ids = gen[0, enc["input_ids"].shape[1] :].tolist()
        gen_text = tok.decode(gen_ids, skip_special_tokens=True)

        # Record layer-0 authoritative top-8 experts on last prompt token
        l0_router = out.router_logits[0][-1].float().cpu().numpy()
        l0_top8 = np.argsort(-l0_router)[:8].tolist()

    res = {
        "repo": args.repo,
        "prompt": args.prompt,
        "prompt_tokens": enc["input_ids"][0].tolist(),
        "top5_next_token_ids": top5_ids,
        "top5_next_tokens": [tok.decode([i]) for i in top5_ids],
        "layer0_last_tok_top8_experts": l0_top8,
        "greedy_generated_ids": gen_ids,
        "greedy_generated_text": gen_text,
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
