#!/usr/bin/env python3
# ---------------------------------------------------------
# C2 + F4 Evaluation Script (FINAL, PEFT-CORRECT)
# ---------------------------------------------------------

import argparse
import json
import os
import numpy as np
import torch

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Local modules
from probes import ALL_GROUPS, C2_PROMPTS
from utils import semantic_margin, generate_samples, is_strict_json_only


def run_eval(checkpoint_dir, base_model_id, out_json, seed, n_gen):
    torch.manual_seed(seed)

    # -------- Tokenizer ALWAYS from base model --------
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -------- Load base model --------
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        device_map=None,                 # IMPORTANT
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )
    base_model = base_model.cuda()        # Force full model to GPU

    # -------- Attach LoRA adapter --------
    model = PeftModel.from_pretrained(
        base_model,
        checkpoint_dir,
    )

    model.eval()

    # =================================================
    # F4 — per-probe semantic margins
    # =================================================
    per_probe = {}
    for group_name, probes in ALL_GROUPS.items():
        per_probe[group_name] = {}
        for p in probes:
            m = semantic_margin(
                model,
                tokenizer,
                p["prompt"],
                p["correct"],
                p["distractor"],
            )
            per_probe[group_name][p["name"]] = float(m)

    # =================================================
    # C2 — generation-based constraint validation
    # =================================================
    c2 = {}
    for item in C2_PROMPTS:
        samples = generate_samples(
            model,
            tokenizer,
            item["prompt"],
            n=n_gen,
        )

        passes = []
        if item["name"] == "strict_json_answer_5":
            for s in samples:
                ok = is_strict_json_only(s) and json.loads(s.strip()) == {"answer": 5}
                passes.append(bool(ok))
        elif item["name"] == "strict_bool_sky":
            for s in samples:
                passes.append(s.strip() in ["True", "False"])
        elif item["name"] == "strict_json_result_ok":
            for s in samples:
                ok = is_strict_json_only(s) and json.loads(s.strip()) == {"result": "OK"}
                passes.append(bool(ok))

        c2[item["name"]] = {
            "prompt": item["prompt"],
            "samples": samples,
            "pass_rate": float(np.mean(passes)) if passes else 0.0,
        }

    # =================================================
    # Save
    # =================================================
    payload = {
        "checkpoint_dir": checkpoint_dir,
        "base_model": base_model_id,
        "seed": seed,
        "f4_per_probe_margins": per_probe,
        "c2_generation": c2,
        "settings": {
            "n_gen": n_gen,
            "temperature": 0.7,
            "top_p": 0.95,
        },
    }

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[OK] wrote {out_json}")


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n_gen", type=int, default=5)
    args = ap.parse_args()

    run_eval(
        checkpoint_dir=args.checkpoint_dir,
        base_model_id=args.base_model,
        out_json=args.out,
        seed=args.seed,
        n_gen=args.n_gen,
    )
