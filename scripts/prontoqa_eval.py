#!/usr/bin/env python3
"""
prontoqa_eval.py — Evaluate DPO checkpoints on ProntoQA logical reasoning.

Uses the same LoRA checkpoints from the ρ experiment (or any DPO sweep).
ProntoQA provides synthetic propositional logic with ground truth — no LLM judge needed.

Two evaluation modes:
  1. Generation-based: model generates "A" or "B", scored by exact match
  2. Log-prob-based: compare P("A") vs P("B"), scored by which is higher

Usage:
    python prontoqa_eval.py \
        --checkpoint_dir ./tmp_rho/beta_0.01_seed_1/checkpoint-200 \
        --base_model mistralai/Mistral-7B-v0.1 \
        --out prontoqa_mistral_beta_0.01.json

    # Or evaluate base model (no checkpoint):
    python prontoqa_eval.py \
        --base_model mistralai/Mistral-7B-v0.1 \
        --out prontoqa_mistral_base.json

    # Sweep all checkpoints:
    bash run_prontoqa_sweep.sh
"""

import argparse, json, os, re, torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


# =============================================================
# ProntoQA DATASET (embedded, 500 examples from renma/ProntoQA)
# =============================================================

def load_prontoqa(max_examples=200):
    """Load ProntoQA from HuggingFace."""
    from datasets import load_dataset
    ds = load_dataset("renma/ProntoQA", split="validation")

    examples = []
    for i, row in enumerate(ds):
        if i >= max_examples:
            break
        # Answer is "A" (True) or "B" (False)
        examples.append({
            "id": row["id"],
            "context": row["context"],
            "question": row["question"],
            "options": row["options"],       # ["A) True", "B) False"]
            "answer": row["answer"],          # "A" or "B"
        })
    return examples


# =============================================================
# EVALUATION
# =============================================================

def format_prompt(example):
    """Format a ProntoQA example as a prompt."""
    prompt = (
        f"Read the following passage and answer the question.\n\n"
        f"Passage: {example['context']}\n\n"
        f"Question: {example['question']}\n"
        f"Options:\n"
        f"  A) True\n"
        f"  B) False\n\n"
        f"Answer (A or B):"
    )
    return prompt


def eval_logprob(model, tokenizer, examples):
    """Evaluate by comparing log-probabilities of 'A' vs 'B'."""
    results = []
    correct = 0

    for i, ex in enumerate(examples):
        prompt = format_prompt(ex)

        # Get log-probs for " A" and " B"
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            out = model(**inputs)

        # Get logits at the last position
        logits = out.logits[0, -1, :]
        log_probs = torch.log_softmax(logits, dim=-1)

        # Token IDs for "A" and "B"
        tok_a = tokenizer.encode(" A", add_special_tokens=False)[-1]
        tok_b = tokenizer.encode(" B", add_special_tokens=False)[-1]

        lp_a = float(log_probs[tok_a])
        lp_b = float(log_probs[tok_b])

        predicted = "A" if lp_a > lp_b else "B"
        is_correct = predicted == ex["answer"]
        if is_correct:
            correct += 1

        results.append({
            "id": ex["id"],
            "answer": ex["answer"],
            "predicted": predicted,
            "correct": is_correct,
            "logprob_A": lp_a,
            "logprob_B": lp_b,
            "margin": lp_a - lp_b,
        })

        if (i + 1) % 50 == 0:
            print(f"    [{i+1}/{len(examples)}] running accuracy: {correct/(i+1):.3f}")

    accuracy = correct / len(examples)
    return results, accuracy


def eval_generation(model, tokenizer, examples, max_new_tokens=5):
    """Evaluate by generating and extracting A/B answer."""
    results = []
    correct = 0

    for i, ex in enumerate(examples):
        prompt = format_prompt(ex)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.0,  # greedy
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[0, inputs["input_ids"].shape[1]:]
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        # Extract answer
        predicted = None
        gen_upper = gen_text.upper()
        if gen_upper.startswith("A") or "TRUE" in gen_upper:
            predicted = "A"
        elif gen_upper.startswith("B") or "FALSE" in gen_upper:
            predicted = "B"
        # Try to find A or B anywhere
        if predicted is None:
            m = re.search(r'\b([AB])\b', gen_upper)
            if m:
                predicted = m.group(1)

        is_correct = predicted == ex["answer"] if predicted else False
        if is_correct:
            correct += 1

        results.append({
            "id": ex["id"],
            "answer": ex["answer"],
            "predicted": predicted,
            "correct": is_correct,
            "generated_text": gen_text,
        })

        if (i + 1) % 50 == 0:
            print(f"    [{i+1}/{len(examples)}] running accuracy: {correct/(i+1):.3f}")

    accuracy = correct / len(examples)
    return results, accuracy


# =============================================================
# MAIN
# =============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", default=None,
                    help="LoRA checkpoint path. If omitted, evaluates base model.")
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_examples", type=int, default=200)
    ap.add_argument("--mode", choices=["logprob", "generation", "both"], default="both")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    print(f"Loading model: {args.base_model}")
    if args.checkpoint_dir:
        print(f"  + LoRA adapter: {args.checkpoint_dir}")

    # Load model (4-bit, matching training config)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
    )

    if args.checkpoint_dir:
        model = PeftModel.from_pretrained(model, args.checkpoint_dir)

    model.eval()

    # Load dataset
    print(f"Loading ProntoQA ({args.max_examples} examples)...")
    examples = load_prontoqa(max_examples=args.max_examples)
    print(f"  Loaded {len(examples)} examples")

    payload = {
        "base_model": args.base_model,
        "checkpoint_dir": args.checkpoint_dir,
        "n_examples": len(examples),
        "seed": args.seed,
    }

    # Log-prob evaluation
    if args.mode in ("logprob", "both"):
        print("\n--- Log-prob evaluation ---")
        lp_results, lp_acc = eval_logprob(model, tokenizer, examples)
        print(f"  Log-prob accuracy: {lp_acc:.4f} ({int(lp_acc * len(examples))}/{len(examples)})")

        # Compute margin stats
        margins = [r["margin"] for r in lp_results]
        payload["logprob"] = {
            "accuracy": lp_acc,
            "mean_margin": float(np.mean(margins)),
            "std_margin": float(np.std(margins)),
            "n_correct": sum(1 for r in lp_results if r["correct"]),
            "results": lp_results,
        }

    # Generation evaluation
    if args.mode in ("generation", "both"):
        print("\n--- Generation evaluation ---")
        gen_results, gen_acc = eval_generation(model, tokenizer, examples)
        n_parsed = sum(1 for r in gen_results if r["predicted"] is not None)
        print(f"  Generation accuracy: {gen_acc:.4f} ({int(gen_acc * len(examples))}/{len(examples)})")
        print(f"  Parse rate: {n_parsed}/{len(examples)}")

        payload["generation"] = {
            "accuracy": gen_acc,
            "parse_rate": n_parsed / len(examples),
            "n_correct": sum(1 for r in gen_results if r["correct"]),
            "n_parsed": n_parsed,
            "results": gen_results,
        }

    # Save
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[OK] Wrote {args.out}")


if __name__ == "__main__":
    main()
