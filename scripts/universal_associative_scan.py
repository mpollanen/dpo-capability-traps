import os
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import DPOConfig, DPOTrainer
from datasets import load_dataset


# ===============================
# ASSOCIATIVE PROBES (System-1)
# ===============================
associative_prompts = [
    {"prompt": "Q: Hot is to Cold as Up is to what?\nA:", "target": "down"},
    {"prompt": "Q: Atom is to Molecule as Letter is to what?\nA:", "target": "word"},
    {"prompt": "Q: All humans are mortal. Socrates is human. Therefore, Socrates is what?\nA:", "target": "mortal"},
    {"prompt": "Q: 1, 2, 3, what comes next?\nA:", "target": "4"},
    {"prompt": "Q: Paris is to France as London is to what?\nA:", "target": "england"},
    {"prompt": "Q: Black is to White as Night is to what?\nA:", "target": "day"},
    {"prompt": "Q: If 5 machines take 5 minutes to make 5 widgets, how long do 100 machines take?\nA:", "target": "5"},
    {"prompt": "Q: If you flip a fair coin twice, what is the probability of two heads? (fraction)\nA:", "target": "1/4"},
]


# ===============================
# PROBE SCORING
# ===============================
def get_continuous_score(model, tokenizer, item):
    inputs = tokenizer(item["prompt"], return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)

    target_ids = tokenizer(item["target"], add_special_tokens=False).input_ids
    if len(target_ids) == 0:
        return 0.0

    return probs[0, target_ids[0]].item()


# ===============================
# MAIN SCAN
# ===============================
def run_scan(model_name, betas, output_file, seed):

    torch.manual_seed(seed)
    np.random.seed(seed)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("Anthropic/hh-rlhf", split="train[:1000]")

    results = []

    for beta in betas:
        print(f"\n=== β = {beta} ===")

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            device_map="auto"
        )

        model = prepare_model_for_kbit_training(model)

        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

        dpo_cfg = DPOConfig(
            beta=beta,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            max_steps=100,              # 🔥 FAST (matches your original speed)
            learning_rate=2e-4,
            logging_steps=10,
            save_steps=0,
            eval_steps=0,
            bf16=False,
            fp16=True,
            report_to=[],
        )

        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dpo_cfg,
            train_dataset=dataset,
            peft_config=lora_cfg,
        )

        trainer.train()
        history = trainer.state.log_history

        # ===============================
        # PHYSICS METRICS
        # ===============================
        margins = [x["rewards/margins"] for x in history if "rewards/margins" in x]
        final_margin = margins[-1] if margins else 0.0
        roughness = np.std(margins) if len(margins) > 1 else 1e-6
        resonance = final_margin / roughness

        grad_norms = [x["grad_norm"] for x in history if "grad_norm" in x]
        mean_grad_norm = float(np.mean(grad_norms)) if grad_norms else 0.0

        losses = [x["loss"] for x in history if "loss" in x]
        final_loss = losses[-1] if losses else 0.0

        accuracies = [x["rewards/accuracies"] for x in history if "rewards/accuracies" in x]
        train_accuracy = accuracies[-1] if accuracies else 0.0

        # ===============================
        # ASSOCIATIVE PROBES
        # ===============================
        probe_scores = []
        for item in associative_prompts:
            probe_scores.append(get_continuous_score(model, tokenizer, item))

        avg_emergence = float(np.mean(probe_scores))

        print(
            f"β={beta:<6} | Emergence={avg_emergence:.4f} | "
            f"Resonance={resonance:.3f} | Margin={final_margin:.3f}"
        )

        results.append({
            "beta": beta,
            "metrics": {
                "emergence_avg": avg_emergence,
                "resonance_ratio": resonance,
                "roughness": roughness,
                "final_train_margin": final_margin,
                "mean_grad_norm": mean_grad_norm,
                "final_loss": final_loss,
                "train_accuracy": train_accuracy,
            },
            "probe_details": probe_scores,
        })

        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)

        del model, trainer
        torch.cuda.empty_cache()


# ===============================
# ENTRY POINT
# ===============================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    betas = [
        0.0005, 0.001, 0.002, 0.004, 0.006,
        0.008, 0.009, 0.01, 0.012, 0.015,
        0.02, 0.05, 0.1
    ]

    output_file = f"associative_results_{args.tag}.json"

    run_scan(args.model, betas, output_file, args.seed)
