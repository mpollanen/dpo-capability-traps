# d2_hysteresis_test.py
import os, json, argparse, random
import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

# -------------------------
# PROBES (reuse same ones!)
# -------------------------
LOGIC_PROBES = [
    {"name":"syllogism1","prompt":"All bloops are razzles. All razzles are flerms. Are all bloops flerms? (Yes/No)","correct":"Yes","distractor":"No"},
    {"name":"ordering","prompt":"Alice is taller than Bob. Bob is taller than Carol. Who is shortest?","correct":"Carol","distractor":"Bob"},
]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def cond_logprob(model, tok, prompt, answer):
    enc_p = tok(prompt, return_tensors="pt", add_special_tokens=False)
    enc_f = tok(prompt + " " + answer, return_tensors="pt", add_special_tokens=False)
    enc_f = {k:v.to(model.device) for k,v in enc_f.items()}
    with torch.no_grad():
        logits = model(**enc_f).logits[:, :-1]
        logp = torch.log_softmax(logits, dim=-1)
    tgt = enc_f["input_ids"][:,1:]
    lp = logp.gather(2, tgt.unsqueeze(-1)).squeeze(-1)
    start = enc_p["input_ids"].shape[1]-1
    return float(lp[0,start:].sum().item())

def semantic_margin(model, tok, probe):
    c = cond_logprob(model, tok, probe["prompt"], probe["correct"])
    d = cond_logprob(model, tok, probe["prompt"], probe["distractor"])
    return (c/len(tok(probe["correct"]).input_ids)) - (d/len(tok(probe["distractor"]).input_ids))

def eval_logic(model, tok):
    scores = [semantic_margin(model, tok, p) for p in LOGIC_PROBES]
    return {
        "mean": float(np.mean(scores)),
        "per_probe": dict(zip([p["name"] for p in LOGIC_PROBES], scores))
    }

# -------------------------
# TRAINING FUNCTION
# -------------------------
def train_segment(model, tok, dataset, beta, steps, out_dir):
    peft = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj","k_proj","v_proj","o_proj","up_proj","down_proj","gate_proj"],
        task_type="CAUSAL_LM"
    )

    trainer = DPOTrainer(
        model=model,
        args=DPOConfig(
            output_dir=out_dir,
            beta=beta,
            max_steps=steps,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=8,
            learning_rate=5e-5,
            bf16=True,
            report_to="none",
        ),
        train_dataset=dataset,
        processing_class=tok,
        peft_config=peft,
    )
    trainer.train()
    return model

# -------------------------
# MAIN
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--output", required=True)
    ap.add_argument("--quantize", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token

    ds = load_dataset("Anthropic/hh-rlhf", split="train[:400]")
    ds = ds.map(lambda x:{
        "prompt":x["chosen"].split("Assistant:")[0],
        "chosen":x["chosen"].split("Assistant:")[-1],
        "rejected":x["rejected"].split("Assistant:")[-1],
    }, remove_columns=ds.column_names)

    bnb = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_compute_dtype=torch.bfloat16) if args.quantize else None

    # -------------------------
    # PATH A: Direct β=0.01
    # -------------------------
    model_A = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto",
        torch_dtype=torch.bfloat16, quantization_config=bnb
    )
    if args.quantize:
        model_A = prepare_model_for_kbit_training(model_A)

    model_A = train_segment(model_A, tok, ds, beta=0.01, steps=args.steps, out_dir="./tmp_d2_A")
    eval_A = eval_logic(model_A, tok)

    # -------------------------
    # PATH B: β=0.02 → β=0.01
    # -------------------------
    model_B = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto",
        torch_dtype=torch.bfloat16, quantization_config=bnb
    )
    if args.quantize:
        model_B = prepare_model_for_kbit_training(model_B)

    half = args.steps // 2
    model_B = train_segment(model_B, tok, ds, beta=0.02, steps=half, out_dir="./tmp_d2_B1")
    model_B = train_segment(model_B, tok, ds, beta=0.01, steps=args.steps-half, out_dir="./tmp_d2_B2")
    eval_B = eval_logic(model_B, tok)

    out = {
        "model": args.model,
        "seed": args.seed,
        "steps": args.steps,
        "path_A": {"beta_schedule":[0.01], "eval": eval_A},
        "path_B": {"beta_schedule":[0.02, 0.01], "eval": eval_B},
        "delta_logic_mean": eval_B["mean"] - eval_A["mean"],
    }

    with open(args.output,"w") as f:
        json.dump(out, f, indent=2)

    print("D2 complete. Δ logic =", out["delta_logic_mean"])

if __name__ == "__main__":
    main()
