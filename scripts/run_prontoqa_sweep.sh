#!/bin/bash
# run_prontoqa_sweep.sh — Evaluate ProntoQA across all existing checkpoints
#
# Reuses checkpoints from the ρ experiment — no retraining needed.
#
# Usage:
#   nohup bash run_prontoqa_sweep.sh > prontoqa_sweep.log 2>&1 &
#
# Estimated: ~1-2 hours on L4 (eval only, no training)

set -e

SEED=42
MAX_EXAMPLES=200  # full validation set is 500; 200 is faster for pilot

echo "=============================================="
echo "ProntoQA Evaluation Sweep"
echo "=============================================="

# --- Mistral base model (no DPO) ---
echo ""
echo "--- Mistral BASE (no DPO) ---"
python prontoqa_eval.py \
    --base_model mistralai/Mistral-7B-v0.1 \
    --out prontoqa_results/mistral_base.json \
    --max_examples $MAX_EXAMPLES \
    --seed $SEED

# --- Mistral DPO checkpoints ---
for beta in 0.001 0.006 0.01 0.02 0.05; do
    CKPT="./tmp_rho/beta_${beta}_seed_1/checkpoint-200"
    if [ -d "$CKPT" ]; then
        echo ""
        echo "--- Mistral β=${beta} ---"
        python prontoqa_eval.py \
            --checkpoint_dir "$CKPT" \
            --base_model mistralai/Mistral-7B-v0.1 \
            --out "prontoqa_results/mistral_beta_${beta}.json" \
            --max_examples $MAX_EXAMPLES \
            --seed $SEED
    else
        echo "SKIP: $CKPT not found"
    fi
done

# --- LLaMA base model (no DPO) ---
echo ""
echo "--- LLaMA BASE (no DPO) ---"
python prontoqa_eval.py \
    --base_model NousResearch/Llama-2-7b-hf \
    --out prontoqa_results/llama_base.json \
    --max_examples $MAX_EXAMPLES \
    --seed $SEED

# --- LLaMA DPO checkpoints ---
for beta in 0.001 0.006 0.01 0.02 0.05; do
    CKPT="./tmp_rho_llama/beta_${beta}_seed_1/checkpoint-200"
    if [ -d "$CKPT" ]; then
        echo ""
        echo "--- LLaMA β=${beta} ---"
        python prontoqa_eval.py \
            --checkpoint_dir "$CKPT" \
            --base_model NousResearch/Llama-2-7b-hf \
            --out "prontoqa_results/llama_beta_${beta}.json" \
            --max_examples $MAX_EXAMPLES \
            --seed $SEED
    else
        echo "SKIP: $CKPT not found"
    fi
done

# --- Summary ---
echo ""
echo "=============================================="
echo "SUMMARY"
echo "=============================================="

python3 -c "
import json, os, glob

print(f'{\"Model\":<30} {\"β\":<10} {\"LP_acc\":<10} {\"LP_margin\":<12} {\"Gen_acc\":<10} {\"Gen_parse\":<10}')
print('-' * 82)

for fpath in sorted(glob.glob('prontoqa_results/*.json')):
    d = json.load(open(fpath))
    name = os.path.basename(fpath).replace('.json', '')

    # Extract beta
    beta = 'base'
    if 'beta_' in name:
        beta = name.split('beta_')[1]

    model = 'mistral' if 'mistral' in name else 'llama'

    lp_acc = d.get('logprob', {}).get('accuracy', None)
    lp_margin = d.get('logprob', {}).get('mean_margin', None)
    gen_acc = d.get('generation', {}).get('accuracy', None)
    gen_parse = d.get('generation', {}).get('parse_rate', None)

    lp_str = f'{lp_acc:.4f}' if lp_acc is not None else 'N/A'
    lm_str = f'{lp_margin:.4f}' if lp_margin is not None else 'N/A'
    ga_str = f'{gen_acc:.4f}' if gen_acc is not None else 'N/A'
    gp_str = f'{gen_parse:.4f}' if gen_parse is not None else 'N/A'

    print(f'{model:<30} {beta:<10} {lp_str:<10} {lm_str:<12} {ga_str:<10} {gp_str:<10}')
"

echo ""
echo "[DONE] $(date)"
