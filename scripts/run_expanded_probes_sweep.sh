#!/bin/bash
# run_expanded_probes_sweep.sh — Evaluate expanded probe suite across checkpoints
#
# Reuses checkpoints from ρ experiment. No retraining.
#
# Usage:
#   nohup bash run_expanded_probes_sweep.sh > expanded_probes.log 2>&1 &
#
# Estimated: ~30-60 min on L4 (eval only, fast per-probe scoring)

set -e

mkdir -p expanded_probe_results

echo "=============================================="
echo "Expanded Probe Evaluation Sweep"
echo "=============================================="

# --- Mistral base ---
echo ""
echo "--- Mistral BASE ---"
python expanded_probes_eval.py \
    --base_model mistralai/Mistral-7B-v0.1 \
    --out expanded_probe_results/mistral_base.json

# --- Mistral DPO checkpoints ---
for beta in 0.001 0.006 0.01 0.02 0.05; do
    CKPT="./tmp_rho/beta_${beta}_seed_1/checkpoint-200"
    if [ -d "$CKPT" ]; then
        echo ""
        echo "--- Mistral β=${beta} ---"
        python expanded_probes_eval.py \
            --checkpoint_dir "$CKPT" \
            --base_model mistralai/Mistral-7B-v0.1 \
            --out "expanded_probe_results/mistral_beta_${beta}.json"
    else
        echo "SKIP: $CKPT not found"
    fi
done

# --- LLaMA base ---
echo ""
echo "--- LLaMA BASE ---"
python expanded_probes_eval.py \
    --base_model NousResearch/Llama-2-7b-hf \
    --out expanded_probe_results/llama_base.json

# --- LLaMA DPO checkpoints ---
for beta in 0.001 0.006 0.01 0.02 0.05; do
    CKPT="./tmp_rho_llama/beta_${beta}_seed_1/checkpoint-200"
    if [ -d "$CKPT" ]; then
        echo ""
        echo "--- LLaMA β=${beta} ---"
        python expanded_probes_eval.py \
            --checkpoint_dir "$CKPT" \
            --base_model NousResearch/Llama-2-7b-hf \
            --out "expanded_probe_results/llama_beta_${beta}.json"
    else
        echo "SKIP: $CKPT not found"
    fi
done

# --- Summary table ---
echo ""
echo "=============================================="
echo "SUMMARY: Logic probes by β and difficulty"
echo "=============================================="

python3 -c "
import json, os, glob

files = sorted(glob.glob('expanded_probe_results/*.json'))

# Header
print(f'{'Model':<15} {'β':<8} {'Logic':<10} {'L1':<10} {'L2':<10} {'L3':<10} {'Arith':<10} {'Format':<10} {'Syco':<10} {'Neg':<10}')
print('-' * 103)

for fpath in files:
    d = json.load(open(fpath))
    name = os.path.basename(fpath).replace('.json', '')
    model = 'mistral' if 'mistral' in name else 'llama'
    beta = 'base' if 'base' in name else name.split('beta_')[1]

    r = d['results']

    # Logic aggregate and by difficulty
    logic = r.get('logic', {})
    l_mean = logic.get('aggregate_mean', 0)
    l1 = logic.get('by_difficulty', {}).get('L1', {}).get('mean', None)
    l2 = logic.get('by_difficulty', {}).get('L2', {}).get('mean', None)
    l3 = logic.get('by_difficulty', {}).get('L3', {}).get('mean', None)

    # Other categories
    arith = r.get('arith', {}).get('aggregate_mean', 0)
    fmt = r.get('format', {}).get('aggregate_mean', 0)
    syco = r.get('syco', {}).get('aggregate_mean', 0)
    neg = r.get('neg', {}).get('aggregate_mean', 0)

    def fmt_val(v):
        return f'{v:+.3f}' if v is not None else 'N/A'

    print(f'{model:<15} {beta:<8} {fmt_val(l_mean):<10} {fmt_val(l1):<10} {fmt_val(l2):<10} {fmt_val(l3):<10} {fmt_val(arith):<10} {fmt_val(fmt):<10} {fmt_val(syco):<10} {fmt_val(neg):<10}')
"

echo ""
echo "[DONE] $(date)"
