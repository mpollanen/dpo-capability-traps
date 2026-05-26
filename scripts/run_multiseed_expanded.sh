#!/bin/bash
# run_multiseed_expanded.sh — Train seeds 2-3 at key β values, eval expanded probes
#
# Seed 1 already exists in tmp_rho/. This adds seeds 2-3 for stability testing.
#
# Usage:
#   nohup bash run_multiseed_expanded.sh > multiseed_expanded.log 2>&1 &
#
# Estimated: ~2.5 hours on L4 (training + eval)

set -e

mkdir -p expanded_probe_results/multiseed

echo "=============================================="
echo "PHASE 1: Train seeds 2-3 at β=0.006, 0.01, 0.02"
echo "=============================================="

for seed in 2 3; do
    echo ""
    echo "--- Seed ${seed} ---"
    python rho_train.py \
        --model mistralai/Mistral-7B-v0.1 \
        --quantize \
        --seed $seed \
        --betas 0.006,0.01,0.02 \
        --tmp_root ./tmp_rho_multiseed
done

echo ""
echo "=============================================="
echo "PHASE 2: Eval expanded probes (all seeds, all β)"
echo "=============================================="

# Seed 1 (from existing tmp_rho checkpoints)
for beta in 0.006 0.01 0.02; do
    CKPT="./tmp_rho/beta_${beta}_seed_1/checkpoint-200"
    if [ -d "$CKPT" ]; then
        echo ""
        echo "--- Mistral β=${beta} seed=1 ---"
        python expanded_probes_eval.py \
            --checkpoint_dir "$CKPT" \
            --base_model mistralai/Mistral-7B-v0.1 \
            --out "expanded_probe_results/multiseed/mistral_beta_${beta}_seed1.json"
    fi
done

# Seeds 2-3
for seed in 2 3; do
    for beta in 0.006 0.01 0.02; do
        CKPT="./tmp_rho_multiseed/beta_${beta}_seed_${seed}/checkpoint-200"
        if [ -d "$CKPT" ]; then
            echo ""
            echo "--- Mistral β=${beta} seed=${seed} ---"
            python expanded_probes_eval.py \
                --checkpoint_dir "$CKPT" \
                --base_model mistralai/Mistral-7B-v0.1 \
                --out "expanded_probe_results/multiseed/mistral_beta_${beta}_seed${seed}.json"
        else
            echo "SKIP: $CKPT not found"
        fi
    done
done

echo ""
echo "=============================================="
echo "PHASE 3: Summary"
echo "=============================================="

python3 -c "
import json, glob, numpy as np

files = sorted(glob.glob('expanded_probe_results/multiseed/*.json'))

# Collect per beta per seed
from collections import defaultdict
data = defaultdict(list)

for fpath in files:
    d = json.load(open(fpath))
    name = fpath.split('/')[-1].replace('.json', '')
    # Extract beta and seed
    parts = name.split('_')
    beta = parts[2]  # e.g. '0.006'
    seed = parts[3]  # e.g. 'seed1'

    logic = d['results']['logic']
    l1 = logic.get('by_difficulty', {}).get('L1', {}).get('mean', None)
    l2 = logic.get('by_difficulty', {}).get('L2', {}).get('mean', None)
    l3 = logic.get('by_difficulty', {}).get('L3', {}).get('mean', None)
    agg = logic.get('aggregate_mean', None)

    # Per-probe sign pattern
    signs = [1 if p['margin'] > 0 else 0 for p in logic['per_probe']]

    data[beta].append({
        'seed': seed,
        'agg': agg,
        'L1': l1,
        'L2': l2,
        'L3': l3,
        'signs': signs,
        'n_positive': sum(signs),
    })

print('Logic Probe Margins Across Seeds')
print('=' * 80)
print(f'{\"β\":<10} {\"Seed\":<8} {\"Agg\":<10} {\"L1\":<10} {\"L2\":<10} {\"L3\":<10} {\"Pos/14\":<8}')
print('-' * 66)

for beta in sorted(data.keys()):
    for entry in sorted(data[beta], key=lambda x: x['seed']):
        def fv(v):
            return f'{v:+.3f}' if v is not None else 'N/A'
        print(f'{beta:<10} {entry[\"seed\"]:<8} {fv(entry[\"agg\"]):<10} {fv(entry[\"L1\"]):<10} {fv(entry[\"L2\"]):<10} {fv(entry[\"L3\"]):<10} {entry[\"n_positive\"]:<8}')

    # Variance across seeds
    aggs = [e['agg'] for e in data[beta] if e['agg'] is not None]
    if len(aggs) >= 2:
        print(f'           mean={np.mean(aggs):+.3f}  std={np.std(aggs):.3f}')
    print()

# Sign stability
print()
print('Sign Pattern Stability')
print('=' * 80)
probe_names = None
for beta in sorted(data.keys()):
    entries = data[beta]
    if not probe_names:
        # Get from first file
        d0 = json.load(open(files[0]))
        probe_names = [p['name'] for p in d0['results']['logic']['per_probe']]

    print(f'β={beta}:')
    all_signs = [e['signs'] for e in entries]
    for i, pname in enumerate(probe_names):
        signs_across_seeds = [s[i] for s in all_signs]
        stable = 'STABLE' if len(set(signs_across_seeds)) == 1 else 'FLIPS'
        sign_str = ''.join(['+' if s else '-' for s in signs_across_seeds])
        print(f'  {pname:<30} {sign_str}  {stable}')
    print()
"

echo ""
echo "[DONE] $(date)"
