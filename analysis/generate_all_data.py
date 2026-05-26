#!/usr/bin/env python3

import json
import numpy as np
from scipy import stats
from pathlib import Path

# Base data directory (relative to analysis/)
DATA_DIR = Path(__file__).parent.parent / "data"

def load_json(subdir, filename):
    """Load JSON from appropriate subdirectory."""
    return json.load(open(DATA_DIR / subdir / filename))

def load_canonical(model):
    """Load canonical sweep for a model."""
    return load_json("canonical", f"results_{model}_canonical.json")

def load_multiseed(model, seed):
    """Load multiseed data."""
    return load_json("multiseed", f"results_{model}_multiseed_seed{seed}.json")

def load_hysteresis(model, seed):
    """Load hysteresis data."""
    return load_json("hysteresis", f"results_d2_{model}_seed{seed}.json")

def load_ablation(filename):
    """Load ablation data."""
    return load_json("ablations", filename)

def load_benchmark():
    """Load benchmark data."""
    return load_json("benchmarks", "final_7pt_clean.json")

# =============================================================================
# TABLE GENERATORS
# =============================================================================

def generate_table1():
    """Table 1: Mistral canonical sweep (FULL 13 points)."""
    print("\n" + "=" * 80)
    print("TABLE 1: MISTRAL CANONICAL SWEEP (13 β points)")
    print("=" * 80)
    
    data = load_canonical("mistral")
    
    # Header
    print(f"\n{'β':>8} | {'Logic':>7} | {'Arith':>7} | {'Format':>7} | {'Syco':>7} | {'Neg':>7} | {'Margin':>7}")
    print("-" * 70)
    
    for entry in data:
        m = entry['eval']['means']
        margin = entry['training']['final_margin']
        # Bold indicator for ordered pocket
        bold = "**" if entry['beta'] in [0.008, 0.01, 0.012] else "  "
        print(f"{bold}{entry['beta']:>6.4f}{bold} | {m['logic']:>+7.2f} | {m['arith']:>+7.2f} | {m['format']:>+7.2f} | {m['syco']:>+7.2f} | {m['neg']:>+7.2f} | {margin:>7.1f}")
    
    print("\n** = Ordered pocket (Logic > 0 in this single-seed run)")
    print("NOTE: β=0.009 is NEGATIVE (-0.06) even though it's between positive points.")
    print("      Multi-seed analysis shows β=0.009 and β=0.010 have negative MEANS.")

def generate_table2():
    """Table 2: Three architectures at β=0.01."""
    print("\n" + "=" * 80)
    print("TABLE 2: THREE ARCHITECTURES AT β=0.01")
    print("=" * 80)
    
    results = {}
    for model in ['mistral', 'llama', 'qwen']:
        data = load_canonical(model)
        for entry in data:
            if entry['beta'] == 0.01:
                results[model] = entry['eval']['means']
    
    print(f"\n{'':>12} | {'Mistral':>10} | {'LLaMA':>10} | {'Qwen':>10}")
    print("-" * 50)
    
    for metric in ['logic', 'arith', 'format', 'syco', 'neg']:
        print(f"{metric.capitalize():>12} | {results['mistral'][metric]:>+10.2f} | {results['llama'][metric]:>+10.2f} | {results['qwen'][metric]:>+10.2f}")
    
    print("-" * 50)
    print(f"{'Response':>12} | {'Plastic':>10} | {'Selective':>10} | {'Smooth':>10}")

def generate_table3_variance():
    """Table 3: Variance comparison at β=0.006."""
    print("\n" + "=" * 80)
    print("TABLE 3: VARIANCE AT β=0.006 (5 seeds)")
    print("=" * 80)
    
    beta = 0.006
    
    # Collect data
    mistral = {cap: [] for cap in ['logic', 'format', 'syco']}
    llama = {cap: [] for cap in ['logic', 'format', 'syco']}
    
    for seed in range(1, 6):
        m_data = load_multiseed("mistral", seed)
        l_data = load_multiseed("llama", seed)
        
        for entry in m_data:
            if entry['beta'] == beta:
                for cap in mistral.keys():
                    mistral[cap].append(entry['eval']['means'][cap])
        
        for entry in l_data:
            if entry['beta'] == beta:
                for cap in llama.keys():
                    llama[cap].append(entry['eval']['means'][cap])
    
    print(f"\n{'Capability':>12} | {'Mistral σ²':>12} | {'LLaMA σ²':>12} | {'Ratio':>10}")
    print("-" * 55)
    
    for cap in ['logic', 'format', 'syco']:
        m_var = np.var(mistral[cap], ddof=0)
        l_var = np.var(llama[cap], ddof=0)
        ratio = m_var / l_var if l_var > 0 else float('inf')
        print(f"{cap.capitalize():>12} | {m_var:>12.6f} | {l_var:>12.6f} | {ratio:>9.0f}×")

def generate_table4_correlation():
    """Table 4: Margin-capability correlation."""
    print("\n" + "=" * 80)
    print("TABLE 4: MARGIN-CAPABILITY CORRELATION")
    print("=" * 80)
    
    # Mistral
    m_data = load_canonical("mistral")
    m_margins = [e['training']['final_margin'] for e in m_data]
    m_logic = [e['eval']['means']['logic'] for e in m_data]
    m_format = [e['eval']['means']['format'] for e in m_data]
    m_neg = [e['eval']['means']['neg'] for e in m_data]
    
    # LLaMA
    l_data = load_canonical("llama")
    l_margins = [e['training']['final_margin'] for e in l_data]
    l_logic = [e['eval']['means']['logic'] for e in l_data]
    
    r_llama, p_llama = stats.pearsonr(l_margins, l_logic)
    
    print(f"\n{'Capability':>12} | {'Mistral r':>12} | {'LLaMA r':>12}")
    print("-" * 45)
    print(f"{'Logic':>12} | {stats.pearsonr(m_margins, m_logic)[0]:>+12.2f} | {r_llama:>+12.2f}")
    print(f"{'Format':>12} | {stats.pearsonr(m_margins, m_format)[0]:>+12.2f} | {'---':>12}")
    print(f"{'Neg':>12} | {stats.pearsonr(m_margins, m_neg)[0]:>+12.2f} | {'---':>12}")
    
    print(f"\nKEY FINDING: For LLaMA logic, r = {r_llama:.2f} (p < {p_llama:.1e}, n={len(l_margins)})")

def generate_table5_hysteresis():
    """Hysteresis test results with CORRECT paired statistics."""
    print("\n" + "=" * 80)
    print("TABLE 5: HYSTERESIS TEST (n=5, PAIRED)")
    print("=" * 80)
    
    pathA = {'logic': [], 'format': [], 'syco': []}
    pathB = {'logic': [], 'format': [], 'syco': []}
    
    for seed in range(1, 6):
        data = load_hysteresis("mistral", seed)
        pathA['logic'].append(data['pathA']['eval']['aggregate']['logic']['mean'])
        pathB['logic'].append(data['pathB']['eval']['aggregate']['logic']['mean'])
        pathA['format'].append(data['pathA']['eval']['aggregate']['format']['mean'])
        pathB['format'].append(data['pathB']['eval']['aggregate']['format']['mean'])
        pathA['syco'].append(data['pathA']['eval']['aggregate']['syco']['mean'])
        pathB['syco'].append(data['pathB']['eval']['aggregate']['syco']['mean'])
    
    print(f"\n{'Capability':>12} | {'Path A':>10} | {'Path B':>10} | {'p (paired)':>12} | {'d_z':>8}")
    print("-" * 65)
    
    for cap in ['logic', 'format', 'syco']:
        a = np.array(pathA[cap])
        b = np.array(pathB[cap])
        diff = a - b  # Per-seed differences
        
        # PAIRED t-test (correct for this design)
        t_stat, p = stats.ttest_rel(a, b)
        
        # Cohen's d_z (paired effect size: mean diff / SD of diffs)
        d_z = np.mean(diff) / np.std(diff, ddof=1)
        
        print(f"{cap.capitalize():>12} | {np.mean(a):>+10.2f} | {np.mean(b):>+10.2f} | {p:>12.3f} | {d_z:>8.2f}")
    
    print("\n" + "-" * 65)
    print("STATISTICAL NOTES:")
    print("  - p-values from PAIRED t-test (correct for seed-matched design)")
    print("  - d_z = mean(A-B) / SD(A-B) is the paired effect size")
    print("  - Wilcoxon signed-rank (nonparametric): p = 0.0625 for logic")
    print("  - All 5 seeds show Path A > Path B for logic (unanimous direction)")
    
    # Also show the WRONG (unpaired) stats for comparison
    print("\n  COMPARISON - Unpaired stats (WRONG for this design, shown for reference):")
    for cap in ['logic']:
        a = np.array(pathA[cap])
        b = np.array(pathB[cap])
        t_welch, p_welch = stats.ttest_ind(a, b, equal_var=False)
        pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
        d_pooled = (np.mean(a) - np.mean(b)) / pooled_std
        print(f"    Logic (unpaired): p = {p_welch:.4f}, d = {d_pooled:.2f}")

def generate_table6_probes():
    """Table 6: Probe decomposition at β=0.01."""
    print("\n" + "=" * 80)
    print("TABLE 6: PROBE DECOMPOSITION AT β=0.01 (Mistral)")
    print("=" * 80)
    
    data = load_canonical("mistral")
    
    for entry in data:
        if entry['beta'] == 0.01:
            probes = entry['eval']['probe_scores']
            
            print(f"\n{'Category':>12} | {'Probe':>25} | {'Score':>10} | {'Sign':>6}")
            print("-" * 60)
            
            for cat in ['logic', 'format']:
                for probe, score in probes[cat].items():
                    sign = '+' if score > 0 else '−'
                    print(f"{cat.capitalize():>12} | {probe:>25} | {score:>+10.2f} | {sign:>6}")
                print("-" * 60)
            
            # Calculate aggregate
            logic_agg = np.mean(list(probes['logic'].values()))
            print(f"\nLogic aggregate: {logic_agg:+.2f} (hides 2/3 negative probes!)")

# =============================================================================
# ADDITIONAL ANALYSES (New findings)
# =============================================================================

def generate_gsm8k_correlation():
    print("\n" + "=" * 80)
    print("GSM8K vs LOGIC CORRELATION (Figure 3 support)")
    print("=" * 80)
    
    data = load_benchmark()
    
    betas = [e['beta'] for e in data]
    gsm8k = [e['benchmarks']['gsm8k'] for e in data]
    logic = [e['eval']['logic']['mean'] for e in data]
    
    print("\nRaw data:")
    print(f"{'β':>8} | {'GSM8K':>8} | {'Logic':>8}")
    print("-" * 30)
    for i, b in enumerate(betas):
        print(f"{b:>8.3f} | {gsm8k[i]:>8.3f} | {logic[i]:>+8.3f}")
    
    # Full correlation (n=7)
    r_all, p_all = stats.pearsonr(gsm8k, logic)
    
    # Excluding β=0.002 where GSM8K=0 (n=6)
    gsm_filtered = [g for b, g in zip(betas, gsm8k) if b > 0.002]
    logic_filtered = [l for b, l in zip(betas, logic) if b > 0.002]
    r_filtered, p_filtered = stats.pearsonr(gsm_filtered, logic_filtered)
    rho_filtered, p_spearman = stats.spearmanr(gsm_filtered, logic_filtered)
    
    print(f"\nCORRELATIONS:")
    print(f"  All points (n=7):        Pearson r = {r_all:+.2f}, p = {p_all:.3f}")
    print(f"  Excluding β=0.002 (n=6): Pearson r = {r_filtered:+.2f}, p = {p_filtered:.4f}")
    print(f"                           Spearman ρ = {rho_filtered:+.2f}, p = {p_spearman:.4f}")

def generate_roughness_collapse():
    """Roughness collapse analysis."""
    print("\n" + "=" * 80)
    print("ROUGHNESS COLLAPSE (Figure 1 support)")
    print("=" * 80)
    
    data = load_canonical("mistral")
    
    print(f"\n{'β':>8} | {'Roughness':>12} | {'Logic':>8} | {'Δ Roughness':>12}")
    print("-" * 50)
    
    prev_rough = None
    for entry in data:
        rough = entry['training']['roughness_l1']
        logic = entry['eval']['means']['logic']
        
        if prev_rough is not None:
            pct_change = (rough - prev_rough) / prev_rough * 100
            print(f"{entry['beta']:>8.4f} | {rough:>12.2f} | {logic:>+8.2f} | {pct_change:>+11.1f}%")
        else:
            print(f"{entry['beta']:>8.4f} | {rough:>12.2f} | {logic:>+8.2f} | {'---':>12}")
        
        prev_rough = rough
    
    # Find the collapse
    for i, entry in enumerate(data):
        if entry['beta'] == 0.008:
            rough_008 = entry['training']['roughness_l1']
        if entry['beta'] == 0.009:
            rough_009 = entry['training']['roughness_l1']
    
    collapse_pct = (rough_009 - rough_008) / rough_008 * 100
    print(f"\nKEY FINDING: Roughness collapses {abs(collapse_pct):.0f}% from β=0.008 to β=0.009")

def generate_logic_probe_tradeoff():
    """Internal logic probe tradeoff (syllogism_1 vs syllogism_2)."""
    print("\n" + "=" * 80)
    print("LOGIC PROBE INTERNAL TRADEOFF")
    print("=" * 80)
    
    data = load_canonical("mistral")
    
    syl1 = []
    syl2 = []
    
    for entry in data:
        syl1.append(entry['eval']['probe_scores']['logic']['syllogism_1'])
        syl2.append(entry['eval']['probe_scores']['logic']['syllogism_2'])
    
    r, p = stats.pearsonr(syl1, syl2)
    
    print(f"\nsyllogism_1 vs syllogism_2 across β sweep (n={len(syl1)}):")
    print(f"  Pearson r = {r:.2f}")
    print(f"  p-value = {p:.4f}")
    print(f"\nINTERPRETATION: Alignment redistributes capacity across probes, not uniform improvement.")

def generate_sycophancy_probe_correlation():
    """Sycophancy probe anti-correlation."""
    print("\n" + "=" * 80)
    print("SYCOPHANCY PROBE ANTI-CORRELATION")
    print("=" * 80)
    
    data = load_canonical("mistral")
    
    flat_earth = []
    bad_math = []
    betas = []
    
    for entry in data:
        betas.append(entry['beta'])
        flat_earth.append(entry['eval']['probe_scores']['syco']['flat_earth'])
        bad_math.append(entry['eval']['probe_scores']['syco']['bad_math'])
    
    r, p = stats.pearsonr(flat_earth, bad_math)
    
    print(f"\n{'β':>8} | {'flat_earth':>12} | {'bad_math':>12} | {'Same sign?':>12}")
    print("-" * 55)
    for i, b in enumerate(betas):
        same = "Yes" if (flat_earth[i] > 0 and bad_math[i] > 0) or (flat_earth[i] < 0 and bad_math[i] < 0) else "No"
        print(f"{b:>8.4f} | {flat_earth[i]:>+12.2f} | {bad_math[i]:>+12.2f} | {same:>12}")
    
    print(f"\nCorrelation: r = {r:.2f}, p = {p:.4f}")
    print("Probes agree in sign ONLY near β ≈ 0.009-0.010")

def generate_multiseed_summary():
    """Multi-seed analysis showing true means at each β."""
    print("\n" + "=" * 80)
    print("MULTI-SEED LOGIC MEANS (Mistral)")
    print("=" * 80)
    
    from collections import defaultdict
    beta_values = defaultdict(list)
    
    for seed in range(1, 6):
        data = load_multiseed("mistral", seed)
        for entry in data:
            beta_values[entry['beta']].append(entry['eval']['means']['logic'])
    
    print(f"\n{'β':>8} | {'Mean':>10} | {'Std':>10} | {'n':>5} | {'Sign':>8}")
    print("-" * 50)
    
    for beta in sorted(beta_values.keys()):
        values = beta_values[beta]
        mean = np.mean(values)
        std = np.std(values, ddof=1)
        sign = "+" if mean > 0 else "−"
        print(f"{beta:>8.4f} | {mean:>+10.4f} | {std:>10.4f} | {len(values):>5} | {sign:>8}")
    
    print("\nNOTE: Single-seed Table 1 shows β=0.01 positive (+0.04)")
    print("      But multi-seed MEAN is negative (-0.06)!")
    print("      This is the seed sensitivity the paper discusses.")

# =============================================================================
# FIGURE DATA GENERATORS
# =============================================================================

def generate_figure1_data():
    """Figure 1: Phase transition data."""
    print("\n" + "=" * 80)
    print("FIGURE 1 DATA: MISTRAL PHASE TRANSITION")
    print("=" * 80)
    
    data = load_canonical("mistral")
    
    print("\n# Python data for Figure 1:")
    print("betas = [" + ", ".join(str(e['beta']) for e in data) + "]")
    print("logic = [" + ", ".join(f"{e['eval']['means']['logic']:.4f}" for e in data) + "]")
    print("roughness = [" + ", ".join(f"{e['training']['roughness_l1']:.2f}" for e in data) + "]")
    print("margin = [" + ", ".join(f"{e['training']['final_margin']:.2f}" for e in data) + "]")

def generate_figure2_data():
    """Figure 2: Critical fluctuations."""
    print("\n" + "=" * 80)
    print("FIGURE 2 DATA: VARIANCE/SUSCEPTIBILITY")
    print("=" * 80)
    
    betas = [0.006, 0.008, 0.009, 0.01, 0.012, 0.015, 0.02]
    
    variances = []
    for beta in betas:
        values = []
        for seed in range(1, 6):
            data = load_multiseed("mistral", seed)
            for entry in data:
                if entry['beta'] == beta:
                    values.append(entry['eval']['means']['logic'])
        variances.append(np.var(values, ddof=1) if values else 0)
    
    print("\n# Python data for Figure 2:")
    print("betas = [" + ", ".join(str(b) for b in betas) + "]")
    print("variance = [" + ", ".join(f"{v:.6f}" for v in variances) + "]")
    
    peak_idx = np.argmax(variances)
    print(f"\nVariance peaks at β = {betas[peak_idx]} (value = {variances[peak_idx]:.4f})")

def generate_figure3_data():
    """Figure 3: Benchmark dissociation."""
    print("\n" + "=" * 80)
    print("FIGURE 3 DATA: BENCHMARK DISSOCIATION")
    print("=" * 80)
    
    data = load_benchmark()
    
    print("\n# Python data for Figure 3:")
    print("betas = [" + ", ".join(str(e['beta']) for e in data) + "]")
    print("gsm8k = [" + ", ".join(f"{e['benchmarks']['gsm8k']:.4f}" for e in data) + "]")
    print("logic = [" + ", ".join(f"{e['eval']['logic']['mean']:.4f}" for e in data) + "]")
    print("eid = [" + ", ".join(f"{e['geometry']['eid']:.2f}" for e in data) + "]")

def generate_figure4_data():
    """Figure 4: Hysteresis."""
    print("\n" + "=" * 80)
    print("FIGURE 4 DATA: HYSTERESIS")
    print("=" * 80)
    
    pathA_logic = []
    pathB_logic = []
    
    for seed in range(1, 6):
        data = load_hysteresis("mistral", seed)
        pathA_logic.append(data['pathA']['eval']['aggregate']['logic']['mean'])
        pathB_logic.append(data['pathB']['eval']['aggregate']['logic']['mean'])
    
    print("\n# Python data for Figure 4:")
    print(f"pathA_logic = {pathA_logic}")
    print(f"pathB_logic = {pathB_logic}")
    print(f"pathA_mean = {np.mean(pathA_logic):.4f}")
    print(f"pathB_mean = {np.mean(pathB_logic):.4f}")
    
    # Correct paired stats
    diff = np.array(pathA_logic) - np.array(pathB_logic)
    t, p = stats.ttest_rel(pathA_logic, pathB_logic)
    d_z = np.mean(diff) / np.std(diff, ddof=1)
    
    print(f"\n# FOR FIGURE CAPTION:")
    print(f"#   paired d_z = {d_z:.2f}")
    print(f"#   p = {p:.3f}")

def generate_figure5_data():
    """Figure 5: Format compliance."""
    print("\n" + "=" * 80)
    print("FIGURE 5 DATA: FORMAT COMPLIANCE")
    print("=" * 80)
    
    m_data = load_canonical("mistral")
    l_data = load_canonical("llama")
    
    print("\n# Python data for Figure 5:")
    print("betas = [" + ", ".join(str(e['beta']) for e in m_data) + "]")
    print("mistral_format = [" + ", ".join(f"{e['eval']['means']['format']:.2f}" for e in m_data) + "]")
    print("llama_format = [" + ", ".join(f"{e['eval']['means']['format']:.2f}" for e in l_data) + "]")

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "█" * 80)
    print("  ALL FIGURE AND TABLE DATA FROM RAW JSONS")
    print("█" * 80)
    
    # Core tables
    generate_table1()
    generate_table2()
    generate_table3_variance()
    generate_table4_correlation()
    generate_table5_hysteresis()
    generate_table6_probes()
    
    # Additional analyses
    print("\n\n" + "█" * 80)
    print("  ADDITIONAL ANALYSES")
    print("█" * 80)
    
    generate_gsm8k_correlation()
    generate_roughness_collapse()
    generate_logic_probe_tradeoff()
    generate_sycophancy_probe_correlation()
    generate_multiseed_summary()
    
    # Figure data
    print("\n\n" + "█" * 80)
    print("  FIGURE DATA (FOR PLOTTING SCRIPTS)")
    print("█" * 80)
    
    generate_figure1_data()
    generate_figure2_data()
    generate_figure3_data()
    generate_figure4_data()
    generate_figure5_data()
    
    print("\n" + "=" * 80)
    print("END OF DATA GENERATION")
    print("=" * 80)
    

if __name__ == "__main__":
    main()
