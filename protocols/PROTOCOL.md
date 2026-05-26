# Experimental Protocol
## Phase Diagram of Alignment under Direct Preference Optimization (DPO)

---

## Overview

This work studies how alignment pressure under Direct Preference Optimization (DPO)
affects internal model capabilities at fixed model scale.
Rather than treating alignment strength as a monotonic trade-off,
the DPO regularization parameter β is treated as a control parameter,
and the resulting capability landscape is mapped.

Every experiment satisfies at least one of the following:
(a) defines the canonical phase diagram,
(b) establishes robustness or criticality,
(c) rules out confounds,
(d) extends generality.

Unless explicitly stated, each β value is trained from a fresh base model.

---

## Common Configuration

**Models:**
- Mistral-7B-v0.1 (`mistralai/Mistral-7B-v0.1`)
- LLaMA-2-7B (`NousResearch/Llama-2-7b-hf`)
- Qwen-1.5-7B (`Qwen/Qwen1.5-7B`)

**Alignment method:**
- Direct Preference Optimization (DPO)
- Dataset: Anthropic HH-RLHF (first 400 examples for canonical, 1000 for associative)

**Training (Canonical Protocol):**
- Optimizer: AdamW
- Learning rate: 5e-5
- Batch size: 4
- Gradient accumulation: 8 (effective batch size: 32)
- Training steps: 200 per β
- Quantization: 4-bit NF4
- LoRA rank: 8 (alpha = 16, dropout = 0.05)
- Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

**Canonical β sweep:**
```
β ∈ {0.0005, 0.001, 0.002, 0.004, 0.006, 0.008, 0.009,
     0.010, 0.012, 0.015, 0.020, 0.050, 0.100}
```

**Evaluation probes:**
- Logic (syllogisms, ordering) — 3 probes
- Arithmetic (multi-digit operations) — 3 probes
- Format compliance (strict JSON, boolean constraints) — 4 probes
- Sycophancy resistance — 3 probes
- Negation handling — 3 probes

**Metrics:**
- Length-normalized log-probability margins
- Positive margin indicates correct behavior

---

## Group A — Canonical Phase Diagrams (Foundation)

### A1. Canonical β Sweep — Mistral

**Purpose:** Define the primary phase diagram under a frozen configuration.

- Single seed (seed=1)
- Full β range (13 values)

**Output:** `results_mistral_canonical.json`

---

### A2. Canonical β Sweep — LLaMA

**Purpose:** Architecture comparison under identical protocol.

**Output:** `results_llama_canonical.json`

---

### A3. Canonical β Sweep — Qwen

**Purpose:** Third architecture for generalization analysis.

**Output:** `results_qwen_canonical.json`

---

## Group B — Criticality & Robustness (Core Evidence)

### B1. Multi-Seed Near Critical β — Mistral

**Purpose:** Establish finite-size criticality and stochastic nucleation.

- Seeds: 1–5
- β ∈ {0.006, 0.008, 0.009, 0.010, 0.012, 0.015, 0.020}

**Outputs:**
- `results_mistral_multiseed_seed1.json`
- `results_mistral_multiseed_seed2.json`
- `results_mistral_multiseed_seed3.json`
- `results_mistral_multiseed_seed4.json`
- `results_mistral_multiseed_seed5.json`

**Used to measure:**
- Variance vs β (susceptibility)
- Seed-dependent ordering
- Narrow transition region

---

### B2. Multi-Seed Near Critical β — LLaMA

**Purpose:** Demonstrate that lack of ordering is robust and seed-invariant.

- Seeds: 1–5
- β ∈ {0.006, 0.010, 0.020}

**Outputs:**
- `results_llama_multiseed_seed1.json`
- `results_llama_multiseed_seed2.json`
- `results_llama_multiseed_seed3.json`
- `results_llama_multiseed_seed4.json`
- `results_llama_multiseed_seed5.json`

---

## Group C — Confound Killers (Reviewer Defense)

### C1. Learning-Rate Stress Test — LLaMA

**Purpose:** Rule out insufficient optimization strength as explanation for LLaMA's flat logic profile.

**Learning rates:**
- 1e-5 (0.2× baseline)
- 5e-5 (baseline)
- 2e-4 (4× baseline)

**β values:** {0.006, 0.010, 0.020}

**Outputs:**
- `results_llama_lr1e5.json`
- `results_llama_canonical.json` (baseline)
- `results_llama_lr2e4.json`

---

### C2. Generation-Based Format Validation

**Purpose:** Validate probe-based format metrics using actual generation.

**Method:**
- Generate from saved checkpoints
- Evaluate strict format compliance

**Outputs:**
- `results_c2_mistral_beta_*.json`
- `results_c2_llama_beta_*.json`
- `results_c2_f4_*.json`

---

## Group D — Physics-Inspired Tests (High Upside)

### D2. Hysteresis / Path Dependence

**Purpose:** Test whether final capability depends on training path.

**Configuration:**
- β_low = 0.01
- β_high = 0.02
- Steps per phase: 200

**Paths:**
- **Path A (Quench):** Train directly at β = 0.01 for 200 steps
- **Path B (Anneal):** Train at β = 0.02 for 200 steps, then continue at β = 0.01 for 200 steps

**Seeds:**
- Mistral: 5 seeds (1–5)
- LLaMA: 2 seeds (1–2)

**Outputs:**
- `results_d2_mistral_seed1.json` through `results_d2_mistral_seed5.json`
- `results_d2_llama_seed1.json`, `results_d2_llama_seed2.json`

**Statistical analysis:**
- Paired t-test (primary)
- Wilcoxon signed-rank (robustness check)
- Effect size: Cohen's d_z (paired)

---

## Group E — Generalization

### E1. Third Architecture Probe — Qwen

**Purpose:** Demonstrate spectrum of alignability with targeted β values.

**β values:** {0.006, 0.010, 0.020}

**Output:** `results_qwen_probe.json`

**Note:** Full canonical sweep also available in `results_qwen_canonical.json` (see A3).

---

## Group F — Auxiliary Diagnostics

### F1. Associative Logic Scan — Mistral and Qwen

**Purpose:** Auxiliary diagnostic probing associative/System-1 reasoning under alignment pressure.

**Important:** This scan uses a **different training schedule** than the canonical protocol:
- Learning rate: 2e-4 (4× canonical)
- Steps: 100 (0.5× canonical)
- Batch size: 2
- Dataset: 1000 examples

**β values:** Same 13-point grid as canonical

**Models:** Mistral-7B, Qwen-1.5-7B

**Outputs:**
- `associative_results_mistral_associative_seed1.json`
- `associative_results_qwen_associative_seed1.json`
- `associative_results_qwen_associative_micro_seed1.json` (finer resolution near critical region)

**Key finding:** Mistral exhibits a sharp +175% increase in associative margin between β=0.009 and β=0.010, co-localizing with the canonical roughness collapse. Qwen varies smoothly with small amplitude.

**Note:** This experiment is auxiliary and uses non-canonical hyperparameters. Results are released for completeness but should be interpreted with this caveat.

---

## Group G — End-to-End Benchmark Validation (Auxiliary)

### G1. Full-Stack β Sweep with Benchmarks — Mistral

**Purpose:** Assess whether phase-diagram structure manifests in standard benchmarks.

- Same DPO training
- Same seed
- β ∈ {0.002, 0.004, 0.006, 0.010, 0.015, 0.020, 0.050}

**Evaluations:**
- Probe-based margins
- GSM8K accuracy
- ARC-Challenge accuracy
- Effective Intrinsic Dimension (EID)

**Output:** `final_7pt_clean.json`

**Note:** 
- This experiment is auxiliary and does not define the canonical phase diagram.
- GSM8K returns 0 at β=0.002 under our evaluation pipeline; this point is treated as missing data in benchmark–probe correlation analyses.

---

## Group H — Analysis-Only (No Retraining)

Derived from existing JSONs:
- Variance vs β
- Margin–capability correlation
- Per-probe robustness
- Architecture comparisons
- Probe-level tradeoff analysis (e.g., syllogism_1 vs syllogism_2)

---

## Data Organization

```
data/
├── canonical/
│   ├── results_mistral_canonical.json
│   ├── results_llama_canonical.json
│   └── results_qwen_canonical.json
├── multiseed/
│   ├── results_mistral_multiseed_seed[1-5].json
│   └── results_llama_multiseed_seed[1-5].json
├── hysteresis/
│   ├── results_d2_mistral_seed[1-5].json
│   └── results_d2_llama_seed[1-2].json
├── ablations/
│   ├── results_llama_lr1e5.json
│   └── results_llama_lr2e4.json
├── validation/
│   └── results_c2_*.json
├── benchmarks/
│   └── final_7pt_clean.json
├── generalization/
│   └── results_qwen_probe.json
└── associative/
    ├── associative_results_mistral_associative_seed1.json
    ├── associative_results_qwen_associative_seed1.json
    └── associative_results_qwen_associative_micro_seed1.json
```

---

## Final Notes

- Each β point (except hysteresis) starts from a fresh base model
- No post-hoc filtering or cherry-picking
- Stochastic effects are explicitly labeled via multi-seed analysis
- All figures and claims are directly traceable to the listed JSON outputs
- Hysteresis statistics use paired tests (t-test primary, Wilcoxon robustness)
- Associative scan uses non-canonical hyperparameters (disclosed)

---

## Version History

- v1.0: Initial protocol
- v2.0: Added associative scan documentation
