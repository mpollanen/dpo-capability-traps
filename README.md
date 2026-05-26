# Reproducibility Archive

**Paper:** "Capability Traps in DPO" (ICML 2026)

## Repository Structure

```
data/
  canonical/         - 13-point beta sweep for Mistral, LLaMA, Qwen (Group A)
  multiseed/         - 5-seed sweeps near critical beta (Group B)
  hysteresis/        - Original Path A/B hysteresis, Jan 2026 (Group D)
  hysteresis_matched/- Path C matched-duration control + rerun, Mar 2026
  longrun/           - 1000-step validation sweep, Mar 2026
  ablations/         - Learning rate stress test (Group C1)
  validation/        - Generation-based format validation (Group C2)
  associative/       - Associative logic scan (Group F)
  benchmarks/        - GSM8K, ARC, EID sweep (Group G)
  generalization/    - Qwen targeted probe (Group E)
  expanded_probes/   - 26-probe expanded evaluation, Apr 2026
  expanded_probes_multiseed/ - 3-seed stability for expanded probes
  prontoqa/          - ProntoQA benchmark evaluation

scripts/             - All training and evaluation scripts
figures/             - Figure generation scripts
analysis/            - Data analysis and table generation
protocols/           - Experimental protocol documentation
environment/         - Python requirements
```

See HARDWARE.md for which experiments ran on which hardware.
See ERRATA.md for corrections from the submitted version.
