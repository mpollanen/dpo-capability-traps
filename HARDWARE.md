# Hardware and Configuration Log

## Phase 1: Canonical experiments (January 2026)
- Machine: GCP g2-standard-4, northamerica-northeast2-a
- GPU: NVIDIA L4 x1 (24GB VRAM)
- Config: LoRA r=16, alpha=32, batch=1, grad_accum=8, 4-bit NF4
- Experiments: Groups A, B, C, E, F, G (canonical sweeps, multiseed, ablations, associative scans, benchmarks)

## Phase 2: Hysteresis experiments (January 2026)
- Machine: Same GCP g2-standard-4
- GPU: NVIDIA L4 x1
- Config: LoRA r=8, alpha=16, batch=1, grad_accum=8, 4-bit NF4
- Experiments: Group D (hysteresis Path A/B, 5 seeds Mistral, 2 seeds LLaMA)

## Phase 3: Rebuttal experiments (March 2026)
- Machine: RunPod L40S (48GB VRAM)
- Config: LoRA r=8, alpha=16 (matching Phase 2 hysteresis script)
- Experiments: Path C matched-duration control (5 seeds), 1000-step validation sweep (7 beta values)
- Data: data/hysteresis_matched/, data/longrun/

## Phase 4: Expanded probe experiments (April 2026)
- Machine: RunPod L4 (24GB VRAM)
- Config: LoRA r=16, alpha=32 (matching Phase 1 canonical script)
- Experiments: 26-probe expanded evaluation, 3-seed multi-seed stability, ProntoQA validation
- Data: data/expanded_probes/, data/expanded_probes_multiseed/, data/prontoqa/

## Software (all phases)
- Python 3.11
- torch 2.4.1+cu124
- trl 0.12.2
- transformers 4.46.3
- peft 0.18.1
- bitsandbytes (4-bit NF4 quantization)
