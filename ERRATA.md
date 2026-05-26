# Errata: Corrections from Submitted Version

1. **LoRA configuration:** The submitted paper states LoRA r=8, alpha=16 throughout. The canonical sweep experiments (Groups A-C, E-G) actually used r=16, alpha=32. Only the hysteresis experiments (Group D) and rebuttal-era experiments used r=8, alpha=16. The camera-ready corrects this and notes which configuration applies to which experiment group. See HARDWARE.md for details.

2. **Effective batch size:** The submitted paper states "batch size 4" with "gradient accumulation 8 (effective batch size 32)." The actual code uses per_device_train_batch_size=1 with gradient_accumulation_steps=8, giving effective batch size 8. Corrected in camera-ready.

3. **Logic hysteresis:** The submitted paper reports logic path dependence (p=0.032, d_z=1.45) from the original A-vs-B comparison. The matched-duration Path C control (run during rebuttal) shows this was a training-duration confound: logic shows no significant path dependence under matched controls (p=0.66). Arithmetic (p=0.002) and format (p=0.003) show genuine path dependence. The camera-ready reports the corrected finding. See data/hysteresis_matched/ for the control experiment data.
