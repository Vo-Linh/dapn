# DAPN Ablation Study — Configs

Paper-faithful ablation configs for **dapn.pdf** ("Regularising the Segmentation
Feature Manifold: Dynamic Anchor Prototypes for VHR Remote Sensing"), the
**supervised** DAPN method (decode-head mixin), NOT the semi-supervised
STIC_semi / `DAPCN_SSL` track.

Objective (Eq. 8):
`L = L_CE + λ_bnd·L_bnd + λ_dapg·L_DAPG`, with
`L_DAPG (Eq. 3) = L_intra + λ_inter·L_inter + λ_quality·L_quality`.

**Protocol** (Sec 4.1, all rows identical): UNetFormer host (ResNeXt101 encoder),
OEM `train_1500_fixed.txt` / `val_2000_fixed.txt`, 40k iters, AdamW lr 6e-5 /
wd 0.01, poly 0.9 + 1500 warmup, crop 512. DAPN defaults: λ_bnd=0.30,
λ_dapg=0.10, K'=64, τ=0.10, T=3, Xavier init, quality gate ON.

All configs inherit `_base_dapn.py` (= the **full/default DAPN**) and override
exactly one knob. Train the base once; it is the shared "default" row of all
three tables.

## Table 3 — loss components (Sec 4.3)
| Row | Config | L_CE | L_DAPG | L_bnd |
|-----|--------|:----:|:------:|:-----:|
| 1 | `t3_ce.py` | ✓ | | |
| 2 | `t3_bnd.py` | ✓ | | ✓ |
| 3 | `t3_dapg.py` | ✓ | ✓ | |
| 4 (full) | `_base_dapn.py` | ✓ | ✓ | ✓ |

## Table 2 — internal L_DAPG terms, cumulative (Sec 4.3; CE + L_bnd always on)
| Row | Config | L_intra | L_inter | L_quality |
|-----|--------|:-------:|:-------:|:---------:|
| 1 | `t2_intra.py` | ✓ | | |
| 2 | `t2_intra_inter.py` | ✓ | ✓ | |
| 3 (full) | `_base_dapn.py` | ✓ | ✓ | ✓ |

`L_inter` = `dapg_loss.lambda_inter` (0/0.5); `L_quality` (the log-barrier loss
term) = `dapg_loss.lambda_quality` (0/0.1). The forward-path quality **gate**
(`use_quality_gate=True`) stays on in every row — Table 2 ablates the loss term,
per Sec 3.2.

## Table 1 — DA hyper-parameters (Sec 4.2), one variable, other at default
EM iterations T (`dynamic_anchor.num_iters`): `t1_T1`, `t1_T2`, **T3 = base**, `t1_T5`.
Prototype count K' (`dynamic_anchor.max_groups`): `t1_K16`, `t1_K32`, **K64 = base**, `t1_K128`.

## Run
```bash
cd /home/ubuntu/SatelliteImageSegSupevised   # supervised repo on the box
V=.venv/bin/python
$V tools/train.py configs/unetformer/ablation_dapn/_base_dapn.py    # full/default (shared row)
$V tools/train.py configs/unetformer/ablation_dapn/t3_ce.py         # ... each child
```
13 distinct runs total (base + 11 children; base covers all three "default"
rows). Each ≈ full 40k-iter training.

## Integrity note
Table 2 of the paper reports the quality term `L_quality` *helping* (+0.36 mIoU).
Independent measurement on the sibling `DAPCN_SSL` checkpoint found the quality
gate **saturated (q≡1.0, filters nothing)** because the `−log(q)` log-barrier
rewards driving q→1. These configs run the ablation *honestly*; the measured
`t2_intra_inter` → full delta may not reproduce the paper's +0.36. See memory
`dapcn-proto-correction-kills-selftraining` / `dapcn-prototype-collapse-verified`.

These configs are a clean, paper-faithful set. The pre-existing
`configs/unetformer/ablation/` dir deviates from dapn.pdf (K'=32, λ_bnd=0.15,
ema_decay=0.9, lr=3e-5, 60k–80k iters) and should not be mixed with this set.
