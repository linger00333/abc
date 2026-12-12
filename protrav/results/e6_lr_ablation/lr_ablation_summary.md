# EF-Elev-ROS Seed-307 LR Schedule & Weight-Decay Controlled Ablation

> Date: 2026-12-11 | Split: `block60` (`train=2,466`, `val=542`, `test=543`) | Precision: FP32

## 1. Comparison Table (Seed 307, `T_scalar` fitted on `block60_val`)

| Run Tag | Scheduler / WD | Best Ep (`val_MAE`) | Clean MAE (cm) | Clean NLL | Clean `ECE_cdf` | Clean CRPS (cm) | `Ovf_AUROC` | `pitch ±2°` MAE | `pitch ±3°` MAE | `pitch ±5°` MAE (NLL) | `roll ±5°` MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ef_elev_const_s307` | `constant`, `wd=1e-4` | 5 (`0.7811`) | **1.5300** | 2.4831 | 0.0142 | 1.1315 | 0.9517 | **1.6185** | **1.7079** | 2.4119 (3.0173) | **1.5611** |
| `ef_elev_cos_s307` | `cosine` (`warmup 1ep -> 0.01x`), `wd=1e-4` | 6 (**`0.7566`**) | 1.5854 | **2.4626** | **0.0084** | 1.1472 | **0.9635** | 1.6398 | 1.7310 | **2.2959 (2.9779)** | 1.6145 |
| `ef_elev_onecycle_wd1e3_s307` | `onecycle`, `wd=1e-3` | 7 (`0.7814`) | 1.5377 | 2.4645 | 0.0092 | **1.1171** | 0.9392 | 1.6244 | 1.7151 | 2.3668 (2.9845) | 1.5987 |
| `roadbev_mono_s307` (ref) | `OneCycleLR`, `wd=1e-4` | 15 (`0.7787`) | **1.4652** | **2.4224** | 0.0095 | **1.0664** | **0.9756** | **1.5807** | **1.6906** | 2.3080 (3.0251) | **1.5130** |

## 2. Key Findings

1. **Early peaking is NOT caused by missing LR decay**: All three `EF-Elev-ROS` runs peak at epochs `5–7` (`0.757–0.781 cm` val MAE), because `EF-Elev-ROS` learns the entire 2D→BEV cross-attention & AFS geometry from scratch on `2,466` frames (whereas `RoadBEV-mono+Aug` starts with calibrated explicit projection).
2. **Probabilistic calibration & `±5°` pitch**: `cosine` and `onecycle+wd1e-3` consistently improve clean NLL (`2.4831 → 2.4626/2.4645`), `ECE_cdf` (`0.0142 → 0.0084/0.0092`), and `pitch ±5°` NLL (`3.0173 → 2.9779/2.9845`), with `cosine` beating `roadbev_mono_s307` at `pitch ±5°` (`2.2959 vs 2.3080 cm`, NLL `2.9779 vs 3.0251`).
3. **Clean MAE stays ~1.53–1.59 cm**: Neither LR decay nor `wd=1e-3` closes the ~0.06 cm clean gap to `RoadBEV-mono+Aug` when training from random BEV-head initialization; this strongly motivates proceeding to **Stage B (E7: `data1` transfer initialization)** rather than spending 3× GPU hours retraining E6 with a different LR schedule.
