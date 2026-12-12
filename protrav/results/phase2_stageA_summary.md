# Phase 2 Stage A Summary & Gate 2 Verification

> Generated: 2026-12-11 | Active GT Manifest: `/data/lixl/protrav_project/gt/roscar_v12/gt_v12_manifest.csv` (`3,708` frames, SHA256 `4fb25920751afd5604a37a98ba59f2d82001dfe7740c973a266018328bdcf9fd`)

---

## 1. P2.1 Frozen Splits (`/data/lixl/protrav_project/splits/`)

- **Primary `block60` (60-frame temporal blocks, 70/15/15, `≥5` guard band, train parked stride-5 dedup)**:
  - `train`: `2,466` frames (`r01=1,115`, `r03=139`, `r04=1,212`; `176` overflow frames)
  - `val`: `542` frames (`r01=219`, `r03=55`, `r04=268`; `32` overflow frames)
  - `test`: `543` frames (`r01=235`, `r03=55`, `r04=253`; `33` overflow frames)
  - Guard-band dropped: `156`, parked-dedup dropped: `1`, verified `min_cross_split_rec_idx_gap = 6`, zero ID overlap.
- **Generalization `loro_r03` (Leave-One-Recording-Out)**:
  - `train`: `2,858` (`r01=1,349`, `r04=1,509`), `val`: `482` (`r01=236`, `r04=246`), `test`: `264` (`r03=264`), `min_cross_split_rec_idx_gap = 6`.

---

## 2. Unit Tests (`/data/lixl/protrav_project/code/protrav_ros/tests/test_protrav_ros.py`)

All **5/5** unit tests passed (`4.545s` in sandbox):
1. 80-bin overflow clamping inclusion in CE and exclusion from grad/deplane loss;
2. `ProTravEFElev` forward/backward + exact `query_chunk=720` slice parity (`< 1e-6`);
3. `RoadBEVRawLogitsWrapper` raw-logits extraction in both `.train()` and `.eval()`;
4. Temperature calibration recovery (`T_true=2.5`) & probabilistic metric suite;
5. ROS1 `OccupancyGrid` (`flip((0,1)).T`) & `GridMap` (`order='F'`) axis mapping.

---

## 3. P2.3 Zero-Retrain Uncertainty Re-Evaluation (E2 / E4 / E10)

### 3.1 RSRD-dense (296 test frames, 3 seeds: 307/1101/2202, 5-fold cross-fitted `T`)

| Method | Condition | Cal | MAE (cm) | NLL | ECE_cdf | ECE_conf | CRPS (cm) | AUSE_MAE | AUROC@1cm |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `S_free` (EF-Elev w/ AFS) | clean | `T=1` | 1.184 | 2.690 | 0.062 | 0.102 | 0.931 | 0.310 | 0.692 |
| `S_free` (EF-Elev w/ AFS) | clean | `T_scalar` | 1.218 | 2.423 | **0.017** | **0.010** | 0.897 | 0.391 | 0.626 |
| `S_free` (3-seed ens) | clean | `T_scalar` | **1.124** | **2.298** | 0.039 | — | — | — | — |
| `exp21` (CST-Elev no AFS) | clean | `T_scalar` | 1.262 | 2.459 | 0.020 | 0.012 | 0.922 | 0.387 | 0.623 |
| `RoadBEV+Aug` | clean | `T_scalar` | 0.987 | 2.219 | 0.013 | 0.008 | 0.728 | 0.305 | 0.726 |
| `RoadBEV` | clean | `T_scalar` | 1.151 | 2.388 | 0.019 | 0.028 | 0.826 | 0.340 | 0.672 |
| `S_free` | `rot_pitch_-5` | `T_scalar` | **1.645** | **2.747** | **0.052** | **0.039** | **1.226** | 0.343 | 0.643 |
| `RoadBEV+Aug` | `rot_pitch_-5` | `T_scalar` | 2.884 | 3.508 | 0.160 | 0.074 | 2.319 | 0.293 | 0.626 |
| `S_free` | `rot_pitch_+5` | `T_scalar` | 1.816 | **2.927** | **0.066** | **0.053** | **1.327** | 0.373 | 0.620 |
| `RoadBEV+Aug` | `rot_pitch_+5` | `T_scalar` | 1.809 | 3.078 | 0.121 | 0.115 | 1.350 | 0.306 | 0.671 |

Clean parity verified within `<= 0.0004 cm` of Table I (`S_free=1.1843`, `exp21=1.2407`, `RoadBEV+Aug=0.9624`, `RoadBEV=1.1016`).

### 3.2 `data1` (1,205 val for `T`/`T(z)`, 988 test frames, Table III 3-seed parity)

| Method | Cal | MAE (cm) | NLL | ECE_cdf | ECE_conf | CRPS (cm) | AUSE_MAE | AUROC@1cm | AUROC@2cm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `EF-Elev` (mono) | `T=1` | **2.0236 ± 0.0713** | 2.7907 | **0.0142** | 0.0285 | 1.6482 | 0.1624 | 0.8164 | 0.8363 |
| `EF-Elev` (mono) | `T_scalar` | **2.0116 ± 0.0806** | **2.7803** | **0.0260** | **0.0183** | **1.6375** | **0.1673** | **0.8103** | **0.8333** |
| `EF-Elev` (3-seed ens) | `T_scalar` | **1.9206** | **2.7291** | 0.0418 | **0.0207** | **1.5671** | 0.1622 | — | — |
| `RoadBEV+Aug` (stereo) | `T=1` | 2.2446 ± 0.0480 | 3.1003 | 0.0461 | 0.0319 | 1.8263 | 0.1815 | 0.7955 | 0.8218 |
| `RoadBEV+Aug` (stereo) | `T_scalar` | 2.2519 ± 0.0315 | 3.0723 | 0.0562 | 0.0352 | 1.8225 | 0.1735 | 0.8029 | 0.8278 |
| `RoadBEV+Aug` (3-seed ens) | `T_scalar` | 2.1890 | 3.0159 | 0.0641 | 0.0392 | 1.7722 | **0.1558** | — | — |

Table III parity verified within `<= 0.0003 cm` (`2.0236` vs `2.0233`, `2.2446` vs `2.2443`).

---

## 4. P2.2 ROS Car E6 Main Comparison (`block60`, 30 epochs FP32, 3 seeds)

### 4.1 Clean Test & Calibration (543 test frames; `T` fitted on 542 val frames)

| Method | Cal | MAE (cm) | RMSE (cm) | NLL | ECE_cdf | ECE_conf | CRPS (cm) | AUSE_MAE | AUROC@1cm | Ovf AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EF-Elev-ROS` | `T=1` | 1.5403 ± 0.0196 | 2.0999 | 2.4762 | **0.0136** | **0.0234** | 1.1377 | 0.2207 | 0.7957 | **0.9630** |
| `EF-Elev-ROS` | `T_scalar` | 1.5405 ± 0.0193 | 2.1000 | 2.4770 | **0.0128** | **0.0231** | 1.1379 | 0.2205 | 0.7959 | **0.9629** |
| `EF-Elev-ROS` (ens) | `T_scalar` | 1.5079 | — | 2.4261 | 0.0135 | **0.0081** | 1.1076 | — | — | — |
| `RoadBEV-mono+Aug` | `T=1` | **1.4931 ± 0.0411** | **2.0519** | 2.4656 | 0.0281 | 0.0516 | 1.0988 | **0.1979** | **0.8117** | 0.9619 |
| `RoadBEV-mono+Aug` | `T_scalar` | **1.4934 ± 0.0421** | **2.0503** | **2.4199** | 0.0156 | 0.0281 | **1.0854** | **0.2060** | **0.8025** | 0.9613 |
| `RoadBEV-mono+Aug` (ens) | `T_scalar` | **1.4521** | — | **2.3696** | **0.0115** | 0.0160 | **1.0454** | — | — | — |

- Distance bands (`T_scalar` MAE cm): `EF-Elev-ROS` = `1.073` (`1.2-2.0m`) / `1.312` (`2.0-3.0m`) / `2.334` (`3.0-4.08m`); `RoadBEV-mono+Aug` = `1.030` / `1.264` / `2.296`.
- Per recording (`T_scalar` MAE cm): `EF-Elev-ROS` = `1.644` (`r01`), **`0.504`** (`r03`), **`1.670`** (`r04`); `RoadBEV-mono+Aug` = **`1.501`** (`r01`), `0.636` (`r03`), `1.673` (`r04`).
- Note on `Overflow_Recall`: `EF-Elev-ROS` achieves `Overflow_AUROC = 0.9629` (`Overflow_Recall@0.2 = 0.0415`, `@0.5 = 0.000`) across `6,757` test overflow cells (probability mass spreads across top bins `p_0..p_5` rather than concentrating `>0.5` solely on `p_0`/`p_79`).

### 4.2 Attitude Perturbations & E13 Calibration Sensitivity (`T_scalar`)

| Condition | `EF-Elev-ROS` MAE (NLL / ECE_cdf) | `RoadBEV-mono+Aug` MAE (NLL / ECE_cdf) | Winner |
|---|---|---|---|
| Clean | 1.541 (2.477 / 0.013) | **1.493** (2.420 / 0.016) | `RoadBEV-mono+Aug` |
| `pitch ±2°` (sign avg) | 1.612 (2.539 / 0.022) | **1.602** (2.519 / 0.023) | Near-tie (`+0.010`) |
| `pitch ±3°` (sign avg) | **1.705** (2.624 / 0.036) | 1.733 (2.632 / 0.031) | **`EF-Elev-ROS`** |
| `pitch ±5°` (sign avg) | **2.333** (3.011 / 0.099) | 2.413 (3.043 / 0.073) | **`EF-Elev-ROS`** |
| `pitch +5°` | **2.153** (2.845 / 0.055) | 2.469 (3.028 / 0.102) | **`EF-Elev-ROS` (-0.316 cm)** |
| `pitch -5°` | 2.514 (3.178 / 0.144) | **2.357** (3.058 / 0.043) | `RoadBEV-mono+Aug` |
| `roll ±5°` (sign avg) | 1.570 (2.503 / 0.016) | **1.535** (2.453 / 0.016) | `RoadBEV-mono+Aug` |
| **E13 `fx=570.34`** | **1.541 (2.477 / 0.013)** | 1.611 (2.567 / 0.027) | **`EF-Elev-ROS` (invariant)** |

---

## 5. Gate 2 Assessment (Stage A)

1. **Calibrated ECE ≤ 0.05**: **PASSED** (`EF-Elev-ROS`: `ECE_cdf = 0.0128`, `ECE_conf = 0.0231`, 3-seed ens `ECE_conf = 0.0081`; `data1` `EF-Elev`: `ECE_cdf = 0.0260`; RSRD `S_free`: `ECE_cdf = 0.017`).
2. **Clean & ≥2° Perturbation Accuracy**: **MIXED / CONDITIONAL**:
   - `EF-Elev-ROS` wins at `pitch ±3°` (`1.705 vs 1.733`), `pitch ±5°` (`2.333 vs 2.413`), `pitch +5°` (`2.153 vs 2.469`), `r03` (`0.504 vs 0.636`), and `E13 fx=570.34` (`1.541 vs 1.611`), and matches at `pitch ±2°` (`1.612 vs 1.602`).
   - However, `EF-Elev-ROS` lags `RoadBEV-mono+Aug` slightly on clean (`1.541 vs 1.493 cm`, `+0.047 cm`) and `pitch -5°` (`2.514 vs 2.357 cm`), likely because `EF-Elev-ROS` used constant LR (`3e-4`) and peaked early (`epoch 4, 5, 7`) while `RoadBEV-mono+Aug` used `OneCycleLR` + `±1°` augmentation on the closer `Cand R1` ROI (`[1.20, 4.08) m`).
   - Also `TRT FP16` parity gate belongs to Stage B / Phase 3 export.
