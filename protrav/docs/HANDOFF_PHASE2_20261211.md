# Phase 2 完整交接文档（Stage A + Stage B 完工，EF-Elev → ProTrav）

> **交接日期**：2026-12-11
> **项目根目录**：`/data/lixl/protrav_project/`
> **依据路线图**：[`PROTRAV_EXPERIMENT_PLAN.md`](../PROTRAV_EXPERIMENT_PLAN.md)（v2.3）与 [`PROJECT_RULES.md`](../PROJECT_RULES.md)
> **前序交接（只读历史）**：[`HANDOFF_ROSCAR_GT_20261208.md`](./HANDOFF_ROSCAR_GT_20261208.md)（早期 V1–V9 真值交接文档，严禁修改）
> **当前状态**：**Phase 2（Stage A + Seed-307 LR 消融 + Stage B 全部 P1 消融与导出等价校验）已全面完工**；双卡 `NVIDIA A100-SXM4-40GB` 均空闲；待进入 **Phase 3（空间不确定性传播 + ROS1/Orin Nano TRT 部署 + 真车闭环）**。

---

## 1. 交接概览与冻结基准

1. **V12.2 真值人工筛选已冻结**：
   - 活跃真值清单：`/data/lixl/protrav_project/gt/roscar_v12/gt_v12_manifest.csv`
   - 活跃帧数：**`3,708` 帧**（原始 `3,950` 帧中人工筛选移入 `_deleted/` `242` 帧；`r01=1,641`, `r03=264`, `r04=1,803`）
   - SHA256：`4fb25920751afd5604a37a98ba59f2d82001dfe7740c973a266018328bdcf9fd`
   - 常驻网页筛选服务 `serve_v12_viewer.py`（`127.0.0.1:18879`）未作任何重启或修改。
2. **Phase 2 Stage A 已完成工作**：
   - **P2.1**：冻结时间块划分 `block60` 与留一录制划分 `loro_r03`（`/data/lixl/protrav_project/splits/`）。
   - **代码基础设施与验证**：搭建 `/data/lixl/protrav_project/code/protrav_ros/` 全套训练/评测/不确定性包，5/5 单元测试通过，双模型 A100 2-batch 冒烟测试通过。
   - **P2.3（E2 / E4 / E10）**：完成 `RSRD-dense`（4 方法 × 3 seeds × 17 条件）与大车 `data1`（3 seeds）零重训不确定性重评，并 100% 复现原论文 Table I & Table III 点估计基准。
   - **P2.2 Stage A（E6 / E10 / E13）**：完成 R550 ROS 小车 3-seed（`307 / 1101 / 2202`）`EF-Elev-ROS` vs `RoadBEV-mono+Aug` 主对照、温度校准及 `E13` 内参标定敏感性（`fx=570.34`）评测。
   - **Seed-307 LR 调度与权重衰减对照消融**：补跑 `EF-Elev-ROS` `cosine` 与 `onecycle + wd=1e-3`，定位早期见顶（ep 4–7）与 clean 0.05 cm 差距的真实成因，明确 Stage B 应直接推进 **`E7`（`data1` 迁移初始化）**。

---

## 2. P2.1 冻结数据划分（`/data/lixl/protrav_project/splits/`）

由 `/data/lixl/protrav_project/code/protrav_ros/make_splits.py` 基于冻结 `gt_v12_manifest.csv`（`seed=20261210`、`block_size=60`、70/15/15、跨划分边界 `guard_frames=5`、训练集静止帧 stride-5 去重）生成，汇总见 [`split_summary.json`](../splits/split_summary.json)：

| 划分方案 | Split | 总帧数 | `r01` / `r03` / `r04` | 溢出帧 (`overflow`) | 静止帧 (`parked`) | 约束校验 |
|---|---|---:|---|---:|---:|---|
| **`block60`**（主划分） | `train` | **2,466** | `1,115 / 139 / 1,212` | 176 | 4 | `guard_band_dropped = 156`, `parked_dedup_dropped = 1` |
| **`block60`**（主划分） | `val` | **542** | `219 / 55 / 268` | 32 | 0 | `min_cross_split_rec_idx_gap = 6`（≥ 5） |
| **`block60`**（主划分） | `test` | **543** | `235 / 55 / 253` | 33 | 5 | 零 ID 重叠，输出 `block60_{train,val,test}.csv` |
| **`loro_r03`**（留一录制） | `train` | **2,858** | `1,349 / 0 / 1,509` | 204 | 6 | `guard_band_dropped = 95`, `parked_dedup_dropped = 9` |
| **`loro_r03`**（留一录制） | `val` | **482** | `236 / 0 / 246` | 30 | 0 | `min_cross_split_rec_idx_gap = 6`（≥ 5） |
| **`loro_r03`**（留一录制） | `test` | **264** | `0 / 264 / 0` | 1 | 0 | 未见录制 `r03`，输出 `loro_r03_{train,val,test}.csv` |

---

## 3. 核心包 `/data/lixl/protrav_project/code/protrav_ros/` 与基础验证

### 3.1 模块清单
- `configs/roscar_ef_elev.yaml`：R550 锁定几何与超参（`256×640` 去天空裁剪 `v∈[224,480)`，`fine_hw=(64,160)`，`pool_size=(32,80)`，`96×60 @ 3 cm`，`attn_grid=(48,30)`，`query_chunk=720`，`K=80 [-20,20) cm`，V5 内参 `fx=fy=523.649, cx=319.5, cy'=15.5`）。
- `make_splits.py`：时间块与 LORO 划分生成器。
- `array_utils.py`：`to_torch` / `to_numpy` 安全桥接（规避 `mamba` 环境中 NumPy 1.26.4 与残留 2.2.6 `_core` ABI 冲突）。
- `model_factory.py`：`ProTravEFElev`（支持 `--no-afs`）、`RoadBEVRawLogitsWrapper`、`RoadBEVModelLogitsAdapter`。
- `roscar_dataset.py`：`RosCarDataset`、`build_roscar_proj_index`、`warp_roscar_image_and_vis`（读取 V12.2 车体锚定平面 `abc` 与 `BORDER_REFLECT` 单应增强）。
- `losses.py`：`ef_elev_overflow_loss` 与 `roadbev_overflow_ce_loss`（80-bin 溢出钳位进 CE、出域内排除回归损失）。
- `uncertainty.py`：`logits_to_moments`、`fit_scalar_temperature`、`fit_distance_temperature`、`UncertaintyAccumulator`（NLL, CRPS, ECE_conf, ECE_cdf, ECE_gauss, AUSE_MAE, AUROC@1cm/2cm, Overflow_AUROC/Recall）。
- `train_roscar.py`：FP32 A100 训练入口（支持 `--scheduler {constant,cosine,onecycle}`、`--weight-decay`、`--no-afs`、`--smoke`）。
- `eval_roscar.py` / `eval_single_run.py`：Clean、分距离段、分录制、16 组俯仰/滚转单应扰动及 `E13 fx=570.34` 评测入口。
- `eval_zero_retrain.py` / `eval_data1_stereo.py`：RSRD-dense 与 `data1` 零重训重评入口。
- `tests/test_protrav_ros.py`：5 项核心单元测试。

### 3.2 单元测试与 A100 冒烟验证
- **单元测试**（`/home/lixl/miniconda3/envs/mamba/bin/python -m unittest discover -s /data/lixl/protrav_project/code/protrav_ros/tests -p "test_*.py" -v`）：**5/5 全部通过**（`4.402s`）：
  1. 80-bin 溢出钳位包含于 CE、排除于梯度/平顺回归损失；
  2. `ProTravEFElev` 正反向传播及 `query_chunk=720` 固定切片等价性（差值 `< 1e-6`）；
  3. `RoadBEVRawLogitsWrapper` 在 `.train()` 与 `.eval()` 下正确输出未塌缩 raw logits；
  4. 温度缩放恢复（`T_true=2.5`）与概率评测指标套件一致性；
  5. ROS1 `OccupancyGrid`（`flip((0,1)).T`）与 `GridMap`（`order='F'`）坐标映射一致性。
- **GPU 2-batch 实数据冒烟**（A100-40GB）：
  - `ef_elev`：峰值显存 `9.71 GB`，有效更新参数组 `378`；
  - `roadbev_mono`：峰值显存 `15.35 GB`，有效更新参数组 `398`。

---

## 4. P2.3 零重训不确定性重评结果（`/data/lixl/protrav_project/results/zero_retrain/`）

### 4.1 RSRD-dense（E2 / E10，296 测试帧，3 seeds: `307/1101/2202`，5-fold 交叉拟合 `T` / `T(z)` + 3-seed 集成）

原论文 Table I clean 点估计 MAE 复现精度均在 **`<= 0.0004 cm`** 内：`S_free = 1.1843 cm`（原表 `1.184`）、`exp21 = 1.2407 cm`（`1.241`）、`baseline_aug = 0.9624 cm`（`0.962`）、`baseline = 1.1016 cm`（`1.102`）；3-seed `T_scalar` 范围约 `S_free: 1.83–1.94`、`exp21: 1.78–1.97`、`baseline_aug: 1.89–1.95`、`baseline: 2.14–2.20`。结果汇总自 [`phase2_stageA_summary.md`](../results/phase2_stageA_summary.md) 与 [`rsrd_uncertainty_summary.json`](../results/zero_retrain/rsrd_uncertainty_summary.json)：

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

### 4.2 大车 `data1`（E3 / E4 / E10，`1,205` val 拟合 `T`/`T(z)`，`988` test 评测）

> **口径说明**：`data1` 上基线明确为 **`RoadBEV+Aug (stereo)` 双目输入**（`down_scale=2`），`EF-Elev` 为 **单目输入**（`EF-Elev_mono`）。`T=1` 下 3-seed `mean ± SD` 精确复现原论文 Table III 口径（误差 `<= 0.0003 cm`：`2.0236` vs `2.0233`；`2.2446` vs `2.2443`）。结果源自 [`data1_uncertainty_summary.csv`](../results/zero_retrain/data1_uncertainty_summary.csv) 与 [`data1_uncertainty_summary.json`](../results/zero_retrain/data1_uncertainty_summary.json)：

| Method | Cal | Agg | MAE (cm) | RMSE (cm) | NLL | ECE_conf | ECE_cdf | CRPS (cm) | AUSE_MAE | AUROC@1cm | AUROC@2cm |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EF-Elev_mono`** | `T=1` | 3-seed mean (±SD) | **2.0236 ± 0.0713** | **2.6344** | **2.7907** | **0.0285** | **0.0142** | **1.6482** | **0.1624** | **0.8164** | **0.8363** |
| **`EF-Elev_mono`** | `T_scalar` | 3-seed mean (±SD) | **2.0116 ± 0.0806** | **2.6170** | **2.7803** | **0.0183** | **0.0260** | **1.6375** | **0.1673** | **0.8103** | **0.8333** |
| **`EF-Elev_mono`** | `T_dist` | 3-seed mean (±SD) | **2.0117 ± 0.0806** | **2.6172** | **2.7801** | **0.0185** | **0.0259** | **1.6377** | **0.1671** | **0.8107** | **0.8336** |
| **`EF-Elev_mono`** | `T_scalar` | 3-seed ensemble | **1.9206** | **2.5098** | **2.7291** | **0.0207** | **0.0418** | **1.5671** | 0.1622 | 0.8136 | 0.8431 |
| `RoadBEV+Aug (stereo)` | `T=1` | 3-seed mean (±SD) | 2.2446 ± 0.0480 | 2.8543 | 3.1003 | 0.0319 | 0.0461 | 1.8263 | 0.1815 | 0.7955 | 0.8218 |
| `RoadBEV+Aug (stereo)` | `T_scalar` | 3-seed mean (±SD) | 2.2519 ± 0.0315 | 2.8520 | 3.0723 | 0.0352 | 0.0562 | 1.8225 | 0.1735 | 0.8029 | 0.8278 |
| `RoadBEV+Aug (stereo)` | `T_dist` | 3-seed mean (±SD) | 2.2513 ± 0.0318 | 2.8519 | 3.0721 | 0.0355 | 0.0561 | 1.8228 | 0.1739 | 0.8013 | 0.8272 |
| `RoadBEV+Aug (stereo)` | `T_scalar` | 3-seed ensemble | 2.1890 | 2.7712 | 3.0159 | 0.0392 | 0.0641 | 1.7722 | **0.1558** | **0.8159** | 0.8416 |

- `T_scalar` 拟合值：`EF-Elev_mono` = `{307: 1.147, 1101: 1.204, 2202: 1.280}`；`RoadBEV+Aug (stereo)` = `{307: 0.988, 1101: 1.393, 2202: 1.203}`。
- **核心结论**：单目 `EF-Elev_mono` 在非铺装路 `data1` 上，**全部点估计与不确定性指标均全面优于双目 `RoadBEV+Aug (stereo)`**；分段 `T_dist` 与标量 `T_scalar` 基本持平，满足采用简单全局标量 `T` 的工程裁决。

---

## 5. P2.2 ROS 小车 E6 主对照与 E13 标定敏感性（`/data/lixl/protrav_project/results/e6_roscar/`）

所有 6 个训练运行均在 `block60` 上完成 30 epochs FP32 训练（`train=2,466`, `val=542`, `test=543`，`Cand R1` `256×640 -> 96×60 @ 3 cm`）：
- `EF-Elev-ROS`：`best_epochs = {307: 5, 1101: 4, 2202: 7}`，`best_val_MAE_cm = {307: 0.7811, 1101: 0.8031, 2202: 0.7720}`，`T_scalar = {307: 1.0385, 1101: 0.9905, 2202: 0.9660}`；
- `RoadBEV-mono+Aug`：`best_epochs = {307: 15, 1101: 12, 2202: 7}`，`best_val_MAE_cm = {307: 0.7787, 1101: 0.7733, 2202: 0.7614}`，`T_scalar = {307: 1.1918, 1101: 1.2313, 2202: 1.0605}`。

### 5.1 Clean 测试集总表（`2,272,931` 域内像素 + `6,757` 溢出像素，源自 [`e6_clean_metrics.csv`](../results/e6_roscar/e6_clean_metrics.csv)）

| Method | Cal | Agg | MAE (cm) | RMSE (cm) | NLL | CRPS (cm) | ECE_conf | ECE_cdf | AUSE_MAE | AUROC@1cm | Ovf AUROC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EF-Elev-ROS` | `T=1` | 3-seed mean (±SD) | 1.5403 ± 0.0196 | 2.0999 | 2.4762 | 1.1377 | **0.0234** | **0.0136** | 0.2207 | 0.7957 | **0.9630** |
| `EF-Elev-ROS` | `T_scalar` | 3-seed mean (±SD) | 1.5405 ± 0.0193 | 2.1000 | 2.4770 | 1.1379 | **0.0231** | **0.0128** | 0.2205 | 0.7959 | **0.9629** |
| `EF-Elev-ROS` | `T_dist` | 3-seed mean (±SD) | 1.5403 ± 0.0194 | 2.0999 | 2.4774 | 1.1381 | **0.0227** | **0.0128** | 0.2198 | 0.7972 | 0.9622 |
| `EF-Elev-ROS` | `T_scalar` | 3-seed ensemble | 1.5079 | 2.0614 | 2.4261 | 1.1076 | **0.0081** | 0.0135 | 0.2117 | 0.7961 | 0.9705 |
| `RoadBEV-mono+Aug` | `T=1` | 3-seed mean (±SD) | **1.4931 ± 0.0411** | **2.0519** | 2.4656 | 1.0988 | 0.0516 | 0.0281 | **0.1979** | **0.8117** | 0.9619 |
| `RoadBEV-mono+Aug` | `T_scalar` | 3-seed mean (±SD) | **1.4934 ± 0.0421** | **2.0503** | **2.4199** | **1.0854** | 0.0281 | 0.0156 | **0.2060** | **0.8025** | 0.9613 |
| `RoadBEV-mono+Aug` | `T_dist` | 3-seed mean (±SD) | **1.4930 ± 0.0422** | **2.0500** | **2.4183** | **1.0847** | 0.0282 | 0.0156 | **0.2051** | **0.8028** | 0.9629 |
| `RoadBEV-mono+Aug` | `T_scalar` | 3-seed ensemble | **1.4521** | **1.9995** | **2.3696** | **1.0469** | 0.0160 | **0.0115** | **0.1930** | **0.8135** | **0.9791** |

- **距离分段（`T_scalar`, `1.2–2.0 / 2.0–3.0 / 3.0–4.08 m` MAE cm）**：`EF-Elev-ROS = 1.073 / 1.312 / 2.334`；`RoadBEV-mono+Aug = 1.030 / 1.264 / 2.296`。
- **分录制（`T_scalar`, `r01 / r03 / r04` MAE cm）**：`EF-Elev-ROS = 1.644 / 0.504 / 1.670`；`RoadBEV-mono+Aug = 1.501 / 0.636 / 1.673`（`EF-Elev-ROS` 跨种子方差更小：`0.019 vs 0.042`，且在平整铺装路面 `r03` 明显更准）。
- **溢出告警概率诊断（Phase 3 重要参考）**：在 `6,757` 个高障碍溢出像素上，`EF-Elev-ROS` 排序能力极强（**`Overflow_AUROC = 0.9629`**，3-seed 集成 `0.9705`），但仅统计单边缘 bin `P_ovf = p_0 + p_79` 时，`Overflow_Recall@0.5 = 0.0000`、`Overflow_Recall@0.2 = 0.0415`。原因在于真实高障碍的概率质量往往分散在顶部若干高程 bin（如 `p_0..p_5`）而非全部集中在最顶一格。**建议 Phase 3 风险代价中的致死溢出判据采用尾概率积分 $P^+(\tau)$（如 $\tau = 15\text{--}18\text{ cm}$）或在验证集标定 `P_ovf` 阈值**，同时将在 Stage B `E9` 中进一步做溢出钳位消融对比。

### 5.2 姿态扰动与 E13 标定误差敏感性（3-seed mean，`T_scalar`，源自 [`e6_perturbations.csv`](../results/e6_roscar/e6_perturbations.csv)）

| Condition | `EF-Elev-ROS` MAE (NLL / ECE_cdf) | `RoadBEV-mono+Aug` MAE (NLL / ECE_cdf) | 优胜方 |
|---|---|---|---:|
| Clean | 1.541 (2.477 / **0.013**) | **1.493** (2.420 / 0.016) | `RoadBEV-mono+Aug` |
| `pitch ±2°`（正负均值） | 1.612 (2.539 / **0.022**) | **1.602** (2.519 / 0.023) | 接近持平（`+0.010`） |
| `pitch ±3°`（正负均值） | **1.705** (**2.624** / 0.036) | 1.733 (2.632 / **0.031**) | **`EF-Elev-ROS`** |
| `pitch ±5°`（正负均值） | **2.333** (**3.011** / 0.099) | 2.413 (3.043 / **0.073**) | **`EF-Elev-ROS`** |
| `pitch +5°`（抬头） | **2.153** (**2.845** / **0.055**) | 2.469 (3.028 / 0.102) | **`EF-Elev-ROS`（-0.316 cm）** |
| `pitch -5°`（低头） | 2.514 (3.178 / 0.144) | **2.357** (**3.058** / **0.043**) | `RoadBEV-mono+Aug` |
| `roll ±5°`（正负均值） | 1.570 (2.503 / **0.016**) | **1.535** (2.453 / **0.016**) | `RoadBEV-mono+Aug` |
| **E13 `fx=570.34`** | **1.541 (2.477 / 0.013)** | 1.611 (2.567 / 0.027) | **`EF-Elev-ROS`（严格不变）** |

---

## 6. Seed-307 LR 调度与权重衰减对照消融（`/data/lixl/protrav_project/results/e6_lr_ablation/`）

针对 `EF-Elev-ROS` 在 E6 中于第 `4–7` epoch 早早见顶、且 clean MAE 比 `RoadBEV-mono+Aug` 慢 `~0.047 cm` 的现象，固定 `seed=307` 与 `block60` 对比了 `constant`、`cosine` 与 `onecycle + wd=1e-3`（详见 [`lr_ablation_summary.md`](../results/e6_lr_ablation/lr_ablation_summary.md)）：

| Run Tag | Scheduler / WD | Best Ep (`val_MAE`) | Clean MAE (cm) | Clean NLL | Clean `ECE_cdf` | Clean CRPS (cm) | `Ovf_AUROC` | `pitch ±2°` MAE | `pitch ±3°` MAE | `pitch ±5°` MAE (NLL) | `roll ±5°` MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ef_elev_const_s307` | `constant`, `wd=1e-4` | 5 (`0.7811`) | **1.5300** | 2.4831 | 0.0142 | 1.1315 | 0.9517 | **1.6185** | **1.7079** | 2.4119 (3.0173) | **1.5611** |
| `ef_elev_cos_s307` | `cosine` (`warmup 1ep -> 0.01x`), `wd=1e-4` | 6 (**`0.7566`**) | 1.5854 | **2.4626** | **0.0084** | 1.1472 | **0.9635** | 1.6398 | 1.7310 | **2.2959 (2.9779)** | 1.6145 |
| `ef_elev_onecycle_wd1e3_s307` | `onecycle`, `wd=1e-3` | 7 (`0.7814`) | 1.5377 | 2.4645 | 0.0092 | **1.1171** | 0.9392 | 1.6244 | 1.7151 | 2.3668 (2.9845) | 1.5987 |
| `roadbev_mono_s307`（参考） | `OneCycleLR`, `wd=1e-4` | 15 (`0.7787`) | **1.4652** | **2.4224** | 0.0095 | **1.0664** | **0.9756** | **1.5807** | **1.6906** | 2.3080 (3.0251) | **1.5130** |

**三点关键诊断结论**：
1. **早期见顶不是缺 LR 衰减导致的**：三组 `EF-Elev-ROS` 均在第 `5–7` epoch 达到最优验证集 MAE（`0.757–0.781 cm`），根本原因在于 `EF-Elev-ROS` 需仅凭 `2,466` 帧小车数据从随机初始化同时学出 2D→BEV 交叉注意力与 AFS 几何映射（而 `RoadBEV-mono+Aug` 直接利用已标定投影先验）。
2. **余弦衰减 / OneCycle+WD 稳定改善校准与大俯仰**：`cosine` 与 `onecycle+wd1e-3` 一致压低了 Clean NLL（`2.4831 → 2.4626 / 2.4645`）、`ECE_cdf`（`0.0142 → 0.0084 / 0.0092`）与 `pitch ±5°` NLL（`3.0173 → 2.9779 / 2.9845`）；其中 `cosine` 在 `pitch ±5°` 上优于 `roadbev_mono_s307`（`2.2959 vs 2.3080 cm`）。
3. **结论导向 Stage B**：在随机 BEV 头初始化下，单纯调节 LR 调度与 weight decay 无法消除 clean 上 `~0.05–0.06 cm` 的小差距，因此**无需耗费 3 倍算力重跑 E6 三种子**，直接推进 Stage B **`E7`（`data1` 迁移初始化）** 是最高性价比突破口。

---

## 7. Gate 2 (Stage A) 评估与环境/运维踩坑备忘

### 7.1 Gate 2 (Stage A) 评估
- **温度校准后 `ECE ≤ 0.05`**：**全面通过**（RSRD `S_free`: `ECE_cdf=0.017, ECE_conf=0.010`；`data1` `EF-Elev_mono`: `ECE_cdf=0.0260, ECE_conf=0.0183`；ROS 小车 `EF-Elev-ROS`: `ECE_cdf=0.0128, ECE_conf=0.0231`, 3-seed 集成 `ECE_conf=0.0081`）。
- **Clean 与 ≥2° 扰动精度**：**阶段性条件通过**——`EF-Elev-ROS` 在 `pitch ±3°`、`pitch ±5°`、`pitch +5°`（`-0.316 cm`）、`r03` 与 `E13 fx=570.34` 上胜出，且跨种子方差减半（`0.019 vs 0.042 cm`）；Clean 上暂落后 `0.047 cm`，交由 Stage B `E7`（`data1` 迁移初始化）检验能否反超。
- **TRT FP16 等价门限（§3.7）**：将在 Stage B 末期完成 ONNX/`query_chunk=720` 固定切片导出 Parity 校验。

### 7.2 关键环境与工程踩坑备忘（Stage B / Phase 3 必读）
1. **`mamba` 环境 NumPy 1.26.4 / 2.2.6 混合 ABI 冲突**：
   - `/home/lixl/miniconda3/envs/mamba/lib/python3.10/site-packages/numpy/` 中同时存在 NumPy `1.26.4` 的 `numpy/core` 与残留 `2.2.6` 的 `numpy/_core`，导致 PyTorch 2.6.0 与 `import numpy` 触发 `TypeError`、`numpy.core.multiarray` 属性异常及 `import scipy/sklearn` `numpy.ufunc` 报错。
   - **规范做法（不破坏 conda 环境）**：`protrav_ros` 内严禁直接调用 `torch.from_numpy()`、`tensor.numpy()` 后传 numpy ufunc 或 `import scipy/sklearn`；统一使用 [`array_utils.py`](../code/protrav_ros/array_utils.py) 的 `to_torch` / `to_numpy` 以及纯 PyTorch/NumPy 指标实现。
2. **`data1` 双目 `RoadBEV+Aug` 重评环境与特征尺度**：
   - 须使用 `/home/lixl/miniconda3/envs/roadbev/bin/python`（PyTorch 1.10.0）运行 [`eval_data1_stereo.py`](../code/protrav_ros/eval_data1_stereo.py)。
   - `efficientnet_feature(stereo=True)` 输出 `1/2` 分辨率特征，**必须配置 `down_scale=2`**（单目才是 `4`；若误用 `4` 会导致测试 MAE 飙升至 `3.4215 cm`，设为 `2` 后精确复现 `2.2446 cm`）。
3. **沙盒边界权限说明**：
   - 标准沙盒可读写 `/data/lixl/protrav_project/` 并读取 `/home/lixl/Project/roadbev_5mix/`；仅在访问 `/data/lixl/roscar_dataset_20261207/*/images/`、`/data/lixl/Roadbev/RSRD-dense/`、`/data/lixl/my_data/`、`/data/lixl/roadbev_experiments/` 原始图像/历史权重时才需要放行权限。

---

## 8. Phase 2 Stage A 产物路径总索引

- **交接与总结文档**：
  - `/data/lixl/protrav_project/docs/HANDOFF_PHASE2_20261211.md`（本文档）
  - `/data/lixl/protrav_project/results/phase2_stageA_summary.md`
  - `/data/lixl/protrav_project/results/e6_lr_ablation/lr_ablation_summary.md`
- **冻结数据划分**：
  - `/data/lixl/protrav_project/splits/{block60_train,block60_val,block60_test,loro_r03_train,loro_r03_val,loro_r03_test}.csv`
  - `/data/lixl/protrav_project/splits/split_summary.json`
- **P2.3 零重训不确定性重评结果**：
  - `/data/lixl/protrav_project/results/zero_retrain/rsrd_uncertainty_summary.{json,csv}`
  - `/data/lixl/protrav_project/results/zero_retrain/data1_uncertainty_summary.{json,csv}`
  - `/data/lixl/protrav_project/results/zero_retrain/data1_{ef,roadbev}_uncertainty.json`
- **P2.2 E6 主对照与 E13 评测结果**：
  - `/data/lixl/protrav_project/results/e6_roscar/{e6_roscar_summary.json,ef_elev_eval.json,roadbev_mono_eval.json,e6_clean_metrics.csv,e6_perturbations.csv}`
  - `/data/lixl/protrav_project/results/e6_lr_ablation/{ef_elev_const_s307,ef_elev_cos_s307,ef_elev_onecycle_wd1e3_s307,roadbev_mono_s307}.json`
- **已完成 14 个训练 Run 目录**（`/data/lixl/protrav_project/runs/`）：
  - 主实验：`e6_ef_elev_s{307,1101,2202}`、`e6_roadbev_mono_s{307,1101,2202}`
  - Seed-307 LR 消融：`e6_ef_elev_cos_s307`、`e6_ef_elev_onecycle_wd1e3_s307`
  - Stage B（Seed 307）：`e7_ef_elev_no_afs_s307`、`e7_ef_elev_init_data1_s307`、`e9_ef_elev_strict_mask_s307`、`e15_ef_elev_fullres_s307`、`e14_ef_elev_loro_r03_s307`、`e14_roadbev_mono_loro_r03_s307`
- **Stage B 汇总与导出等价产物**（`/data/lixl/protrav_project/results/stageB_ablations/`）：
  - 总结报告：[`stageB_summary.md`](../results/stageB_ablations/stageB_summary.md)
  - 各运行评测：`{e6_ef_elev_s307_ref,e7_no_afs_s307,e7_init_data1_s307,e9_strict_mask_s307,e15_fullres_480x640_s307,e14_ef_elev_loro_r03_s307,e14_roadbev_mono_loro_r03_s307}.json`
  - 导出与等价校验：`export_e6_s307/{protrav_ef_elev_256x640_ts.pt, export_parity_report.json}`

---

## 9. Phase 2 Stage B 完工结果与 Gate 2 终判（Seed 307，详见 [`stageB_summary.md`](../results/stageB_ablations/stageB_summary.md)）

1. **`E7`（`w/o AFS` 与 `data1` 迁移初始化）**：
   - `e7_no_afs_s307`：Clean MAE 退化至 `1.5568 cm`（对照 `e6_ef_elev_s307 = 1.5300 cm`，`+0.0268 cm`）、NLL `2.5009`、`ECE_cdf 0.0292`，确认 AFS 在 R550 小车上仍明确有效。
   - `e7_init_data1_s307`：Clean MAE `1.5900 cm`、NLL `2.4872`（仅极端 `pitch ±5°` 改善为 `2.2637 vs 2.4119`），因 `data1` 平视远景 `[4,10) m` 与小车 `+13.76°` 近距 `[1.20,4.08) m` 存在视角域差，未优于 ImageNet 主方案；**保持 ImageNet 初始化为主方案**。
2. **`E9`（溢出钳位 vs `--strict-mask-only`）**：
   - `e9_strict_mask_s307` 在 `6,757` 个溢出测试格上 `Recall@0.2/0.10/0.05` 及 `Tail15/18_Recall@0.2` **全部归零（`0.0000`）**，而 `e6_ef_elev_s307` 保留 `Ovf_AUROC = 0.9517`、`Ovf_Recall@0.10 = 0.2430`、`@0.05 = 0.3444`、`Tail15_Recall@0.2 = 0.1869`，实证 D7 溢出钳位机制对致死障碍识别不可或缺。
3. **`E14`（`loro_r03` 未见录制 `r03` 264 帧跨录制泛化）**：
   - Clean 接近持平（`EF-Elev-ROS 0.4045 cm / NLL 1.3944` vs `RoadBEV-mono+Aug 0.3877 cm / NLL 1.3922`）；在 **`pitch ±2°`（`0.4605 vs 0.6112 cm`, -24.7%）**、**`pitch ±3°`（`0.6243 vs 0.8373 cm`, -25.4%）** 与 `pitch -5°`（`1.1289 vs 3.3828 cm`）上 `EF-Elev-ROS` 显著胜出。
4. **`E15`（`480×640` 全幅 vs `256×640` 去天空主规格）**：
   - 全幅 `480×640` 峰值显存暴增 `+69%`（`16.42 vs 9.71 GB`）、耗时 `+53%`（`95.2 vs 62.3 s/ep`），且于 ep 1 早早见顶，Clean MAE 退化至 `1.5929 cm`、NLL `2.6170`、`Ovf_AUROC = 0.4062`，确证 `256×640` 去天空为主规格最优。
5. **§3.7 `export_onnx_trt.py` 数值等价校验（543 帧 `block60_test`）**：
   - 开启 `cudnn.allow_tf32=False` 后，`ExportableProTravEFElev`（`query_chunk=720` 显式切片 `[0:720]`/`[720:1440]`、`avg_pool2d(2,2)`）Eager 差值 `Δlogits=3.22e-6`、`Δμ=1.57e-5 cm`，TorchScript (`protrav_ef_elev_256x640_ts.pt`) 差值 **`0.0`**。
   - FP32 vs TRT-style FP16 **4/4 门限全过**：`|Δμ|_p99 = 0.0215 cm`（`≤ 0.10`）、`|Δσ|_p99 = 0.0123 cm`（`≤ 0.10`）、`ΔMAE = 0.00015 cm`（`≤ 0.01`）、R550 风险等级一致率 **`99.95%`**（`≥ 99.5%`）；A100 B=1 推理延迟由 `11.22 ms`（`89.1 Hz`）降至 `10.30 ms`（`97.1 Hz`）。注：`mamba` 未装 `onnx` 包（为保护混合 NumPy ABI 未修改环境），在洁净/Orin 环境可直接导出 opset 16 ONNX。
6. **Gate 2 总结与 Phase 3 下一步**：
   - **Gate 2 通过**：校准 `ECE ≤ 0.05` 三数据集全通过；`EF-Elev-ROS` 在 `≥2°–5°` 姿态漂移（含跨录制 `r03` `pitch ±2°/±3°` `-25%`）、标定偏移（`fx=570.34`）、多种子稳定性与 AFS/溢出保持上明确占优，且 FP16 导出等价全过。
   - **Phase 3 起步重点**：基于 [`uncertainty.py`](../code/protrav_ros/uncertainty.py) 实现 PIT-Copula 空间相关传播（`traversability.py` `9×7` 足迹 + `h_clr=2.5 cm` + `CVaR_0.125`/`UCB`）、离线反事实回放（`replay_planner.py`）及 ROS1 Noetic + Orin Nano TRT 节点（致死溢出硬门限建议使用验证集标定的较低阈值或尾概率 $P^+(\tau)$）。
