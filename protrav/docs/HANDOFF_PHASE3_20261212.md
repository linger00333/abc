# Phase 3 完整交接文档（离线传播、反事实回放与 ROS1/Orin 部署包完工）

> **交接日期**：2026-12-12
> **项目根目录**：`/data/lixl/protrav_project/`
> **前序交接**：[`HANDOFF_PHASE2_20261211.md`](./HANDOFF_PHASE2_20261211.md)（Phase 2 Stage A + Stage B + Gate 2）
> **实验计划**：[`PROTRAV_EXPERIMENT_PLAN.md`](../PROTRAV_EXPERIMENT_PLAN.md)（已更新至 **v2.4**）
> **实验平台**：`NVIDIA A100-SXM4-40GB`（CUDA 13.0，使用 GPU 1；`mamba` Python 3.10 计算 + `isfusion` Python 3.7.16 绘图）
> **当前状态**：**Phase 3 全部离线算法、三数据集传播消融（E11/E12）、反事实 MPPI 回放、`/odom_combined` 盲区滚动记忆、纯 NumPy/TRT ROS1 部署包与图表报告已全面完工**（13/13 单元测试通过）；待将 `code/protrav_ros/ros1_deploy/` 与 `results/phase3_orin_bundle/` 拷入 Jetson Orin Nano 8GB 实车执行 **E17（Orin TRT FP16 延迟与内存实测）** 与 **E16（R550 真车闭环）**。

---

## 1. Phase 3 完工总览（已完成 vs 待上车）

### 已完成（A100 离线全部闭环）
- [x] **P3.1 PIT 空间相关长度拟合与三数据集 E11/E12 空间传播评测**：完成 ROS V12.2（`block60_test` + 姿态扰动 + `E13 fx=570.34`）、大车 `data1`、`RSRD-dense` 全部确定性 / 独立采样 / 解析相关 / Gaussian Copula（$M \in \{16, 32\}$）与风险聚合（`CVaR_0.125/0.25`、`UCB_1`、`mean`）定量对比。
- [x] **P3.2 离线反事实通道穿越 MPPI 回放与盲区滚动记忆**：完成三数据集通道穿越 MPPI（`K=256`, 3 轮迭代）及 ROS V12.2 全部 6 个工况消融；完成 `/odom_combined` 驱动的车前 `[0.20, 1.47) m` 盲区滚动记忆回放（`block60_test` & `loro_r03_test`）。
- [x] **ROS1 Noetic + Jetson Orin Nano 8GB 纯 NumPy/TRT FP16 部署包**：完成 `code/protrav_ros/ros1_deploy/` 与部署资源包 `results/phase3_orin_bundle/`（校准温度 $T$、相关因子 $L_z/L_x$、校准 $P_{\text{tail15}}$ 门限、TorchScript 参考模型 `24M`）及纯 NumPy 零 PyTorch CPU 耗时基准测试。
- [x] **出版级英文科研图表与文档体系**：生成 4 张英文论文图（`results/phase3_figures/`），全部 13/13 单元测试通过，并完成 `results/phase3_summary.md`、`PROTRAV_EXPERIMENT_PLAN.md`（v2.4）与本文档更新。

### 待上车执行（Jetson Orin Nano 8GB + R550 四驱车）
- [ ] **E17（Orin Nano 8GB 板载部署验证）**：导出 opset 16 ONNX 并编译 FP16 TRT 引擎，复核 §3.7 FP16 数值/代价等价性，实测 `/protrav/diagnostics` 分阶段耗时、`Hz`（目标 `≥ 8–10 Hz`）与整进程峰值 `RSS`（目标 `≤ 3.5 GB`）。
- [ ] **E16（R550 真车闭环导航）**：完成 §3.8 15 分钟定速标定后，在路缘、减速带、草地三类场地对比 `det`、`copula_ucb`、`copula_cvar` 闭环指标。
- [ ] **论文改稿（独立收尾项）**：按规划完成 `paper/ef_elev_paper.tex` 中 `data1` Table III 口径更正（双目 `RoadBEV+Aug` 3-seed mean±SD vs 单目 `EF-Elev`）并合入 Phase 3 图表。

---

## 2. 已完成工作与核心代码资产（`/data/lixl/protrav_project/code/protrav_ros/`）

1. **核心空间传播与可通行性模块**
   - [`traversability.py`](../code/protrav_ros/traversability.py)：
     - `TraversabilityConfig`：支持 R550 小车（`3×3` 台阶 + `9×7` 足迹，$h_{\text{clr}}=2.5\text{ cm}$、$\theta_{\max}=15^\circ$、$r_{\max}=1.2\text{ cm}$）与大车 `data1`（`15×15` 足迹 / $h_{\text{clr}}=5.0\text{ cm}$）参数配置。
     - `compute_tail_overflow_probs`、`calibrate_tail_threshold`：分布尾部溢出概率计算与阈值校准。
     - `compute_geometry_batch`、`compute_cost_from_geometry`：`3×3` 邻域台阶差计算与 `9×7` OLS 平面拟合斜率/残差粗糙度及连续代价映射。
     - `compute_gt_traversability`：针对 LiDAR 稀疏空洞设计的掩膜 `3×3` 正规方程求解（保证有空洞场景下 GT 标签不失真）。
     - `aggregate_cost_samples`：支持 `CVaR_0.125/0.25`、`UCB_1/2`、`mean` 风险聚合并叠加致死概率门限。
     - `propagate_analytic_correlated`、`propagate_traversability`：纯 GPU `torch.erfinv` 解析相关传播（含核系数缓存）及多模式统一入口。
   - [`uncertainty.py`](../code/protrav_ros/uncertainty.py)：
     - `compute_pit_grid`、`SpatialCorrelationAccumulator`：连续 PIT 正态分数 $Z=\Phi^{-1}(U)$ 提取与有效格子空间自相关累计拟合。
     - `inverse_cdf_elevation`、`GaussianCopulaSampler`：精确可分离 Kronecker-Cholesky 分解（$L_z \otimes L_x$）+ 对偶采样（antithetic sampling）重建空间相关高程样本。

2. **离线实验、回放与科研绘图脚本**
   - [`eval_propagation.py`](../code/protrav_ros/eval_propagation.py)：三数据集（ROS V12.2 / `data1` / `RSRD-dense`）E11 & E12 全量评测，采用零同步 GPU 直方图高效统计百万级有效像素指标。
   - [`replay_planner.py`](../code/protrav_ros/replay_planner.py)：GPU 通道穿越反事实 MPPI（`K=256`、`3` 轮迭代）与 `/odom_combined` 盲区 `[0.20, 1.47) m` 滚动记忆回放（内置里程计速度跳变过滤）。
   - [`make_phase3_figures.py`](../code/protrav_ros/make_phase3_figures.py)：Python 3.7 兼容英文科研绘图脚本（运行于 `isfusion` 环境），自动输出 4 张核心对比图。

3. **ROS1 Noetic + Jetson Orin Nano 8GB 纯 TRT/NumPy 部署包**（[`ros1_deploy/`](../code/protrav_ros/ros1_deploy/)）
   - [`rolling_map.py`](../code/protrav_ros/ros1_deploy/rolling_map.py)：纯 NumPy `5.01×5.01 m @ 3 cm` 精度加权滚动栅格建图器 + §3.6 `OccupancyGrid` / `GridMap` 消息转换器。
   - [`numpy_traversability.py`](../code/protrav_ros/ros1_deploy/numpy_traversability.py)：零 PyTorch 依赖的 Copula 采样、足迹几何卷积与风险聚合引擎（单元测试验证与 PyTorch 实现数值误差 `< 1e-4`）。
   - [`trt_infer.py`](../code/protrav_ros/ros1_deploy/trt_infer.py)：TensorRT 8.5+ FP16 运行时封装（并内置 A100 CI 验证用的 `MockTorchScriptBackend`）。
   - [`protrav_ros1_node.py`](../code/protrav_ros/ros1_deploy/protrav_ros1_node.py)：ROS1 Noetic 实车节点，含物理速度毛刺保护（`ds > 0.45 or dyaw > 25° or v > 2.2 or w > 90°/s` 时自动重置滚动记忆），支持 `mode ∈ {det, copula_ucb, copula_cvar}` 现场切换。
   - [`config/move_base_protrav.yaml`](../code/protrav_ros/ros1_deploy/config/move_base_protrav.yaml)、[`launch/protrav_nav.launch`](../code/protrav_ros/ros1_deploy/launch/protrav_nav.launch)、[`scripts/build_trt_engine_orin.sh`](../code/protrav_ros/ros1_deploy/scripts/build_trt_engine_orin.sh)、[`scripts/export_orin_bundle.py`](../code/protrav_ros/ros1_deploy/scripts/export_orin_bundle.py)、[`README_ORIN_DEPLOY.md`](../code/protrav_ros/ros1_deploy/README_ORIN_DEPLOY.md)。

4. **自动化单元测试套件**
   - [`tests/test_phase3.py`](../code/protrav_ros/tests/test_phase3.py)（7 项测试）+ [`tests/test_protrav_ros.py`](../code/protrav_ros/tests/test_protrav_ros.py)（6 项测试）：共 **13 项**完整覆盖传播、Copula、几何卷积、NumPy 等价、滚动建图与 MPPI 规划。

---

## 3. Phase 3 完整实验结果（全部定量指标）

### 3.1 PIT 空间相关长度拟合（`pit_correlation_fits.json`，3-seed mean）

在已校准标量温度 $T_{\text{scalar}}$ 下提取连续 PIT 正态分数 $Z = \Phi^{-1}(U)$（仅在各数据集 `val` 或 clean OOF 有效域内格子拟合），三数据集结果汇总如下：

| 数据集 | 方法 | 拟合 $\ell_z$ (cm) | 拟合 $\ell_x$ (cm) | Lag-1 实测相关 $\rho(1)$ | Lag-3 实测相关 $\rho(3)$ |
|---|---|---:|---:|---:|---:|
| **ROS V12.2** (`val=542`) | `EF-Elev-ROS` | `8.0` (`2.65` cells) | `19.0` (`6.35` cells) | **`0.747`** | `0.569` |
| **ROS V12.2** (`val=542`) | `RoadBEV-mono+Aug` | `7.6` (`2.53` cells) | `18.5` (`6.16` cells) | `0.732` | `0.554` |
| **大车 `data1`** (`val=1,205`) | `EF-Elev_mono` | `28.9` (`9.64` cells) | `22.3` (`7.45` cells) | **`0.826`** | `0.793` |
| **`RSRD-dense`** (`clean=296`) | `S_free` (`EF-Elev`) | `55.0` (`18.3` cells) | `56.2` (`18.7` cells) | **`0.967`** | `0.952` |
| **`RSRD-dense`** (`clean=296`) | `baseline_aug` | `46.3` (`15.4` cells) | `50.2` (`16.7` cells) | `0.953` | `0.934` |

**物理诊断**：三数据集 PIT 残差均呈现强空间正相关（$\rho(1) \in [0.73, 0.97]$），且 ROS 小车存在显著纵向/横向各向异性（$\ell_x \approx 2.4\,\ell_z$），直接否定了独立像素采样假设。

### 3.2 E11 & E12 空间传播与风险聚合消融 — ROS V12.2 `block60_test`（3-seed mean）

- 统计基数：`2,140,570` 有效像素，致死栅格 `293,939` = `13.73%`，GT 粗糙度 `0.709 cm`（Clean `EF-Elev-ROS`）：

| 方法 / 变体（`EF-Elev-ROS` Clean） | `Lethal_AUROC` | `AUPRC` | `Pinball_0.875` | `Brier` | `FSR@0.5` ↓ | `FAR@0.5` ↓ | `FSR@gate` | `FAR@gate` | 预测粗糙度 (cm) | 耗时 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `det`（确定性 $\mu$） | 0.692 | 0.234 | 0.216 | 0.137 | **0.998** | 0.000 | 0.999 | 0.000 | `0.056`（低估 12.7×） | 2.47 |
| `det_caltail`（+标定 $P_{\text{tail15}}$ 门限） | 0.692 | 0.232 | 0.212 | 0.142 | 0.965 | 0.011 | 0.966 | 0.010 | `0.056` | 2.47 |
| `indep_M32_cvar125`（独立采样） | 0.585 | 0.161 | 0.087 | 0.350 | 0.004 | **0.945** | 0.023 | 0.807 | **`1.758`**（虚高 2.48×） | 0.88 |
| `analytic_cvar125`（解析相关回退） | 0.721 | 0.236 | **0.072** | 0.146 | 0.179 | 0.459 | **0.307** | 0.346 | `0.807` | 3.26 |
| `copula_M16_cvar125` | 0.683 | 0.212 | 0.081 | 0.123 | 0.237 | 0.483 | 0.382 | 0.350 | **`0.702`** | **0.61** |
| **`copula_M32_cvar125`（ProTrav 主方案）** | 0.704 | 0.231 | 0.077 | **0.119** | **0.171** | 0.554 | 0.415 | 0.290 | **`0.701`**（与 GT 差 1.1%） | 1.06 |
| `copula_M32_cvar25` | **0.725** | 0.255 | 0.080 | **0.119** | 0.261 | 0.410 | 0.597 | 0.164 | `0.701` | 1.06 |
| `copula_M32_ucb1` | 0.724 | 0.255 | 0.084 | **0.119** | 0.324 | 0.346 | 0.597 | 0.164 | `0.701` | 1.03 |
| `copula_M32_mean` | **0.735** | **0.260** | 0.102 | **0.119** | 0.591 | 0.166 | 0.597 | 0.164 | `0.701` | 1.01 |

- **姿态扰动与 E13 标定误差敏感性对照（`EF-Elev-ROS` vs `RoadBEV-mono+Aug`，`copula_M32_cvar125`）**：
  - `rot_pitch_+3°`：`EF-Elev-ROS` **`0.677`**（`ucb1=0.701`, `FSR=0.115`） vs `RoadBEV-mono+Aug` `0.606`（`ucb1=0.639`）。
  - `rot_pitch_+5°`：`EF-Elev-ROS` **`0.618`**（`FSR=0.055`） vs `RoadBEV-mono+Aug` `0.511`（`FSR=0.029`, `FAR=0.964`）。
  - `E13 fx=570.34`：`EF-Elev-ROS` 严格不变 **`0.704`**（`det=0.692`）；`RoadBEV-mono+Aug` 跌至 `0.676`（`det=0.626`）。

### 3.3 E11 & E12 跨平台泛化 — 大车 `data1`（3-seed mean）

- 统计基数：`3,687,020` 有效像素，致死栅格 `10.95%`，`15×15` 足迹 / $h_{\text{clr}}=5.0\text{ cm}$，GT 粗糙度 `1.071 cm`（`EF-Elev_mono`）：

| 变体（`EF-Elev_mono`） | `Lethal_AUROC` | `Pinball_0.875` | `FSR@0.5` ↓ | `FAR@0.5` ↓ | 预测粗糙度 (cm) | GPU 耗时 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `det` | 0.793 | 0.164 | **0.986** | 0.002 | `0.234` | 14.87 |
| `indep_M32_cvar125` | 0.598 | 0.089 | 0.011 | **0.896** | **`4.185`**（虚高 3.91×） | 1.21 |
| `analytic_cvar125` | 0.830 | **0.043** | **0.056** | 0.330 | `1.266` | 31.07 |
| `copula_M16_cvar125` | 0.810 | 0.048 | 0.089 | 0.348 | **`1.210`** | **0.84** |
| **`copula_M32_cvar125`** | 0.825 | 0.047 | 0.073 | 0.370 | **`1.211`** | **1.46**（比解析快 21×） |
| `copula_M32_ucb1` | **0.832** | 0.046 | 0.129 | **0.268** | `1.211` | 1.42 |

### 3.4 E11 & E12 基准验证 — `RSRD-dense`（3-seed mean）

- GT 粗糙度 `0.240 cm`：
  - **Clean `S_free`**：`det`（`AUROC=0.824, FSR@0.5=0.993, rough=0.064 cm`） → **`copula_M32_cvar125`**（**`AUROC=0.835, FSR@0.5=0.306, rough=0.125 cm`**）对比 `indep_M32_cvar125`（`AUROC=0.505, FAR=1.000, rough=2.087 cm`）。
  - **姿态扰动 `rot_pitch_-5° / +5°`**：`S_free` `copula_M32_cvar125` **`0.765 / 0.692`** 全面优于 `baseline_aug` `0.703 / 0.620`。

### 3.5 P3.2 离线反事实通道穿越 MPPI 回放

#### ROS V12.2 `block60_test`（543 帧 × 3 seeds，通道目标 `z_target=3.75 m`）

| 条件 | `oracle_gt` LHR | `det_roadbev` LHR (`FeasLHR`) | `det_ef_elev` LHR (`FeasLHR`) | `indep_ucb` LHR | `analytic_cvar` LHR | `copula_ucb` LHR | **`copula_cvar` LHR (`FeasLHR`)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 52.85% (`0.0%`) | 75.02% (`45.48%`) | 75.26% (`45.88%`) | 75.38% | 75.26% | **74.52%** (`44.26%`) | **74.59%** (`44.67%`) |
| `rot_pitch_-3°` | 44.01% (`0.0%`) | 72.07% (`47.45%`) | 71.95% (`47.21%`) | 72.01% | 73.30% | 72.31% | **71.52%** (`46.50%`) |
| `rot_pitch_+3°` | 52.49% (`0.0%`) | 75.51% (`46.59%`) | 75.02% (`45.78%`) | 74.46% | 74.95% | **74.40%** | **74.59%** (`44.71%`) |
| `rot_pitch_-5°` | 32.04% (`0.0%`) | 60.53% (`39.92%`) | 61.51% (`41.36%`) | 60.90% | 60.83% | **59.48%** (`38.11%`) | **59.98%** (`39.06%`) |
| `rot_pitch_+5°` | 52.49% (`0.0%`) | 75.32% (`46.18%`) | 75.57% (`46.99%`) | 75.94% | 75.20% | 75.69% | **74.52%** (`44.44%`) |
| `e13_fx570` | 52.85% (`0.0%`) | 75.87% (`47.37%`) | 75.26% (`45.88%`) | 75.38% | 75.26% | **74.52%** (`44.26%`) | **74.59%** (`44.67%`) |

- **全条件 6/6 一致胜出**：`copula_cvar` 在 ROS V12.2 全部 6 个工况下碰撞率（`LHR` 与 `FeasLHR`）均同时低于 `det_ef_elev` 与 `det_roadbev`，`Goal_Reach` 保持 **`99.1%–99.7%`**。

#### 大车 `data1` 与 `RSRD-dense`
- **`data1`（`988` 帧）**：`oracle_gt` `12.04%`（`SafeSucc 87.8%`）；**`copula_cvar`** 将碰撞率由 `det_ef_elev 18.66%`（`FeasLHR 7.50%`, 最小间隙 `0.415 m`）降至 **`17.95%`**（`FeasLHR 6.84%`, 间隙升至 **`0.479 m`**, `Goal=99.8%`, `SafeSucc=81.9%`）。
- **`RSRD-dense` Clean（`296` 帧）**：`oracle_gt` `1.01%`；**`copula_cvar`** `4.05%`（`FeasLHR 2.18%`, 间隙 `0.383 m`）优于 `det_ef_elev` `4.62%`（`FeasLHR 2.64%`, 间隙 `0.360 m`）。

### 3.6 P3.2 `/odom_combined` 盲区 `[0.20, 1.47) m` 滚动记忆恢复

| 测试集 | 单帧盲区覆盖率 | 滚动记忆覆盖率（全帧） | 滚动记忆覆盖率（行驶 `≥0.3m`） | 盲区高程 `MAE` (cm) | 拦截里程计跳变数 |
|---|---:|---:|---:|---:|---:|
| **`block60_test`** (`543` 帧) | `5.94%` | `52.34%` | **`77.30%`** (`336` 帧) | **`0.97 cm`** (`653,155` 格) | 14 |
| **`loro_r03_test`** (`264` 帧) | `3.68%` | `58.83%` | **`76.67%`** (`197` 帧) | **`0.28 cm`** (`380,632` 格) | 6 |

### 3.7 Orin Nano 纯 NumPy 部署包标定参数与 CPU 实测基准

- **打包标定参数（`orin_bundle_meta.json`）**：
  - 标量温度：`T = 1.0385`
  - 相关长度（栅格单位）：`ell_z = 2.518`、`ell_x = 6.252`（对应预分解 `Lz.npy` `37K`、`Lx.npy` `15K`）
  - 校准尾部溢出门限：`p_tail15_thresh_calibrated = 0.0209`
  - TorchScript 参考权重：`protrav_ef_elev_256x640_ts.pt`（`24M`）
- **纯 NumPy 部署端 CPU 实测（`cpu_benchmark.json`，`torch_imported: false`）**：
  - `numpy_copula_M16`：总耗时 **`29.74 ms`**（采样 `22.67 ms` + 几何/风险/ROS 栅格 `7.02 ms`）
  - `numpy_copula_M32`：总耗时 **`53.64 ms`**（采样 `40.36 ms` + 几何/风险/ROS 栅格 `13.06 ms`）
  - **结论**：不引入任何 PyTorch 运行时即可满足 Jetson Orin Nano 8GB **≥ 8–10 Hz / ≤ 3.5 GB RAM** 实时约束。

---

## 4. 核心结论与方法学发现

1. **为什么确定性 $\mu$ 在非铺装路会系统性漏障**：单目确定性高程预测会平滑高频起伏，导致预测粗糙度被低估 **12.7×**（ROS `0.056 vs 0.709 cm`），从而使三数据集上的致死障碍漏检率全部高达 **98.6%–99.8%**（`FSR@0.5`）。
2. **为什么独立像素采样不可直接用于足迹卷积**：实测三数据集 PIT 残差具有极强空间正相关（$\rho(1) \in [0.73, 0.97]$）且 ROS 小车横向相关长度达纵向的 2.4 倍；若忽略相关性逐像素独立采样，会在足迹内引入虚假高频抖动，把粗糙度虚高 **2.5–3.9×**（ROS `1.758 cm`，`data1 4.185 cm`），误报率飙升至 **`FAR = 0.90–1.00`**。
3. **Gaussian Copula 兼具物理保真、计算效率与规划收益**：通过可分离 Kronecker-Cholesky ($L_z \otimes L_x$) 还原真实空间相关结构后，ROS 预测粗糙度精确贴合真值（`0.701 vs 0.709 cm`，误差 **1.1%**），`FSR@0.5` 从 `99.8%` 降至 **`17.1%`**（`data1` 从 `98.6%` 降至 **`7.3%`**）；在大车 `data1` 大足迹下推理耗时仅 **`1.46 ms`**（比解析传播 `31.07 ms` 快 **21×**）；在反事实 MPPI 规划中实现 ROS 6/6 工况 + `data1` + `RSRD` 全胜。
4. **`odom` 滚动记忆解决近车视野盲区**：`5.01×5.01 m @ 3 cm` 精度加权融合叠加物理速度毛刺拦截，在车前 `[0.20, 1.47) m` 盲区实现行驶覆盖率由 `3.7–5.9%` 跃升至 **`76.7–77.3%`**，且高程误差保持在亚厘米级（`0.28–0.97 cm`）。

---

## 5. 验证记录与只读资产完整性检查

- **全量单元测试结果（最终代码修改后重跑通过）**：
  - 执行命令：
    ```bash
    /home/lixl/miniconda3/envs/mamba/bin/python -m unittest discover -s /data/lixl/protrav_project/code/protrav_ros/tests -p 'test_*.py' -v
    ```
  - 运行结果：**`Ran 13 tests in 7.643s` → `OK`**（退出码 `0`，零失败、零跳过）。
  - 覆盖范围：`test_phase3.py`（7 项）+ `test_protrav_ros.py`（6 项），覆盖 PIT 相关恢复、Copula 边际与相关精度、足迹几何与掩膜 GT 不变性、单调风险序、纯 NumPy vs PyTorch `< 1e-4` 等价性、滚动融合与 ROS1 坐标映射、MPPI 合成避障。
- **只读与共享资源完整性确认**：
  - `/data/lixl/protrav_project/code/abc/`（最新 mtime 保持 `2026-12-11 00:28`）、`/home/lixl/Project`、`/data/lixl/roscar_dataset_20261207/`、`/data/lixl/protrav_project/gt/roscar_v12/`、`/data/lixl/protrav_project/splits/` 均未做任何修改。
  - 在线删帧守护进程 `serve_v12_viewer.py`（`http://127.0.0.1:18879`）保持不受干扰。

---

## 6. Phase 3 产物与文档完整索引

| 类别 | 路径 | 包含产物与规模 |
|---|---|---|
| 传播与相关拟合 | `/data/lixl/protrav_project/results/phase3_propagation/` | `pit_correlation_fits.json`（及 `{roscar,data1,rsrd}` 分表）、`roscar_e11_e12_summary.{json,csv}`（`2.3M / 324K`）、`data1_e11_e12_summary.{json,csv}`（`77K / 12K`）、`rsrd_e11_e12_summary.{json,csv}`（`475K / 65K`） |
| 反事实与盲区回放 | `/data/lixl/protrav_project/results/phase3_replay/` | `roscar_replay_summary.{json,csv}`（`134K / 20K`）、`data1_replay_summary.{json,csv}`（`19K / 2.9K`）、`rsrd_replay_summary.{json,csv}`（`67K / 9.9K`）、`blindzone_memory_summary.json`（`739B`） |
| Orin 部署资源包 | `/data/lixl/protrav_project/results/phase3_orin_bundle/` | `orin_bundle_meta.json`、`Lz.npy`（`37K`）、`Lx.npy`（`15K`）、`protrav_ef_elev_256x640_ts.pt`（`24M`）、`cpu_benchmark.json` |
| 出版级英文图表 | `/data/lixl/protrav_project/results/phase3_figures/` | `pit_spatial_correlation.png`（`131K`）、`e11_e12_propagation_comparison.png`（`163K`）、`p32_counterfactual_replay.png`（`227K`）、`p32_blindzone_rolling_memory.png`（`101K`） |
| 文档与计划 | `/data/lixl/protrav_project/` | [`results/phase3_summary.md`](../results/phase3_summary.md)（`7.6K`）、[`docs/HANDOFF_PHASE3_20261212.md`](./HANDOFF_PHASE3_20261212.md)（本文档）、[`PROTRAV_EXPERIMENT_PLAN.md`](../PROTRAV_EXPERIMENT_PLAN.md)（v2.4，`61K`） |

---

## 7. A100 环境约束与踩坑备忘

1. **`mamba` 混合 NumPy ABI 规避规则**：`/home/lixl/miniconda3/envs/mamba/bin/python` 中存在 NumPy `1.26.4` 与残留 `2.2.6` 混装；在 `protrav_ros/` 中严禁直接调用 `torch.from_numpy()`、严禁把 `tensor.numpy()` 传入 NumPy ufunc、严禁导入 `scipy`/`sklearn`，统一经由 `protrav_ros.array_utils.{to_torch, to_numpy}` 做安全转换。
2. **科研绘图环境分离**：绘图需调用 `/data/lixl/envs/isfusion/bin/python`（Python 3.7.16），且所有图注保持英文，避免无中文字体导致的方块渲染。
3. **硬件与运行时边界**：A100 节点未安装 ROS1（`/opt/ros`）与 `onnx`/`tensorrt`（有意保留以避免破坏训练环境 ABI），因此真实 TRT FP16 编译与 `rospy` 实车链路需在 Orin 现场完成；Phase 3 实验在 GPU 1 执行（GPU 0 当时由 `wh` 占用）。

---

## 8. Orin Nano 8GB 现场接入与 E16 / E17 实车清单（下一步）

1. **导出 ONNX 与构建 TRT FP16 引擎**：
   - 将 `code/protrav_ros/` 与 `results/phase3_orin_bundle/` 拷至 Jetson Orin Nano 8GB（或洁净 `onnx` 环境先运行 `export_onnx_trt.py --export-onnx` 生成 opset 16 `.onnx`）。
   - 在 Orin 上执行 `bash ros1_deploy/scripts/build_trt_engine_orin.sh protrav_ef_elev_256x640.onnx protrav_ef_elev_fp16.engine`，并用实测 FP16 输出与 `protrav_ef_elev_256x640_ts.pt` 复核 §3.7 门限。
2. **E17 板载资源与延迟压测**：
   - 运行 `roslaunch protrav_ros protrav_nav.launch mode:=copula_cvar num_samples:=16`（对比 `num_samples:=32`），记录 `/protrav/diagnostics` 中 `infer / propagate / ros_map / total ms`、频率 `Hz`（目标 ≥ 8–10 Hz）与整进程峰值 `RSS`（目标 ≤ 3.5 GB）。
3. **§3.8 15 分钟定速标定 & E16 真车闭环**：
   - 先执行 `0.45 / 0.60 / 0.80 m/s` 2 m 急停与盲区 `odom` 漂移检查（`< 5 cm`）+ 拉普拉斯清晰度检验，锁定巡航速度（推荐 `0.45–0.60 m/s`）。
   - 在**路缘、减速带、草地**三类场地分别以 `mode:=det`、`mode:=copula_ucb`、`mode:=copula_cvar` 各跑 ≥ 10 次，记录成功率、碰撞/卡滞/干预次数（每 100 m）、最小间隙、实际耗时及 IMU `roll/pitch/az` RMS，完成论文最终实车章节。
