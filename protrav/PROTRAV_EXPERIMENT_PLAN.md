# EF-Elev → ProTrav 升级实验计划（v2.4 R550 四驱小车 + Orin Nano 8GB + ROS1 版）

> 版本：v2.4（2026-12-12；Phase 3 离线空间传播 / 反事实回放 / 盲区记忆 / ROS1-Orin 部署包完工，待真车 E16/E17 实测版）
> 依据：v2.0 终审方案、`R550 ROS机器人底盘简介` 四驱车版规格、Phase 1 V12.2 冻结清单（`3,708` 帧）、Phase 2 交接文档（[`HANDOFF_PHASE2_20261211.md`](./docs/HANDOFF_PHASE2_20261211.md)）及 Phase 3 交接文档（[`HANDOFF_PHASE3_20261212.md`](./docs/HANDOFF_PHASE3_20261212.md)）。
> 适用范围：`/data/lixl/protrav_project/` 下的全部新开发。所有历史仓库/原始数据只读，规则见 [`PROJECT_RULES.md`](./PROJECT_RULES.md)。

---

## 1. 执行摘要与核心定位（EF-Elev → ProTrav）

**一句话定位**：以“免标定单目 BEV 高程分布感知（EF-Elev：交叉注意力 + AFS）”为第一创新点，把现有 80-bin 类别分布 $p_{n,k}$ 从“只取期望”升级为“经温度校准、空间相关传播的不确定性”，输入 ProTrav 式风险感知可通行性代价与 ROS1 局部规划栈（`move_base` / `costmap_2d` / `teb_local_planner` + 可选 MPPI），并在 **R550 四驱版 ROS 小车（Jetson Orin Nano 8GB + A100 训练）** 上完成真车闭环验证。

**两大支柱**：
1. **Pillar 1 感知可靠性（保留并加强原论文贡献）**：姿态漂移 ≥2° 时，标定投影类方法（RoadBEV+Aug）误差随距离累积；EF-Elev 推理期不用外参/IMU。
2. **Pillar 2 分布→空间风险传播（新增贡献）**：$p_{n,k}$ → 温度缩放 → **基于 PIT 拟合的 Gaussian copula 空间相关采样**（替代 ProTrav 的 SVGP）→ 匹配 R550 底盘足迹的台阶/坡度/粗糙度代价分布 → CVaR（主）/UCB（ProTrav 对照）→ ROS1 规划栈。

**v2.0 相对 v1.0 的关键修订结论**（详见 §2–§4）：
1. **ROI 从“轿车尺度”下修为 R550 专用 Cand R1**：v1.0 的 `[-1.20, 1.20)×[1.20, 5.04)`（`128×80`）宽度是 R550（`0.206 m`）的 11.6 倍，且 `4.1–5.04 m` 远端纵深仅 `0.19 px/3 cm`、LiDAR 稀疏且 V9 漂浮噪点最多。现锁定 **`Cand R1`：`x∈[-0.90, 0.90) m × z∈[1.20, 4.08) m @ 3 cm → H_bev×W_bev = 96×60`**（5,760 格，比 `128×80` 少 **43.8%** 格子，`z≥1.5 m` 相机可见率 **99.1%**，`attn_grid=(48,30)`，`query_chunk=720`）。
2. **Orin Nano 8GB 输入裁剪优化**：相机上仰 `+13.76°` 使上方 ~76% 行恒为天空（地平线 `358–368 px`）。锁定主输入为 **去天空裁剪 `256×640`**（取原图底部 `v∈[224, 480)`，相对 `-5°` 俯冲地平线 `320 px` 仍留 `96 px` 余量），使 `fine_hw=(64,160)`、`pool_size=(32,80)`（2,560 tokens），叠加 `N_Q=1,440`，交叉注意力 FLOPs 较 `480×640 + 128×80` 下降 **约 70%–83%**，适配 Orin Nano 8GB 纯 TensorRT FP16 实时部署（`480×640` 保留作离线消融 E15）。
3. **高程分箱依据 R550 轮径/车高定为 `K=80` `[-20, 20) cm` + 溢出钳位**：R550 轮半径 `R_w = 3.25 cm`（轮径 `65 mm`）、整车高度 `14.7 cm`，V8 单格噪声 `spread_p50 ≈ 0.31–0.60 cm`、V9 校园路缘/井盖峰值 `16.7–16.8 cm`。`0.5 cm` 步长（`R_w/6.5`）与 `[-20, 20) cm` 恰好覆盖全部可通行与整车高度级障碍，且与 RSRD 原生头一致、比 `100 bins` 省 20% 头部分支显存；`≥19.75 cm` 障碍（如墙体/推车）钳位进 `k=0` 并置 `overflow_mask`，不再静默丢弃。
4. **目标导航速度与确认流程**：按 R550 规格（极速 `1.2 m/s`、续航 `0.45 m/s`）、`z_min=1.47 m` 盲区与 Orin Nano 帧距约束，建议**常规越野巡航 `0.45–0.60 m/s`、高速测试 `0.80 m/s`、安全上限 `≤0.90 m/s`**，并给出 3 步实车定速试验（§3.8）。
5. **深度流核查结论**：实查 3 个原始 rosbag2 的 `metadata.yaml` 及 `08_37_42_0.db3` `topics` 表，**均无任何深度图像或深度点云话题**，无需增加深度基线。
6. **ROS1 + Orin Nano 8GB 架构切换**：部署接口改为 **ROS1 Noetic**（`roscpp`/`rospy`，`nav_msgs/OccupancyGrid` + `grid_map_msgs/GridMap`），接入现成 `move_base`（`costmap_2d` + `teb_local_planner`/`dwa_local_planner`）及可选 ROS1 MPPI；机载端严格走 **纯 TensorRT FP16**（不装入 PyTorch 运行时），控制总内存 `< 4 GB`。
7. **Phase 1 V12.2 真值全量完工与网页质检冻结（✅ 已冻结 3,708 帧）**：经历 V10 抗漂浮 → V11 RoadBEV Mode B 刚体调平探讨 → V12.1 车体锚定调平与防退化 → **V12.2 (`V12.2_LevelGuardClean`)** 迭代，完成全量 **3,950 / 3,950** 帧真值生成（`gt/roscar_v12/`）与 ~5.9 GB 旧产物清理，经 `http://127.0.0.1:18879` 人工筛选后已冻结为 **`3,708` 帧**活跃清单（移入 `_deleted/` `242` 帧；`gt_v12_manifest.csv` SHA256: `4fb25920751afd5604a37a98ba59f2d82001dfe7740c973a266018328bdcf9fd`），并完成 Phase 2 Stage A 实验（详见 §4.1–§4.2）。

---

## 2. 三方交叉审计、硬件依据与冲突裁决矩阵

### 2.1 R550 四驱车版机械与采集硬件核查（`R550 Spec` + `tf/*.json` + 原始 bag）

| 参数项 | 实测 / 规格书来源 | 精确数值 | 对算法/规划的直接约束 |
|---|---|---|---|
| 底盘型号与驱动 | 用户确认图片「四驱车版」 | 四轮独立驱动，带摆式悬挂，MG513 金属齿轮减速电机，500 线 AB 相编码器，STM32F407VET6 | 差速/滑移转向（skid-steer）；最小转弯需覆盖车体包络 |
| 外廓尺寸 (L×W×H) | R550 规格书「四驱车版」 | **`266 × 206 × 147 mm`**（自重 `2.68 kg`，负载 `6 kg`） | 车宽 `0.206 m`；`3 cm` 栅格下足迹窗口 = **`9×7` 格（`27×21 cm`）** |
| 轮轴几何 | `tf/*.json`（三段录制一致） | 轴距 `171.9 mm`（`+0.0789 / -0.0930 m`），轮距 `198.0 mm`（`±0.0990 m`） | 短轴距不可外推静态轮高平面（29× 杠杆放大）；需平滑滚转/俯仰控制 |
| 车轮规格与越障极限 | R550 规格书「四驱车版」 | **`65 mm` 四驱车专用轮** → **轮半径 `R_w = 3.25 cm`** | 刚性轮爬阶理论上限 `< 0.7–0.8 R_w`；锁定致死台阶阈值 **`h_clr = 2.5 cm`** |
| 标称速度能力 | R550 规格书「四驱车版」 | 最大速度 **`1.2 m/s`**；续航测试速度 **`0.45 m/s`**（5.5 h） | 结合盲区与 Orin Nano 帧率定出巡航 `0.45–0.60 m/s`（§3.8） |
| 板载与训练算力 | 用户确认 #1, #11 | 板载：**Jetson Orin Nano 8GB**（8 GB 统一内存）；训练：**A100** | 机载禁用 PyTorch，走纯 TRT FP16；输入与 ROI 须减负以达 `≥8–10 Hz` |
| ROS 与规划栈 | 用户确认 #2, #3 | **ROS1**（Noetic）；可用现成规划栈 | `move_base` + `costmap_2d` + `teb`/`dwa`（+ 可选 ROS1 MPPI） |
| 相机安装与内参 | 用户确认 #6 + `best_calibration.json` | 固定安装；`640×480`, `D=0`, `fx=fy=523.649`, `pitch_up=+13.760°`, `h_cam≈0.261 m` | 名义盲区 `z_min = 1.467 m`（`+3°` 抬头 `2.00 m`），规划层必须做 `odom` 滚动记忆 |
| 原始 bag 深度话题 | 实查 `/data/lixl/bags/bags/*/metadata.yaml` 及 `08_37_42_0.db3` | 三段 bag 均仅含 `/camera/color/image_raw`、`/camera/color/camera_info`、`/point_cloud_raw`、`/imu/*`、`/odom*`、`/tf*`（`10_57_42` 含 `/gps/*`） | **确认无任何深度图像/深度话题**；纯单目 RGB + LiDAR GT |

### 2.2 源文件抽查记录（沿用 v1.0 审计结果并补充 V9/bag 核查）

| 被核对的论断 | 来源 | 核对结果 | 证据 |
|---|---|---|---|
| V9 网格 `157×66`，`n_i<5` 跳滤波取 `mean`，`T_img_from_anchor` 用 2D odom | 本次核查 | ✅ 属实 | `render_robust_plane_v9.py:191-243, 312` |
| 原始 bag 无深度话题 | 本次核查 | ✅ 属实 | `metadata.yaml`（`08_53_57`, `10_57_42`）与 `sqlite3` 查 `08_37_42_0.db3` `topics` 表 |
| BEV 行序“远→近”、列序 `x_right` 由负到正；坐标原点 `base_link` | #6 / v1.0 | ✅ 属实 | `render_robust_plane_v9.py:209-210, 257`；`render_ct6dof_gt_v8.py:648` |
| V8 静止帧坍缩（`r04_001905` 仅 4.7% 有效格，全集 33.7% 静止帧） | #7 / v1.0 | ✅ 属实 | `render_ct6dof_gt_v8.py:342-345, 432` |
| `CrossAttentionBlock` 按 `query_chunk` 块内自注意力 | v1.0 抽查 | ✅ 属实 | `configs/S_free_s1101.json`；`reo_core.py:63-64, 248-257` |
| `sampler.py` 硬编码 `origin_y_m=1.1` 与 `960×528` | v1.0 抽查 | ✅ 属实 | `abc/src/ef_elev/sampler.py:107-110` |
| RoadBEV `eval()` 塌缩 logits 为期望且 `ele_values` 硬编码 `cuda` | #6 / v1.0 | ✅ 属实 | `abc/src/roadbev/models/model.py:19, 71-75` |
| Table III 基线为**双目**、3-seed 数值 | #4 / v1.0 | ✅ 属实 | `abc/docs/SELF_COLLECTED_MULTISEED.md`；`ef_elev_paper.tex:35,254,263,268` 待更正 |

### 2.3 冲突与设计决策裁决矩阵（v2.0 修订）

| # | 议题 | 候选/冲突 | 关键证据（R550 + Orin Nano + 实测数据） | **v2.0 终审裁决** |
|---|---|---|---|---|
| D1 | **输入分辨率** | 原生 `480×640` vs **去天空裁剪 `256×640`** | 地平线在 `v=358–368 px`（`-5°` 俯冲时 `320 px`），上方 `0..223` 行在全集恒为天空/建筑立面；`256×640` 均整除 16，Token 从 `4,800` 降至 `2,560`（`-46.7%`），在 Orin Nano 8GB 上显著提速省显存 | **主：去天空裁剪 `256×640`（`v∈[224, 480)`）**，旋转增强用 `BORDER_REFLECT`；`480×640` 保留作 A100/Orin 对比消融（E15）确认无精度损失 |
| D2 | **主 ROI 与网格尺寸** | 轿车 `128×80`（v1.0）vs **`96×60 @ 3 cm`（R1）** vs `144×90 @ 2 cm` vs `120×72 @ 4 cm` | 见 §2.4 量化对比表：R550 车宽 `0.206 m`，`[-1.20,1.20)×[1.20,5.04)` 过宽且 `4.1–5.04 m` 相机仅 `0.19 px/3 cm`、LiDAR 降至 `47.5%`、V9 漂浮重；`2 cm` 在 `3–4 m` 仅 `47.9%` 覆盖（`≥3点` 仅 `10.1%`） | **锁定 Cand R1**：`roi_x=[-0.90, 0.90) m`、`roi_z=[1.20, 4.08) m`、`res=3 cm` → **`H_bev×W_bev = 96×60`**（5,760 格，`-43.8%`），`z≥1.5 m` 相机可见率 **`99.1%`**。Phase 1 仍存对齐点云以便需要时廉价重栅格化 |
| D3 | **次要 ROI 消融** | Cand B (`128×80`) / Cand C (`120×72 @ 4 cm`) | R550 巡航 `0.45–0.60 m/s` 下 `4.08 m` 已提供 `>3.2–4.3 s` 预瞄；若高频快速测试 `>0.9 m/s` 需更长前视才需要扩大 ROI | 默认仅跑 R1；仅当用户实车测试速度 `>0.9 m/s` 时触发 Cand B/C 消融（E8） |
| D4 | **网格整除与注意力尺寸** | `H_bev, W_bev` 整除约束 | `96` 和 `60` 均能被 `2` 和 `4` 整除，满足 EF-Elev 精确 2× 下采样 `attn_grid=(48,30)`（`N_Q=1,440`）及 RoadBEV `EleCla2D`/`EleCla3D` 约束 | 锁定 `H_bev=96, W_bev=60, attn_grid=(48,30)` |
| D5 | **Token 与采样器** | `(66,120)` vs `(60,80)` vs **`(32,80)`** | `256×640` 经 EfficientNet 1/4 → `fine_hw=(64,160)` → `avg_pool2d(2,2)` → `pool_size=(32,80)`；特征图高度减半后 `sampler_max_px` 横/纵分别适应 `16`（或按轴 `[16, 12]`） | 主：`fine_hw=(64,160)`、`pool_size=(32,80)`、`sampler_max_px=16`（消融 `{12,16}`）|
| D6 | **`query_chunk`** | 去掉循环 vs 固定切片 | `N_Q=1,440`（`self_attn=true` 块内局部） | **`query_chunk=720`**（`1440/2`，训练/评测/TRT 导出固定切片展开一致）|
| D7 | **高程分箱与量程** | `100@[-25,25)`（v1.0）vs **`80@[-20,20)`（v2.0）** | R550 轮半径 `3.25 cm`、车高 `14.7 cm`；V8 噪声 `0.3–0.6 cm`；V9 校园凸起峰 `16.8 cm`；`[-20,20)@0.5 cm` 覆盖全部可越障与整车高度级障碍，`≥20 cm` 钳位为致死溢出 bin，省 20% 显存且与 RSRD `K=80` 统一 | **锁定 `K=80`、`[-20, 20) cm`、`Δ=0.5 cm`、`c_k=19.75−0.5k` + 溢出钳位**（`h≥+19.75` → `k=0`，`h≤−19.75` → `k=79`，记 `overflow_mask`；CE 含钳位格，MAE/RMSE 排除并单报溢出召回）。若从 `data1`（100 bins）迁移，仅需按中心 `[-20,20)` 切片复用 `bev_head` 权重 |
| D8 | **Phase 1 V12.2 真值引擎** | 直接用 V9 vs V10→V12.2 迭代 | V9 稀疏格跳滤波取均值、无孤立/持久过滤；V10.1 自由平面飘；V11 Mode A 用 IMU 噪跳 `10.7 cm`、Mode B 固定 `0.178 m` 受俯仰误差成蓝路；V12.1 遇停车/毛刺/爬坡有瑕疵 | **已落地 V12.2（`code/gt_v12/`）**：无损拆包 20Hz 单圈 + 运动感知扩窗 + 物理速度门/地面 10 cm 一致性 ICP + 刚体车体锚定定 `c` 重解斜率调平，全量 3,950 帧已完工并上线 18879 网页清洗 |
| D9–D11 | **不确定性与风险度量** | 温度缩放 + Copula + CVaR/UCB | 保留 v1.0 裁决；针对 R550 尺寸将**几何足迹窗由 `7×7` 精准对齐为 `9×7`（`27×21 cm`）**，阈值依 65 mm 轮径设为 **`h_clr=2.5 cm`、`θ_max=15°`、`r_max=1.2 cm`**；在 Orin Nano 上评估 $M=16$ vs $M=32$ Copula 延迟与解析相关回退 | 主：标量 $T$ + Gaussian Copula（$M=32$ 离线，机载实测 $M=16/32$ 或解析相关）+ **$\mathrm{CVaR}_{0.125}$**（对照 UCB $\beta\in\{1,2\}$）|
| D12 | **ROS 版本与规划器** | ROS2 vs **ROS1** | 用户确认小车为 **ROS1** 且使用现成规划栈 | 锁定 **ROS1 Noetic**（`roscpp`/`rospy`，`move_base` + `costmap_2d` + `teb`/`dwa`，加可选 ROS1 MPPI 对比节点）|
| D13 | **机载推理引擎** | PyTorch FP32 vs **纯 TensorRT FP16** | Orin Nano 8GB 为 CPU+GPU 共享 8 GB 内存，加载 PyTorch + CUDA 上下文易占用 >2.5–3 GB | 机载采用 **TensorRT ≥8.5 C++/Python 引擎**（backbone/attention FP16，`grid_sample`/softmax/矩/逆 CDF 锁 FP32），通过 §3.7 等价门限 |
| D14–D16 | **Table III / 划分 / 基线** | 沿用 v1.0 | 保留 Table III 双目 3-seed 更正、60 帧时间块划分 + LORO-r03、单目 RoadBEV+Aug（`EleCla2D`）基线 | 完全沿用 v1.0 裁决 |

### 2.4 R550 专用 ROI 与分辨率对比论证表（实测数据支撑）

| 方案 | `roi_x` × `roi_z` (m) | 分辨率 | `H_bev × W_bev` (格数) | 相对车宽倍数 | 相机可见率 (`全部 / z≥1.5m`) | CT-6DoF 覆盖率 (`1-2 / 2-3 / 3-4 / 4-5m`) | 3-4m `≥3点` 比例 | 相机纵向采样 (`z=4m / z=5m`) | 评价 |
|---|---|---|---|---|---|---|---|---|---|
| v1.0 轿车 `Cand B` | `[-1.20,1.20) × [1.20,5.04)` | 3 cm | `128×80` (10,240) | 11.6× | 89.5% / 96.3% | 96.9 / 84.6 / 64.3 / 47.5% | 29.6% (`4-5m: 11.7%`) | `0.30 / 0.19 px/格` | 过宽；`4–5 m` 视觉/LiDAR 均退化、V9 漂浮最多，浪费 Orin Nano 算力 |
| 细网格尝试 | `[-0.90,0.90) × [1.20,4.08)` | 2 cm | `144×90` (12,960) | 8.7× | 90.1% / 99.1% | 92.4 / 72.6 / 47.9 / — | **仅 10.1%** (`p50=1.3点`) | `0.20 px/格` (@4m) | **否决**：`3–4 m` 覆盖率腰斩且有效点不足 2 个，算力翻倍+ |
| **v2.0 锁定 `Cand R1`** | **`[-0.90,0.90) × [1.20,4.08)`** | **3 cm** | **`96×60` (5,760)** | **8.7×** | **90.1% / 99.1%** | **96.9 / 84.6 / 64.3% / —** | **29.6%** (`p50=2.5点`) | `0.30 px/格` (@4m) | **最优**：覆盖车体走廊 + 左右完整绕行道；砍掉 `4–5 m` 高噪区；格数 **−43.8%** |

---

## 3. 锁定技术规格（Locked Technical Spec v2.0）

> 下列数值已随 Phase 1 完工逐步冻结，并在 Phase 2 前写入 `code/protrav_ros/configs/roscar_ef_elev.yaml`。

### 3.1 输入与图像特征（适配 Orin Nano 8GB）

| 项 | 锁定值 |
|---|---|
| 原始图像 | `/camera/color/image_raw`，`640×480`，`D=0`（V5 证实 raw 已直线化）|
| 网络主输入 | **去天空裁剪 `H_in×W_in = 256×640`**（截取原图 `v∈[224, 480)`，不缩放），归一化 `/127.5 − 1`；全幅 `480×640` 保留为消融 E15 |
| 骨干网络 | EfficientNet-B6（`l0..l4`，`l3,l4` 双三次上采样到 1/4）→ **`fine_hw = (64, 160)`** |
| Token 池化 | `F.avg_pool2d(·, 2, 2)` → **`pool_size = (32, 80)`**（2,560 tokens，较全幅省 46.7% tokens）|
| AFS 采样器 | `sampler_heads=4`, `sampler_points=4`, `sampler_max_px=16`（消融 `{12, 16}`）|
| 训练增强 | 旋转单应 ±1°/轴（先在全图或反映填充图做单应再裁 `[224, 480)`），`BORDER_REFLECT`；颜色 `[0.9,1.1]`，p=0.5 |
| 训练期几何（仅增强/掩膜）| 主裁剪内参 `fx=fy=523.649, cx=319.5, cy'=239.5-224=15.5`；`T_camera_optical_from_base`（`best_calibration.json`）；**每帧 V12.2 车体锚定平面 `abc`** |

### 3.2 BEV ROI 与网格

| 项 | 锁定主规格（`Cand R1`） |
|---|---|
| 参考系 | V12.2 刚体车体锚定调平 base 系（零 IMU 旋转，RoadBEV 轴：`x_right, y_down, z_fwd`，原点 `base_link`）|
| `roi_x` / `roi_z` | **`[-0.90, 0.90) m` / `[1.20, 4.08) m`** |
| 分辨率 | **`3 cm`** |
| `H_bev × W_bev` | **`96 × 60`**（5,760 格；`96%4==0, 60%4==0`）|
| `attn_grid` / `N_Q` / `query_chunk` | **`(48, 30)` / `1,440` / `720`** |
| 行/列序 | 行 `iz=0` 为最远（`z=4.065 m`），列 `ix=0` 为 `x=−0.885 m`（车辆左侧）|
| 掩膜 | `valid_mask`（LiDAR ≥1 点且通过 V12.2 抗漂浮与持久性质量门）∧ `vis_mask`（格中心按 GT 高度投影落在 `[0,640)×[224,480)` 内）；`overflow_mask`；`overhang_mask`；`obstacle_mask` |

### 3.3 高程分箱与 GT 标签（依据 R550 参数定标）

- **参数依据**：`K=80`，`[-20, 20) cm`，`Δ=0.5 cm`，`c_k = 19.75 − 0.5k`（`k=0` 为最高 `+19.75 cm`，`k=79` 为最低 `−19.75 cm`）。
- **索引与溢出钳位**：GT 索引 `κ_n = 79 − floor((clip(y_n, −19.999, 19.999) + 20) / 0.5)`。对 `|y_n| ≥ 19.75 cm` 的真实高障碍/深坑（如 `r01_000797` 的 `23.5 cm`），强制钳位至 `k=0` 或 `k=79` 并置 `overflow_mask=1`：
  - `L_ce` 包含钳位格（教会网络识别 `P_ovf = p_{n,0} + p_{n,79}` 致死障碍）；
  - `L_grad` / `L_shape` 及在域内 `MAE / RMSE / GT0.5` 排除钳位格；
  - 单独报告 `Overflow Hazard Recall / AUROC`。

### 3.4 不确定性提取与温度校准（FP32）

$$p_{n,k}=\mathrm{softmax}_k(z_{n,k}/T),\quad \mu_n=\sum_{k=0}^{79} p_{n,k}c_k,\quad \sigma_n^2=\sum_{k=0}^{79} p_{n,k}(c_k-\mu_n)^2,\quad H_n=-\sum_{k=0}^{79} p_{n,k}\log p_{n,k}$$
$$P^{+}_n(\tau)=\sum_{k:\,c_k>\tau}p_{n,k},\qquad P^{\mathrm{ovf}}_n=p_{n,0}+p_{n,79}$$

在验证集有效格上用 LBFGS 拟合标量温度 $T$（消融分段 $T(z)$ 与 3-seed 集成）；RoadBEV 基线须用 `RoadBEVRawLogitsWrapper` 绕过 `model.py:71-75` 的 `eval()` 期望塌缩。

### 3.5 空间传播与 R550 足迹级可通行性代价

1. **Copula 空间采样（与 v1.0 一致）**：验证集统计 PIT 高斯化相关性 $\rho(d)=\exp(-d^2/2\ell^2)$；采样 $M$ 组相关高程实现 $\tilde Y^{(m)}$（A100 离线 $M=32$；Orin Nano 实测对比 $M=16/32$ 与解析相关传播回退）。
2. **R550 车体足迹几何特征**：R550 外廓 `26.6 × 20.6 cm` ≈ **`9 × 7` 格**（`27 × 21 cm`）：
   - 台阶 $s_n=\max_{j\in\mathcal N_{3\times3}(n)}|\tilde y_n-\tilde y_j|$；
   - 车体局部坡度 $\theta_n$：`9×7` 足迹窗最小二乘平面倾角（与 R550 摆式悬挂接触包络匹配）；
   - 足迹粗糙度 $r_n$：`9×7` 足迹窗平面残差 RMS。
3. **单实现代价（依 `65 mm` 轮径定标阈值）**：
   $$J_n=\begin{cases}1, & s_n>h_{\mathrm{clr}}\ \lor\ \theta_n>\theta_{\max}\ \lor\ P^{\mathrm{ovf}}_n>0.5\\ w_s\phi(s_n/h_{\mathrm{clr}})+w_\theta\phi(\theta_n/\theta_{\max})+w_r\phi(r_n/r_{\max}), & \text{否则}\end{cases},\quad \phi(u)=\min(u,1)^2$$
   锁定默认参数：**`h_clr = 2.5 cm`**（`< R_w = 3.25 cm`）、**`θ_max = 15°`**、**`r_max = 1.2 cm`**、$w=(0.5, 0.3, 0.2)$。
4. **风险聚合**：主方法 **`CVaR_0.125`**（最差 `12.5%` 实现均值）+ 致死概率硬门限 $P^{\mathrm{leth}}_n > 0.2 \Rightarrow C_n = 1$；对照 **ProTrav-UCB**（$\bar J_n + \beta\sigma_{J,n}, \beta\in\{1,2\}$）；消融确定性 / 独立格 / 解析相关。
5. **盲区滚动记忆**：相机固定 `+13.76°` 上仰导致单帧 `z < 1.47 m`（抬头 `+3°` 时 `z < 2.00 m`）不可见。ROS1 规划节点维护 `odom` 系 `5 m × 5 m @ 3 cm` 滚动局域栅格，按精度加权融合新观测 $(\mu, \sigma^2)$ 并随时间/位移膨胀方差，覆盖车前 `[0.20, 1.47) m` 盲区。

### 3.6 ROS1 Noetic 节点接口与坐标映射

| 项 | 规格 |
|---|---|
| 运行环境 | **ROS1 Noetic**（`rospy`/`roscpp`）+ **Orin Nano 8GB 纯 TensorRT 8.5+ FP16**（不加载 PyTorch）|
| 订阅 | `/camera/color/image_raw`（`sensor_msgs/Image`）；`/odom`（`nav_msgs/Odometry`，滚动融合）；`/tf` |
| 发布 | `/protrav/costmap`（`nav_msgs/OccupancyGrid`，`0..100`，致死=`100`，未知=`-1`）；`/protrav/grid_map`（`grid_map_msgs/GridMap`，供可选 ROS1 MPPI/可视化）|
| 规划栈接入 | **标准方案（即插即用）**：`move_base` `costmap_2d`（Static/Voxel/Custom Layer 订阅 `/protrav/costmap`）+ `teb_local_planner` / `dwa_local_planner`（设置 `footprint: [[0.14,0.11],[0.14,-0.11],[-0.14,-0.11],[-0.14,0.11]]`）；**进阶对比**：ROS1 MPPI 节点直接采样滚动 `GridMap` 轨迹代价 |
| 单帧坐标系 | `base_footprint`（REP-103：`+X` 前、`+Y` 左、`+Z` 上）；`X_base = z_bev`，`Y_base = −x_bev`，`Z_base = +h_cm/100` |
| **`OccupancyGrid` 规则** | `occ = np.flip(C, (0,1)).T`（形状 `[W_bev, H_bev]`），`info.width = H_bev = 96`（沿 +X），`info.height = W_bev = 60`（沿 +Y），`resolution = 0.03`，`origin.position = (1.20, −0.90, 0)`；`data = occ.ravel()` |
| **`GridMap` 规则** | 不翻转；`length = (2.88, 1.80)`，`position = (2.64, 0.0)`；列主序 `data = C.flatten(order='F')`，`dim[0]="column_index"(60)`，`dim[1]="row_index"(96)` |

### 3.7 Orin Nano 8GB 推理精度、延迟与内存门限

- 参考基线：A100 PyTorch FP32、`B=1`、`eval()`、`query_chunk=720`、`256×640`、`96×60`。
- TRT FP16 等价门限（`grid_sample` / `softmax` / 矩 / 逆 CDF 锁 FP32）：`|Δμ|_p99 ≤ 0.10 cm`、`|Δσ|_p99 ≤ 0.10 cm`、`ΔMAE ≤ 0.01 cm`、`OccupancyGrid` 代价等级一致率 ≥ 99.5%。
- 机载资源目标：TensorRT 推理 + Copula/Costmap 端到端 **≥ 8–10 Hz**（`≤ 100–125 ms`），进程总内存 **≤ 3.5 GB**（留足 ROS1 `move_base` 与系统余量）。

### 3.8 目标导航速度推导与现场确认方案（回答确认项 #5）

根据实测数据与 R550 规格，目标导航速度由三项硬约束共同决定：
1. **盲区 + 制动安全约束**：`d_stop(v) = v · t_lat + v² / (2 a_dec)`。实测最差抬头 `+3°` 时盲区扩至 `z_min = 2.00 m`，R1 仅剩 `2.08 m` 可见前视；按端到端延迟 `t_lat ≈ 0.15 s`、草地/碎石保守减速度 `a_dec ≈ 0.8 m/s²`、安全冗余 `0.30 m` 计算：
   - `v = 0.45 m/s`（R550 标称续航速度）：`d_stop = 0.19 m`，占前视 <10%，留 `>4 s` 避障规划窗口；
   - `v = 0.60 m/s`：`d_stop = 0.32 m`，可见前视仍有 `3.5–4.3 s`；
   - `v = 0.80 m/s`：`d_stop = 0.52 m`，`2.6–3.2 s` 窗口；
   - `v = 1.20 m/s`（极限）：`d_stop = 1.08 m` + 65 mm 小轮剧烈颠簸，单帧盲区+延迟几乎吃光安全裕度。
2. **Orin Nano 帧间位移约束**：为保证 `odom` 滚动记忆对盲区平滑衔接，要求帧间位移 `v / f_Hz ≤ 0.08–0.10 m`（若实测 `f_Hz = 8 Hz`，则 `v ≤ 0.64–0.80 m/s`）。
3. **运动模糊约束**：相机距地仅 `26 cm`、无减震云台，`65 mm` 刚性小轮在草地/砖缝高速行驶时高频俯仰角速度会导致图像模糊。

**推荐速度档位与 3 步现场定速试验**：
- **默认推荐**：常规非铺装路巡航 **`0.45–0.60 m/s`**（兼顾 5.5 h 续航、清晰成像与稳健避障）；高速极限验证档 **`0.80 m/s`**（硬限速 `≤ 0.90 m/s`）。
- **现场 3 步标定定速（15 分钟可完成）**：
  1. **测板载频率 `f_Hz`**：在 Orin Nano 上实测 TRT 节点输出 `costmap` 频率与端到端延迟 `t_lat`；
  2. **草地/碎石急停与盲区测试**：分别以 `0.45 / 0.60 / 0.80 m/s` 跑 2 m 盲行急停，记录 `d_stop` 与编码器+IMU `odom` 在 `1.5 m` 盲区内的航位漂移（须 `< 5 cm`）；
  3. **模糊阈值校验**：各速度下采集 20 张图像算拉普拉斯清晰度方差，选图像清晰度无明显断崖且 `v / f_Hz ≤ 0.10 m` 的最高安全档作为锁定巡航速度。

---

## 4. 分阶段执行路线图

```mermaid
flowchart LR
  P1["Phase 1: V12.2 全量 3950 帧 + 人工筛选冻结 3708 帧 (✅)"] -->|"P2.1 冻结 splits/"| P2a["Phase 2 Stage A: E2/E4/E6/E10/E13 + LR 消融 (✅)"]
  P2a -->|"P2.2 Stage B"| P2b["Phase 2 Stage B: E7/E9/E14/E15 + FP16 导出等价 (✅)"]
  P2b -->|"Gate 2 通过"| P3["Phase 3: E11/E12 传播 + P3.2 回放 + ROS1/Orin 部署包 (✅ 离线完成, E16/E17 待上车)"]
```

### 4.1 Phase 1 完工报告：V12.2 真值流水线、清理筛选与踩坑全记录（✅ 已完成）

#### 4.1.1 版本演进路线（V9 → V10/V10.1 → V11 → V12.0 → V12.1 → V12.2）

| 版本 | 核心定位与关键改动 | 暴露的问题与解决去向 |
|---|---|---|
| **V9** | 基础多帧累加 + 非对称下包络平面拟合 | `n_i<5` 跳滤波取裸 `mean`、无单圈/孤立/尖峰剔除、`:312` 用 2D odom 投影，漂浮点严重。 |
| **V10 / V10.1** | 补齐 5 项抗漂浮修复 + 7-band 3D SOR + 6DoF SLERP 投影 + Cand R1 裁剪 | 无约束自由平面拟合在双台阶草窝上翻面或垂直飘移（`r01_000561..563` 跳 `-5→+5 cm`，`r01_000633` 1,096 品红溢出）。 |
| **V11** | 仿 RoadBEV 基准（固定 `base_height=0.178 m` 刚体 Mode B vs IMU Mode A） | Mode A 受 R550 IMU `±3°–6°` 噪声冲击跳变 `10.7 cm`（废弃）；Mode B 无调平，小轴距 `1.5°` 俯仰在 `4 m` 处放大成 `-9~-19 cm` 假蓝路（957 帧误溢出）；减速带轮速打滑 + 直路 ICP 纵向锁环致多帧稀疏。 |
| **V12.0 / V12.1** | 车体锚定调平（`c∈[0.155,0.205] m, tilt≤4.5°`）+ 纵向退化保护 + 滑移放行 | 固定 `±24` 采样窗在长停车场景枯竭（94 帧仅 `5.6%`）；50 ms 轮速毛刺欺骗纵向保护（`r04_001882..1905` 断链）；`_project_abc` 裁 `c` 后未重解斜率致 `r04_000544` `-4.94 cm` 假蓝；爬陡坡建筑锚定致重影漏检；开阔广场低 fitness 误拒。 |
| **V12.2 (`V12.2_LevelGuardClean`)** | 无损 20 Hz 拆包 + 运动感知 `±120` 扩窗 + 速度毛刺/拟合校验保护 + 地面 10 cm 垂向硬检 + 定 `c` 重解 `(a,b)` + 开阔广场豁免 | **全量 3,950 / 3,950 帧 `ok`（0 错）**，通过 5/5 单测与视觉抽检；极端坡口残留少量重影已交由 `127.0.0.1:18879` 网页人工筛选清除。 |

#### 4.1.2 V12.2 (`V12.2_LevelGuardClean`) 真值生成流水线与 `.npz` Schema

所有代码自包含于 `/data/lixl/protrav_project/code/gt_v12/`（零 `gt_v10`/`gt_v11` 外部依赖），原始输入为 `/data/lixl/roscar_dataset_20261207/`（3,950 帧：`r01=1,792`、`r03=265`、`r04=1,893`）与 V5 Plan B 标定（`calibration_planb_v5/best_calibration.json`）：

1. **20 Hz 单圈无损拆包与运动感知扩窗（`unpack_single_scans_v12`）**：对 8 帧打包 `.pcd` 左乘 `np.linalg.inv(t_src2anc[k])` 无损还原原始 20 Hz 单圈激光点云（无需重解 `.db3`，仅在被删帧跨度 `>0.6 s` 处跳过）。逐向最多步进 `max_total_step=120` 样本，跳过静止段（单向最多保留 2 个静止样本）直至攒齐 `max_moving_samples=24` 个运动样本或累计位移达 `max_dist_m=3.8 m`（遇 `>2.0 s` 断档或单步 `>0.85 m` / `>55°` 停止）。
2. **连续时间 6DoF 点对面 ICP（`solve_ct6dof_trajectory_v12` + `deskew_scan_with_local_odom` + `transform_points_ct6dof_v10`）**：
   - 局部子图构建（`build_balanced_target_pcd` / `build_balanced_source_pcd`）：`<0.60 m` 车身自滤、50/50 地面/立面均衡采样、**真实估计地面法向（`0.85 m` 混合半径）**、结构匹配半径严格锁定 `20.0 m`，点对面 ICP（`TukeyLoss k=0.06`），单向最多 `80` 运动扫、`consec_reject >= 6` 截断；若运动扫描不足则回退静止扫描确保 `n_active_scans >= 8`。
   - **R550 物理速度毛刺门**：`odom_spike = (step_m > 0.45) or (dyaw > 25.0) or (step_m / dt_step > 2.2) or (dyaw / dt_step > 90.0)`，触发时改用 `last_acc_T` + `coarse_thr=0.40` 初始化，避免轮速跳变拉偏 ICP。
   - **安全纵向退化保护**：仅当 `not odom_spike`、`step_m >= 0.02`、`corr_deg_raw <= 3.5°` 且 `icp_proj / odom_len < 0.45` 时生成替代纵向位移候选位姿，且**仅当 `eval_cand.fitness >= eval_res.fitness - 0.03` 且精细 RMSE `<= max(rmse_used + 0.008, 0.058)`** 时采纳，防错步污染轨迹。
   - **地面 10 cm 垂向一致性与步进检查（`gnd_ok` & `step_vert_ok`）**：要求地面子图 10 cm 评估满足 `gnd_rmse10 <= 0.058` 且（当 `submap_adds >= 3` 时不同时出现 `gnd_fit10 < 0.45 and gnd_rmse10 > 0.048`）；单步要求 `|dpitch| <= 2.5°`、`|droll| <= 2.5°`、`|dz| <= 0.045 m`。
   - **三级通过门槛（均须 `step_vert_ok and gnd_ok`）**：标准档（`fit>=0.55 & rmse<=0.062` 或 `fit>=0.78 & rmse<=0.068`）、开阔广场低结构豁免（`corr_xy<=0.08, corr_z<=0.025, corr_deg<=3.0, fit>=0.42, rmse<=0.060`）、打滑容忍档（`fit>=0.78, rmse<=0.068, corr_deg<=20°`）。
   - 相机曝光时刻 `t_img` 用 CT-6DoF SLERP 插值求 `T_img_from_anchor`。
3. **7-band 3D SOR + 刚体车体锚定调平（`sor_prefilter_roi` + `fit_chassis_anchored_road_plane_v12`）**：
   - 全程在刚体车体系内工作（**零 IMU 旋转**）。MSAC + 3 次加权约束重拟合围绕标称轮地高度 `CHASSIS_C_CENTER_M = 0.178 m`，强制 `c ∈ [0.155, 0.205] m`、`tilt <= 4.5°`（`lam_below = 0.15`, `w_c_prior = 40.0`）。
   - `_project_abc` 投影策略：当 `c` 触及上下边界裁剪时，**固定裁剪后的 `c` 用 `lstsq` 重解斜率 `(a, b)`** 并继续夹紧 `tilt <= 4.5°`，避免截断 `c` 抬偏整片平面。注：`4.5°` 上限会有意消去 `≤4.5°` 的车身俯仰/轻倾，而在 `>5°` 的真实草坡/陡坡（如 `r01_000240..243`）上保留剩余真实横坡信息。
4. **Cand R1 栅格聚合与输出 Schema（`elevation_grid_v12` + `compute_grid_visibility_v12`）**：
   - 计算点到 `abc_v12` 平面有符号法向高程；同格 `max - min > 8 cm` 时用坡面感知下表面裁剪并置 `overhang_mask`；`>0.50 m` 标 `obstacle_mask`；过滤 `h > 3 cm` 的单圈噪点、孤立 `n=1` 格和 2D 局部尖峰；按 `K=80 [-20, 20) cm @ 0.5 cm` 溢出钳位（`|h| >= 19.75 cm` → `k=0`/`79` 并置 `overflow_mask`）；生成 `256×640` 去天空裁剪可见掩膜 `vis_mask` 与全幅 `vis_mask_full`。
   - **真值 `.npz`（`gt_npz/<rec>/<sid>_gt_v12.npz`）字段**：`gt_cm`, `bin_idx`, `valid_mask`, `vis_mask`, `vis_mask_full`, `overflow_mask`, `overhang_mask`, `obstacle_mask`, `count`, `n_scans`, `spread_cm`, `plane_abc`, `base_height_base_m` (`0.178`), `R_level`, `T_img_from_anchor`, `T_base_laser`, `roi_x`, `roi_z`, `resolution`。
   - **复栅格点云 `.npz`（`aligned_pts/<rec>/<sid>_aligned_body_pts_v.npz`）字段**：`pts_body_v`, `scan_ids`, `plane_abc`。

#### 4.1.3 Phase 1 完成情况与全量 3,950 帧实测指标

48 进程并发生成耗时 `312.3 s`，**全量 3,950 / 3,950 帧全部成功（`error_count=0`，`g0_pass=3950/3950`，`g4_pass=3950/3950`）**。以下统计源自 `/data/lixl/protrav_project/gt/roscar_v12/gt_v12_summary.json`（全量 3,950 帧质量基准）：

| 统计分组（帧数 / 驻停帧） | `vis_cov_all` (p05 / p50 / mean) | `vis_cov_moving` (p05 / p50) | `p50_cm` (p05 / p50 / p95) | `spread_p50` (p50) | `icp_fit` (p50) | `c_m` / `tilt_deg` (p50) | `overflow` / `obstacle` 帧 |
|---|---|---|---|---|---|---|---|
| **Overall（3,950 / 76）** | 49.3% / 87.9% / 82.5% | 52.4% / 88.2% | -0.78 / +0.01 / +0.92 cm | 0.476 cm | 0.870 | 0.180 m / 0.935° | 316 / 253 |
| **`r01`（1,792 / 74）** | 27.7% / 86.6% / 79.4% | 52.1% / 87.4% | -1.02 / +0.01 / +2.59 cm | 0.506 cm | 0.859 | 0.162 m / 1.61° | 105 / 41 |
| **`r03`（265 / 0）** | 64.0% / 89.7% / 87.8% | 64.0% / 89.7% | -0.10 / -0.01 / +0.06 cm | 0.334 cm | 0.870 | 0.182 m / 0.38° | 1 / 0 |
| **`r04`（1,893 / 2）** | 54.1% / 88.4% / 84.7% | 54.3% / 88.4% | -0.49 / +0.01 / +0.31 cm | 0.475 cm | 0.876 | 0.188 m / 0.70° | 210 / 212 |

**验收核查结果**：
- 清理旧代码后复跑 `unittest discover -s /data/lixl/protrav_project/code/gt_v12 -p "test_*.py" -v`：**5/5 全部通过**（`2.677 s`）；
- 原始数据集 `manifest.csv` SHA256 核对一致（`9cc218acfbe82ae6971eaab05e9b980e79f09674d938e78a23ac513931f5fb05`），无任何修改；
- 在线服务 `127.0.0.1:18879` 全部接口及单帧删除/回收站恢复闭环实测通过；`qc_distributions.png` 及关键问题帧（`r04_000014` `vis=84.7%`、`r04_000544/545`、`r03_000363` `cov=99.7%` 等）均已完成目视复核。

#### 4.1.4 历史产物清理与交互式网页数据清洗机制

1. **旧版 GT 与冗余代码磁盘清理（共释放约 5.9 GB）**：
   - 先将 `code/gt_v12/` 重构为全自包含模块（核心复用抽入 `gt_base_ops.py` 并通过 5/5 单测）后，安全删除：
     - 废弃 GT 与预览目录：`/data/lixl/protrav_project/gt/{roscar_v10, roscar_v10_preview, roscar_v11, roscar_v11_preview, roscar_v12_preview}`；
     - 废弃代码与一次性对比脚本：`/data/lixl/protrav_project/code/{gt_v10, gt_v11}` 及 `code/gt_v12/{compare_v11_vs_v12.py, compare_user_manhole_bump.py, compare_v121_vs_v122.py}`。
   - 严格只读原样保留：`/data/lixl/roscar_dataset_20261207/`、`/data/lixl/bags_extracted_20261206/`、`/home/lixl/Project/`、`/data/lixl/protrav_project/code/abc/`。
2. **本地交互式质检与磁盘同步删帧服务（`http://127.0.0.1:18879`）**：
   - 由 `/data/lixl/protrav_project/code/gt_v12/serve_v12_viewer.py` 常驻提供，内置 `/`（总览报告与分布图）、`/browse`（支持按 `low_cov` / `high_overhang` / `high_spread` / `high_relief` / `high_tilt` / `overflow` / `parked` / `tail` / `error` 过滤及 `cov_asc` / `ovh_desc` / `spread_desc` / `ovf_desc` / `tilt_desc` / `p50_abs_desc` 排序，支持单删、批量勾选删、Lightbox `D` 键快捷删）、`/trash`（回收站恢复与永久清理）、`/render/<sid>.jpg`（实时渲染零锚定 RGB + 居中起伏 BEV + 全量程 BEV 三联图）及 `POST /api/{delete,restore,empty_trash}`。
   - 删帧即刻原子同步至 `/data/lixl/protrav_project/gt/roscar_v12/`：把该帧 `gt_npz`、`aligned_pts`、`meta` 及采样图移入 `_deleted/`（不触碰原始数据集），并重写 `gt_v12_manifest.csv`、`gt_v12_deleted.json` 与 `gt_v12_summary.json`。
3. **四级优先级筛选规范与当前清洗状态**：
   - **P1 高悬空重影 & 高离散**：`filter=high_overhang` (`>=500`) / `sort=ovh_desc`、`spread >= 0.8 cm` (`spread_desc`) —— 删陡坡爬坡分层重影条带，保留仅路边墙体/灌木/井盖边缘标黑点的有效帧；
   - **P2 低覆盖 & 静止**：`vis < 50%` (`cov_asc`) & `parked` —— 删长时间驻停导致 `vis < 30%` 的极稀疏帧（集中于 `r01` 74 帧）；
   - **P3 大面积溢出 & 偏置**：`overflow` (`ovf_desc`) & `p50_abs_desc` —— 删整条路面大片品红饱和帧，保留仅路缘/障碍物边缘正常溢出的帧；
   - **P4 高横坡**（`tilt >= 2.5°`, `tilt_desc`）：按训练目标取舍（如 `r01_000240..243` 平滑大草坡：若学非铺装横坡可保留，若专攻微起伏平路可批量剔除）。
   - **当前进度（截至 2026-12-10 21:07）**：用户已通过网页筛选剔除 **52 帧**（移入 `_deleted/`，详见 `gt_v12_deleted.json`），当前活跃保留 **`3,898` 帧**。

#### 4.1.5 Phase 1 踩坑与排错全记录（13 项经验教训）

| # | 踩坑现象与典型故障帧 | 根本原因 | 最终修复与定型规则（V12.2） |
|---|---|---|---|
| 1 | **V10.1 自由平面拟合飘移/跳变**：`r01_000561..563` 同草地在几秒内由 `-5 cm` 跳至 `+5 cm`；`r01_000633` 1,096 格品红溢出 | 无高度与倾角约束的逐帧 MSAC 平面在双台阶/深草窝处发生翻面或整体上下漂移 | 车体锚定平面：`c ∈ [0.155, 0.205] m`（围绕 `0.178 m`）、`tilt ≤ 4.5°`、`w_c_prior = 40.0` |
| 2 | **V11 Mode B 刚体不调平固定 `0.178 m`**：`r01_000014` 整片路面变 `-9.1 ~ -19.6 cm` 假蓝色，全集 957 帧误溢出 | R550 轴距仅 ~17.2 cm，微小俯仰 `+1.4°..+1.7°` 在 `z = 4.08 m` 处杠杆放大成 `~10–12 cm` 假高程 | 必须做车体锚定小倾角调平（不可固定死水平面），将全集溢出帧压降至 `316` 帧 |
| 3 | **V11 Mode A 直接用 IMU `R_level` 旋转调平**：减速带/草地颠簸相邻帧高程突变 `10.7 cm` | R550 `/imu/data` 受线加速度与颠簸干扰产生 `±3°–6°` 俯仰姿态毛刺 | **永久废弃 IMU 直接旋转**，全程在刚体车体系内拟合锚定平面（零 IMU 旋转） |
| 4 | **开阔直路 ICP 纵向退化锁环**：`r03_000363..366` 车行 `4.2 m` 却锁成 `Span = 0.13 m`（`cov = 52.7%–59.7%`） | 宽阔沥青路缺前向墙体约束时，点对面 ICP 把每圈点云吸回锚定帧地面环线上 | 增加纵向退化保护：`icp_proj / odom_len < 0.45` 时启用里程计前向分量补偿（`r03_000363 → 99.7%`） |
| 5 | **强行将地面法向锁死纯竖直 `up_laser`（V12.1 过渡试验）**：`r01_000633` 出现 `overhang=753`、`spread=0.816 cm` | 失去坡面水平斜率约束后，斜坡草窝上的点云发生垂直 `z` 漂移 | **废弃纯竖直法向**，恢复 `0.85 m` 混合半径真实估计地面法向并保留纵向保护（`ovh=0, sp=0.55 cm`） |
| 6 | **扩大结构匹配半径 `20 m → 35 m`（V12.1 过渡试验）**：`r01_000633` 15 cm ICP fitness 腰斩约 50% | 16 线激光在 `20–35 m` 垂向线距达 `~1.2 m`，远端稀疏建筑点稀释有效近场匹配 | 结构点距离上限严格锁定 **`20.0 m`** |
| 7 | **减速带轮速打滑误拒 ICP**：`r03_000128/141` 覆盖塌缩至 `6.8%` | 过减速带打滑时真实位姿偏离里程计 `>5°` 触发 `corr_deg <= 5°` 拒收且 `dyaw > 25°` 断窗 | 增加滑移容忍通过门 `accepted_slip`（`fit>=0.78 & rmse<=0.068` 时放宽 `corr_deg<=20°`）与 `consec_reject >= 6` |
| 8 | **50 ms 轮速毛刺欺骗纵向保护（V12.1）**：`r04_001882..1905` 连续 23 帧断链（`cov = 13.7%–19.0%`） | 50 ms 内出现 `0.20 m / 12.36°`（即 `4.0 m/s, 247°/s`）异常编码器跳变绕过 `step_m > 0.45`，`guarded_long` 盲目覆盖准确 ICP | V12.2 加 R550 物理速度毛刺门（`>2.2 m/s` 或 `>90°/s`），且候选替代须通过 `fitness >= res_fit - 0.03` 与精细 RMSE 校验 |
| 9 | **固定 `±24` 采样窗在长停车帧耗尽（V12.1）**：`r04_000013..000025` 等 94 帧仅 `vis = 5.6%` | 小车原地停 15 s 后驶过前方同区域，固定 `±24` 样本（仅 `1.2 s`）全部耗在静止期 | V12.2 改用运动感知 `±120` 扩窗，跳过静止段凑齐 24 个运动样本（`r04_000014`: `5.6% → 84.7%`） |
| 10 | **裁剪 `c` 后未重求斜率 `(a,b)`（V12.1）**：`r04_000544` 突然 `p50 = -4.94 cm`（`inl = 9.8%`），与 `545` 跳变 `5.46 cm` | 接近上坡时自由 OLS 得 `c = 0.248 m`，直接截断为 `0.205 m` 而沿用旧 `b = -0.0358` 把整片路面错误抬高 ~5 cm | V12.2 在 `_project_abc` 裁剪 `c` 后固定 `c` 用 `lstsq` 重解 `(a, b)`（`544→545`: `+0.58→+0.74 cm`, `inl=59.5%/55.9%`） |
| 11 | **爬陡坡建筑锁死俯仰产生重影条带（V12.1）**：`r04_000545..548` 出现 `1,816–3,061` 格黑色悬空与品红条纹 | 2D odom 初值 + 50% 建筑立面将多帧吸在 `pitch ≈ -0.2°`，`+6.86°` 爬坡地面漂高 `+4..+10 cm` 却通过宽松总 RMSE | V12.2 新增地面 10 cm 垂向硬检 `gnd_ok` + 步进 `step_vert_ok`（`r04_000545` `ovh: 1816→54`；极端坡口残留通过 18879 剔除） |
| 12 | **开阔广场低 fitness 误拒（V12.1）**：`r04_001502` `vis = 22.4%` | `1.1 m/s` 高速过广场且建筑 `>20 m`，准确 ICP 的 15 cm `fit = 0.496–0.544 < 0.55` 被误拒 | V12.2 增设强一致性开阔豁免 `accepted_open`（`fit>=0.42, rmse<=0.060, corr_xy<=0.08, corr_z<=0.025, corr_deg<=3.0`，`r04_001502 → 99.4%`） |
| 13 | **工程与运维陷阱三则**：重跑漏更新、删进程自杀、Python 3.7 ABI 冲突 | (a) `--resume` 只检 `status=='ok'` 跳过旧版 V12.1 文件；(b) `pkill -f "serve..."` 匹配自身命令行自杀；(c) `isfusion` 为 Python 3.7.16，多进程抢核 | 强制校验 `version=='V12.2_LevelGuardClean'` 才跳过；用 `[s]erve...` 或 PID 杀进程；禁 `:=`/PEP 585 并锁单线程 BLAS/OMP/cv2 |

### 4.2 Phase 2：锁定 ROI、数据集划分与 A100 模型训练/复用重评（✅ 全部完工）

> 完整实验数据、6/6 单测记录与工程排错详见 [`docs/HANDOFF_PHASE2_20261211.md`](./docs/HANDOFF_PHASE2_20261211.md)、[`results/phase2_stageA_summary.md`](./results/phase2_stageA_summary.md) 与 [`results/stageB_ablations/stageB_summary.md`](./results/stageB_ablations/stageB_summary.md)。

- **P2.1 数据集划分（✅ 已冻结，`/data/lixl/protrav_project/splits/`）**：基于冻结 `gt_v12_manifest.csv`（`3,708` 活跃帧：`r01=1,641`, `r03=264`, `r04=1,803`，SHA256 `4fb259...f9fd`）：
  - `block60`（60 帧时间块，70/15/15，≥5 帧保护带，训练集静止帧 stride-5 去重）：`train=2,466` / `val=542` / `test=543`（丢弃保护带 `156`、静止去重 `1`，跨划分最小间隔 `min_cross_split_rec_idx_gap = 6`）。
  - `loro_r03`（留一录制）：`train=2,858`（`r01+r04`）/ `val=482`（`r01+r04`）/ `test=264`（未见 `r03`），跨划分最小间隔 `6`。
- **P2.3 零重训不确定性重评（✅ 已完成，`/data/lixl/protrav_project/results/zero_retrain/`）**：
  - **`RSRD-dense`（E2 / E10）**：完成 4 方法 × 3 seeds（`307/1101/2202`）× 17 条件评测，clean MAE 复现 Table I 精度 `<= 0.0004 cm`（`S_free=1.1843`, `RoadBEV+Aug=0.9624`）。`S_free` 经 5-fold 交叉拟合标量 `T` 后 clean `ECE_cdf: 0.062 → 0.017`、`NLL: 2.690 → 2.423`（3-seed 集成 `2.298`），且在 `rot_pitch_-5°` 下显著优于 `RoadBEV+Aug`（MAE `1.645 vs 2.884 cm`，NLL `2.747 vs 3.508`，`ECE_cdf 0.052 vs 0.160`）。
  - **`data1`（E3 / E4 / E10）**：`1,205` val 拟合 `T`/`T(z)`、`988` test 评测，Table III 3-seed 复现误差 `<= 0.0003 cm`。单目 **`EF-Elev_mono`**（`T=1`: MAE `2.0236 ± 0.0713`, NLL `2.7907`；`T_scalar`: MAE `2.0116 ± 0.0806`, NLL `2.7803`, `ECE_cdf 0.0260`, `ECE_conf 0.0183`, CRPS `1.6375`, `AUROC@1cm 0.8103`；3-seed 集成 MAE `1.9206`, NLL `2.7291`）在**所有指标上全面优于双目基线 `RoadBEV+Aug (stereo)`**（`T=1`: `2.2446 ± 0.0480`；`T_scalar`: `2.2519 ± 0.0315`, NLL `3.0723`, `ECE_cdf 0.0562`, CRPS `1.8225`）。
- **P2.2 Stage A：ROS 小车 E6 主对照 + E13 + Seed-307 LR 消融（✅ 已完成，`/data/lixl/protrav_project/results/{e6_roscar,e6_lr_ablation}/`）**：
  - **E6 3-seed（`block60`, 30 epochs FP32）**：`EF-Elev-ROS` clean `T_scalar` 3-seed MAE `1.5405 ± 0.0193 cm`（集成 `1.5079`），NLL `2.4770`（集成 `2.4261`），`ECE_cdf 0.0128`，`ECE_conf 0.0231`（集成 `0.0081`），`Ovf_AUROC 0.9629`；`RoadBEV-mono+Aug` clean `T_scalar` 3-seed MAE `1.4934 ± 0.0421 cm`（集成 `1.4521`），NLL `2.4199`，`ECE_cdf 0.0156`。
  - **姿态扰动 & E13**：`EF-Elev-ROS` 在 **`pitch ±3°`（`1.705 vs 1.733 cm`）**、**`pitch ±5°`（`2.333 vs 2.413 cm`）**、**`pitch +5°`（`2.153 vs 2.469 cm`）**、铺装段 **`r03`（`0.504 vs 0.636 cm`）** 及 **E13 `fx=570.34`（严格不变 `1.541 vs 1.611 cm`）** 胜出，且跨种子方差减半（`0.019 vs 0.042`）。
  - **溢出指标发现**：6,757 个测试溢出像素上 `Overflow_AUROC = 0.9629`，但单 bin `P_ovf = p_0 + p_79` 的 `Recall@0.5 = 0.000`（`Recall@0.2 = 0.0415`），因概率质量分布于顶部多 bin；Phase 3 应使用尾概率 $P^+(\tau)$ 或标定阈值。
  - **Seed-307 LR 调度与 WD 消融**（`constant` vs `cosine` vs `onecycle+wd=1e-3`）：三组均在第 `5–7` epoch 见顶（`val_MAE 0.757–0.781 cm`，系从零学 2D→BEV 几何所致而非缺 LR 衰减）；`cosine` 压低 NLL/`ECE_cdf` 并在 `pitch ±5°` 上反超 `roadbev_mono_s307`（`2.2959 vs 2.3080 cm`），但纯改 LR 不缩小 ~0.05 cm clean 差距，因此跳过重跑 E6 三种子，直接进 Stage B 验证 `E7` 迁移初始化。
- **P2.2 Stage B（✅ 已完成，Seed 307，`/data/lixl/protrav_project/results/stageB_ablations/`）**：
  - **`E7`**：去掉 AFS（`e7_no_afs_s307`）致 Clean MAE 退化至 `1.5568 cm`（`+0.027 cm`）、`ECE_cdf 0.0292`，确认 AFS 有效；`data1` 迁移初始化（`e7_init_data1_s307`）Clean `1.5900 cm`（仅 `pitch ±5°` 降至 `2.2637`），受大车平视域差限制未优于 ImageNet 主方案，**保留 ImageNet 初始化为 E6 主方案**。
  - **`E9`**：`e9_strict_mask_s307` 将 `Overflow_Recall@0.2/0.10/0.05` 与 `Tail15/18_Recall@0.2` 全部归零（`0.0000`），而钳位主方案保持 `Ovf_AUROC = 0.9517`、`Ovf_R@0.05 = 0.3444`、`Tail15_R@0.2 = 0.1869`，实证 D7 溢出钳位不可或缺。
  - **`E14`（`loro_r03` 未见 `r03` 264 帧）**：Clean 接近持平（`0.4045 vs 0.3877 cm`, NLL `1.3944 vs 1.3922`），而 **`pitch ±2°`（`0.4605 vs 0.6112 cm`）**、**`pitch ±3°`（`0.6243 vs 0.8373 cm`）** 与 `pitch -5°`（`1.1289 vs 3.3828 cm`）上 `EF-Elev-ROS` 显著领先 ~25%。
  - **`E15`（`480×640` 全幅）**：峰值显存 `+69%`（`16.42 vs 9.71 GB`）、耗时 `+53%`，且 Clean MAE（`1.5929`）、NLL（`2.6170`）与 `Ovf_AUROC`（`0.4062`）均劣于 `256×640` 去天空主规格。
  - **`export_onnx_trt.py` §3.7 等价校验（543 帧）**：`ExportableProTravEFElev`（展开 `query_chunk=720` + `avg_pool2d`）TorchScript 差值 `0.0`，FP32 vs TRT-style FP16 4/4 门限全过：`|Δμ|_p99 = 0.0215 cm`、`|Δσ|_p99 = 0.0123 cm`、`ΔMAE = 0.00015 cm`、代价一致率 **`99.95%`**，A100 B=1 推理 `10.30 ms`（`97.1 Hz`）。
- **Gate 2 结论**：**✅ 通过**——校准 `ECE ≤ 0.05` 三数据集全通过；`≥2°–5°` 扰动（含跨录制 `r03`）与标定偏移下 `EF-Elev-ROS` 显著占优；FP16 导出等价全过，准予进入 Phase 3。

### 4.3 Phase 3：不确定性传播、ROS1/Orin Nano 部署与真车闭环

- **P3.1 最小新增代码清单（全部位于 `/data/lixl/protrav_project/code/protrav_ros/`，`abc/` 零修改）✅**：
  - `model_factory.py`（配置驱动 `ProTravEFElev` + `RoadBEVRawLogitsWrapper`）
  - `roscar_dataset.py`（读取 `gt/roscar_v12/gt_v12_manifest.csv` 与 `gt_npz/*_gt_v12.npz`、配置化 `K/T` 与 V12.2 车体锚定平面 `abc` 替代硬编码 `origin_y_m=1.1`、`BORDER_REFLECT` 增强）
  - `train_roscar.py` / `eval_roscar.py`（FP32 训练与分段/分子集/不确定性评测）
  - `uncertainty.py`（温度拟合、矩/熵/$P_{\mathrm{ovf}}$、PIT 相关长度拟合、Gaussian copula 采样、解析相关回退）
  - `traversability.py` & `eval_propagation.py`（`9×7` 足迹坡度/粗糙度、`3×3` 台阶、掩码真值、$J$、`CVaR_0.125`/`CVaR_0.25`/`UCB` 与三数据集 E11/E12 评测）
  - `replay_planner.py`（离线反事实走廊 MPPI 回放与 `block60`/`loro_r03` 盲区滚动记忆回放）
  - `export_onnx_trt.py`（`avg_pool2d` 替换、`query_chunk=720` 固定切片展开、opset≥16 ONNX → Orin Nano TRT FP16 引擎与 §3.7 等价测试）
  - `ros1_deploy/`（ROS1 Noetic + Jetson Orin Nano 8GB 纯 NumPy + TRT 部署包：`rolling_map.py`、`numpy_traversability.py`、`trt_infer.py`、`protrav_ros1_node.py`、`config/move_base_protrav.yaml`、`launch/protrav_nav.launch`、`scripts/{build_trt_engine_orin.sh,export_orin_bundle.py}`）
  - `configs/roscar_ef_elev.yaml` & `tests/{test_protrav_ros.py,test_phase3.py}`（PIT/Copula、掩码真值不变性、纯 NumPy vs PyTorch 等价、`OccupancyGrid`/`GridMap` 轴翻转、80-bin 钳位、MPPI 避障单测，13/13 通过）
- **P3.2 离线反事实回放（ROS V12.2 + `data1` + RSRD）✅**：对比确定性 RoadBEV / 确定性 EF-Elev / 独立 / 解析相关 / Copula+UCB / **Copula+CVaR**，含 `0–5°` 合成俯仰扰动与 `e13_fx570` 标定偏移扫描，并完成 `block60_test` / `loro_r03_test` 盲区滚动记忆回放；结果与 4 张论文级英文图表已写入 `results/phase3_propagation/`、`results/phase3_replay/`、`results/phase3_figures/` 及 [`results/phase3_summary.md`](./results/phase3_summary.md)。
- **P3.3 R550 真车闭环与 Orin Nano 8GB 性能测试（⏳ 待上车执行 `E16/E17`）**：
  - 部署包：`results/phase3_orin_bundle/` 已导出 `Lz.npy`、`Lx.npy`、`protrav_ef_elev_256x640_ts.pt`、`orin_bundle_meta.json` 与纯 NumPy CPU 基准 `cpu_benchmark.json`（`torch_imported: false`），待上车用 `build_trt_engine_orin.sh` 编译 Orin FP16 TRT 引擎；
  - 场地：利用已确认场地元素（**路缘、减速带、草地**），对比确定性基线 vs 确定性 EF-Elev vs 概率 EF-Elev（`CVaR` 主、`UCB` 对照），每场地每方法 ≥10 次；
  - 指标：成功率、碰撞/卡滞/干预（每 100 m）、最小间隙、实际速度/时间、IMU roll/pitch RMS & 竖直加速度 RMS；Orin Nano 8GB 实测分阶段延迟（TRT 推理 / Copula / Costmap / `move_base`）、Hz 与峰值内存。

---

## 5. 论文重构蓝图与实验/消融总表（保留 v1.0 Table III 更正与全部实验编号）

### 5.1 标题、贡献与 Table III 更正
- 首选标题：*Calibration-Free Monocular BEV Elevation with Spatial Uncertainty Propagation for Risk-Aware Off-Road Navigation*
- 贡献：C1 免标定单目 BEV 高程（EF-Elev + AFS）；C2 温度校准 + PIT-copula 空间相关不确定性传播；C3 风险感知可通行性与 ROS1 小车实车集成；C4 RSRD-dense、大车非铺装路 `data1`、R550 小车离线+闭环三层验证。
- **Table III 口径更正（必须执行）**：将 `ef_elev_paper.tex`（摘要 `:35`、Table III `:242-258`、图 6 `:263`、正文 `:268`）中的 `data1` 基线由误写的“单目 seed307 (`2.250` vs `1.984`)”更正为 **`stereo RoadBEV+Aug` 3-seed mean±SD（`2.244±0.048` vs 单目 EF-Elev `2.023±0.068 cm`, −9.85%）**，并显式标注高运动子集/CI 口径。

### 5.2 实验/消融总表

| ID | 实验 | 数据/平台 | 类别 | 优先级 |
|---|---|---|---|---|
| E1 | RSRD-dense Table I/II（MAE/RMSE/效率）| RSRD-dense | **保留复用** | — |
| E2 | RSRD 不确定性（NLL/ECE/CRPS/AUSE/AUROC × 17 扰动条件）| RSRD-dense | **低成本重评 ✅** | P0 |
| E3 | `data1` Table III 3-seed + 双目标注更正 | `data1` | **保留复用（改口径） ✅** | P0 |
| E4 | `data1` 不确定性 + 温度拟合 | `data1` | **低成本重评 ✅** | P0 |
| E5 | `data1` 单目 RoadBEV+Aug 3 seeds（同输入对照）| `data1` | 新增实验 | P2 |
| E6 | R550 小车 `EF-Elev-ROS` vs `RoadBEV-mono+Aug`（`96×60@3cm`, 3 seeds + LR 消融）| ROS V12.2 | **新增实验 ✅** | P0 |
| E7 | R550 小车 `w/o AFS`；`data1` 迁移初始化；`sampler_max_px∈{12,16}` | ROS V12.2 | **新增实验（Stage B） ✅** | P1 |
| E8 | ROI 消融（仅当目标速度 `>0.9 m/s` 触发）| ROS V12.2 | 条件触发 | P2 |
| E9 | 溢出钳位 vs 严格掩膜消融（80-bin 边界障碍召回）| ROS V12.2 | **新增实验（Stage B） ✅** | P1 |
| E10 | 温度校准：`T=1` / 标量 `T` / `T(z)` / 3-seed 集成 | 三数据集 | **低成本重评 ✅** | P0 |
| E11 | 空间传播：确定性 / 独立 / 解析相关 / Gaussian Copula ($M=16,32$) | 三数据集 | **新增实验 ✅** | P0 |
| E12 | 风险度量：`CVaR(α∈{0.125,0.25})` vs `UCB(β∈{1,2})` | 三数据集 | **新增实验 ✅** | P0 |
| E13 | 标定误差敏感性（RoadBEV 用 `fx=570.34` 推理 vs EF-Elev）| ROS V12.2 | **新增实验 ✅** | P1 |
| E14 | 留一录制泛化（测 `r03`）| ROS V12.2 | **新增实验（Stage B） ✅** | P1 |
| E15 | 输入裁剪消融：去天空 `256×640` vs 全幅 `480×640`（精度与 Orin Nano 耗时）| ROS V12.2 + Orin Nano | **新增实验（Stage B） ✅** | P1 |
| E16 | R550 真车闭环（路缘/减速带/草地：确定性 vs 概率 CVaR/UCB）| 真车 | 新增实验（待上车） | P0 |
| E17 | Orin Nano 8GB TRT FP16 分阶段延迟/内存与 FP32 等价校验 | Orin Nano 8GB | 新增实验（待上车） | P0 |

---

## 6. 统一项目资产、代码与产物索引表

| 类别 | 路径 | 说明 | 权限 |
|---|---|---|---|
| 论文 | `/data/lixl/protrav_project/paper/ef_elev_paper.tex` | EF-Elev 原稿（Table III 待更正）| 可编辑（改稿期）|
| 论文素材 | `/home/lixl/Project/roadbev_5mix/reo/paper/{lit_notes.md, related_work.tex}` | 文献笔记/相关工作 | 只读 |
| 代码（发布版）| `/data/lixl/protrav_project/code/abc/`（含 `docs/SELF_COLLECTED_MULTISEED.md`、`SHA256SUMS.json`）| EF-Elev/RoadBEV 证据仓 | **只读**（保持 SHA）|
| 代码（历史）| `/home/lixl/Project/roadbev_5mix/{reo, bev_height_core}`；`reo/experiments/{exp26,exp28,exp30,data1_*}` | 训练脚本/实验记录 | 只读 |
| 检查点 | `reo/release/ef_elev_paper_20261016*`、`ef_elev_ablation_20261017*`；`/data/lixl/roadbev_experiments/data1_*` | RSRD final50；data1 全 epoch | 只读 |
| ROS 原始数据 | `/data/lixl/roscar_dataset_20261207/`（3,950 对；`manifest.csv` SHA256 `9cc218...fb05`）、`/data/lixl/bags_extracted_20261206/`、`/data/lixl/bags/bags/` | 原始 bag/PNG/PCD（无深度话题）| **只读** |
| 历史 GT 交接与 V5 标定 | `/data/lixl/bag_extract_tools/HANDOFF_ROSCAR_GT_20261208.md`；`roscar_dataset_20261207/gt_preview/{projection_diagnosis_v4, calibration_planb_v5, ct6dof_gt_v8, robust_plane_v9}` | V1–V9 历程与 V5 Plan B 标定文件 | 只读 |
| 规则与方案 | `/data/lixl/protrav_project/{PROJECT_RULES.md, PROTRAV_EXPERIMENT_PLAN.md}` | 本项目规范与 v2.4 路线图 | 维护 |
| **Phase 2 交接文档（✅）** | `/data/lixl/protrav_project/docs/HANDOFF_PHASE2_20261211.md` | Phase 2 完整交接（Stage A + LR 消融 + Stage B + 导出等价）与 Gate 2 终判 | 维护 |
| **Phase 3 交接文档（✅）** | `/data/lixl/protrav_project/docs/HANDOFF_PHASE3_20261212.md` | Phase 3 离线全量结果、ROS1/Orin 部署包及真车 E16/E17 上车清单 | 维护 |
| **V12.2 GT 代码（Phase 1 ✅）** | `/data/lixl/protrav_project/code/gt_v12/`（`364K`：`gt_base_ops.py`, `gt_v12_core.py`, `batch_generate_gt_v12.py`, `build_v12_viewer.py`, `serve_v12_viewer.py`, `test_gt_v12.py`） | **自包含** V12.2 生成、渲染、网页删帧服务与 5 项单测（零 `gt_v10`/`gt_v11` 依赖） | 读写 |
| **V12.2 全量真值产物（Phase 1 ✅）** | `/data/lixl/protrav_project/gt/roscar_v12/`（`gt_npz/`、`aligned_pts/`、`meta/`、`gt_v12_manifest.csv`、`gt_v12_summary.json`、`gt_v12_deleted.json`、`_deleted/`） | 已冻结为 **3,708 帧活跃 / 242 帧移入 `_deleted/`**（SHA256 `4fb259...f9fd`） | 读写 |
| **V12.2 离线质检图件（Phase 1 ✅）** | `/data/lixl/protrav_project/gt/roscar_v12/qc_report/`（`31M`：`v12_full_qc_local.html` `30M` 142 张卡、`index.html`、`qc_distributions.png`、`samples/*.jpg`） | 可脱机独立打开的本地 QC 报告与 2×3 统计分布图 | 只读/服务 |
| **V12.2 在线筛选服务（运行中）** | `http://127.0.0.1:18879`（`/`, `/browse`, `/trash`, `/health`, `/render/<sid>.jpg`, `/api/{delete,restore,empty_trash}`） | `serve_v12_viewer.py` 常驻守护进程，实时看图并原子同步磁盘删帧 | 运行中 |
| **已清理（释出 ~5.9 GB）** | ~~`gt/{roscar_v10*, roscar_v11*, roscar_v12_preview}`~~、~~`code/{gt_v10, gt_v11}`~~、~~`code/gt_v12/compare_*.py`~~ | 确认无引用且 5/5 单测通过后已删除 | 已清理 |
| **冻结划分 `splits/`（P2.1 ✅）** | `/data/lixl/protrav_project/splits/{block60_{train,val,test},loro_r03_{train,val,test}}.csv`, `split_summary.json` | 60 帧时间块划分（2,466/542/543）与留一录制 `loro_r03`（2,858/482/264） | 只读基准 |
| **ProTrav 训练评测与部署包（Phase 3 离线 ✅）** | `/data/lixl/protrav_project/code/protrav_ros/`（含 `traversability.py`, `eval_propagation.py`, `replay_planner.py`, `make_phase3_figures.py`, `ros1_deploy/`, `tests/test_phase3.py`） | 训练导出、PIT-Copula 空间传播、反事实 MPPI 回放与 ROS1/Orin Pure-NumPy+TRT 部署包 | 读写 |
| **A100 训练权重 `runs/`（Phase 2 ✅）** | `/data/lixl/protrav_project/runs/{e6_*,e7_*,e9_*,e14_*,e15_*}` | 共 14 个完成训练目录（E6 6 个主对照 + 2 个 LR 消融 + 6 个 Stage B 消融） | 读写 |
| **实验结果 `results/`（Phase 3 离线 ✅）** | `/data/lixl/protrav_project/results/{zero_retrain,e6_roscar,e6_lr_ablation,stageB_ablations,phase3_propagation,phase3_replay,phase3_orin_bundle,phase3_figures,phase2_stageA_summary.md,phase3_summary.md}` | Phase 2 全部结果 + Phase 3 E11/E12 传播、P3.2 回放与盲区记忆、Orin 部署包与 4 张英文图表 | 读写 |

---

## 7. 进入 Phase 1 前确认状态（Checklist）

- [x] **板载算力**：Jetson Orin Nano 8GB（纯 TRT FP16 部署，不加载 PyTorch 运行时）。
- [x] **ROS 版本**：ROS1（Noetic）。
- [x] **本地规划栈**：使用现成规划栈（`move_base` + `costmap_2d` + `teb_local_planner`/`dwa_local_planner`，并可对比开源 ROS1 MPPI）。
- [x] **底盘参数**：R550 四驱车版（`266×206×147 mm`，`65 mm` 轮径 `R_w=3.25 cm`，`1.2 m/s` 极速 / `0.45 m/s` 续航；锁定 `h_clr=2.5 cm`、`θ_max=15°`、`r_max=1.2 cm`、足迹 `9×7` 格）。
- [x] **目标导航速度**：推荐巡航 `0.45–0.60 m/s`、高速测试 `0.80 m/s`，按 §3.8 三步现场试验最终锁死。
- [x] **相机安装**：固定安装（`pitch_up=+13.76°`、`z_min=1.467 m`，靠规划层 `odom` 滚动记忆补盲区）。
- [x] **深度流**：已核查 3 个原始 bag，确认无深度话题，无需深度基线。
- [x] **V9 漂浮点审计与 V10→V12.2 迭代定型**：已全面排查 V9/V10/V11/V12.1 共 13 项漂浮/调平/退化/毛刺/爬坡/运维陷阱，并在 `code/gt_v12/` 完成全自包含 **V12.2 (`V12.2_LevelGuardClean`)**。
- [x] **Phase 1 全量真值与旧产物清理**：3,950 / 3,950 帧全部成功（`error=0`），`gt/roscar_v12/`、`qc_report/`（`30M` 离线 HTML）已就位；5/5 单测通过；旧 GT 与废弃脚本清理释放约 **5.9 GB**；`127.0.0.1:18879` 交互式删帧网站在线稳定运行。
- [x] **闭环场地与训练资源**：具备路缘/减速带/草地；A100 用于离线 GT 与训练。
- [x] **人工洗帧冻结与 P2.1 数据划分**：基于 `http://127.0.0.1:18879` 人工筛选冻结 **`3,708` 帧**（移入 `_deleted/` `242` 帧），生成并校验 `splits/block60_*`（2,466/542/543）与 `splits/loro_r03_*`（2,858/482/264）。
- [x] **P2.3 零重训不确定性重评（E2 / E4 / E10）**：RSRD-dense 与 `data1` 3-seed parity（`<= 0.0004 cm`）及校准不确定性评测全部完成；单目 `EF-Elev` 在 `data1` 全指标超越双目 `RoadBEV+Aug`。
- [x] **P2.2 Stage A（E6 / E10 / E13）与 Seed-307 LR 消融**：ROS 小车 `EF-Elev-ROS` vs `RoadBEV-mono+Aug` 3-seed 主对照、标定敏感性（`fx=570.34`）及 LR/WD 对照消融全部完成，交接文档已写入 [`docs/HANDOFF_PHASE2_20261211.md`](./docs/HANDOFF_PHASE2_20261211.md)。
- [x] **P2.2 Stage B 与导出等价校验（E7 / E9 / E14 / E15 / §3.7 Parity）**：全部 6 项 Stage B 训练与单 run 评测、`export_onnx_trt.py` 固定切片 TorchScript 导出与 FP16 等价（`|Δμ|_p99=0.0215 cm`, 代价一致率 `99.95%`）全部通过，Gate 2 放行；总结已写入 [`results/stageB_ablations/stageB_summary.md`](./results/stageB_ablations/stageB_summary.md)。
- [x] **P3.1 & P3.2 空间传播、反事实回放、盲区记忆与 ROS1/Orin 部署包（E11 / E12 / `ros1_deploy/`）**：完成 `traversability.py`、`eval_propagation.py`（三数据集 E11/E12 实测）、`replay_planner.py`（走廊 MPPI 反事实回放 + `block60`/`loro_r03` 盲区滚动记忆）、`ros1_deploy/` 纯 NumPy+TRT 部署节点、`results/phase3_orin_bundle/` 与 4 张英文论文图，全量单测 13/13 通过；总结与交接已写入 [`results/phase3_summary.md`](./results/phase3_summary.md) 与 [`docs/HANDOFF_PHASE3_20261212.md`](./docs/HANDOFF_PHASE3_20261212.md)。
- [ ] **当前下一步（Phase 3 上车闭环 `E16/E17`）**：将 `code/protrav_ros/ros1_deploy/` 与 `results/phase3_orin_bundle/` 同步至 Jetson Orin Nano 8GB（ROS1 Noetic），编译 FP16 TRT 引擎并实测分阶段延迟/峰值内存（`E17`），在 R550 四驱车场地完成确定性 vs 概率 `CVaR/UCB` 真车闭环（`E16`）。

---

### 变更记录
- v1.0（2026-12-09）：首版终审裁决（`decision_verifier`）。
- v2.0（2026-12-09）：结合用户 11 项确认、R550 四驱车版规格表、原始 bag 话题核查及 V9 漂浮点诊断，将 ROI 下修为 `Cand R1 (96×60 @ 3 cm)`、输入裁剪为 `256×640`、高程定为 `80 bins [-20,20) cm` 溢出钳位、切换 ROS1 + Orin Nano 8GB 纯 TRT 方案、补齐速度确认法与 V10 抗漂浮清单。
- v2.1（2026-12-10）：记录 Phase 1 完工（V12.2 `3,950/3,950` 全量真值生成、实测分布指标、旧版 V10/V11 目录及冗余脚本 ~5.9 GB 清理、`127.0.0.1:18879` 交互网页同步清洗机制、产物精确索引与 13 项踩坑排错全复盘）。
- v2.2（2026-12-11）：记录人工筛选冻结 `3,708` 帧、P2.1 冻结划分（`block60` & `loro_r03`）、P2.3 RSRD/`data1` 零重训不确定性重评、P2.2 Stage A（E6 3-seed + E10 + E13）、Seed-307 LR/WD 对照消融结果及 `docs/HANDOFF_PHASE2_20261211.md` 资产索引。
- v2.3（2026-12-11）：记录 Phase 2 Stage B（`E7` AFS/`data1` 迁移、`E9` 溢出钳位、`E14` LORO-r03、`E15` `480×640`、`export_onnx_trt.py` §3.7 FP16 等价 4/4 全过）全面完工与 Gate 2 放行结论。
- v2.4（2026-12-12）：记录 Phase 3 离线阶段全面完工（E11/E12 三数据集空间传播、`P3.2` 反事实 MPPI 回放与盲区滚动记忆、`ros1_deploy/` + `phase3_orin_bundle/`、4 张出版图表及 `docs/HANDOFF_PHASE3_20261212.md`），明确待上车执行 `E16/E17`。
