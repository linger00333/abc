# EF-Elev R550 补充实验：复盘与下一步计划（2026-12-13，只读复盘，未跑任何实验）

> 拟存放位置：`/data/lixl/protrav_project/results/r550_v2/HANDOFF_CLAUDE_20261213_review_plan.md`（新文件，待授权）
> 本轮性质：只读。没有训练、推理或评测；A100 上没有写入；没有建分支、没有推送。
> 三类内容分开标注：**[论文]** = EF_Elve_v4_3_匿名.pdf 原有结论；**[复现]** = A100 上已有结果文件里的数字；**[分析]** = 本轮根据代码/配置/元数据做的推断，还没有实验验证。

---

## 0. 本轮读过的材料

- 论文：`桌面/EF_Elev_conf_source_ZH/不同版本/EF_Elve_v4_3_匿名.pdf`
- `results/r550_v2/HANDOFF_CLAUDE_20261213.md`、`results/r550_v2/REPORT.md`、`docs/HANDOFF_PHASE3_20261212.md`
- 结果：`T3_eval/paired_ci_table/{paired_group_ci_MAE.md,meta.json}`、`T4_attitude/{t4_attitude_summary.json,t4_attitude_bins.csv}`、`T6_planning/T6c/summary.csv`、`T6_planning/T6c_bumpy/{prereg,decision}.json`、`T6_planning/T6d_costmap/{prereg.json,decision.json,contrasts.csv}`、`T7_attitude_preview/gate_icp_mecanum/{criteria,decision}.json`
- 代码/配置（只读）：`code/protrav_ros/roscar_dataset.py`、`train_roscar.py`、`configs/roscar_ef_elev.yaml`、`runs/*/run_config.json`、`code/abc/src/ef_elev/geometry.py`、`code/gt_v12/gt_v12_core.py`、`gt_preview/calibration_planb_v5/best_calibration.json`
- 元数据：`splits/block60_{train,val,test}.csv`、`loro_r03_test.csv`（只看了 pitch/roll/tilt/c_m 这几列，没看任何模型误差）、`roscar_dataset_20261207/dataset_summary.json`、`gt/roscar_v12/gt_v12_manifest.csv`

---

## 1. EF-Elev 的核心主张与机制 [论文]

1. **问题**：标定式 BEV 方法按 `f_n = S(F, π(K R p_n))` 采样，车身俯仰/横滚让真实外参偏离静态标定；误差随距离放大。论文 Fig.1：RSRD 上俯仰 3° 时远端采样错位约 1.8 m。
2. **方法**：
   - 推理时不用 K、R，也不用姿态。度量 BEV query（3-D 位置编码）对带 2-D 位置编码的图像 token 做 cross-attention，对应关系靠内容学，不靠几何。相机转动时，图像内容按单应 H=KΔRK⁻¹ 平移，attention 可以“跟着内容走”。
   - AFS：用 attention 加权的 token 中心当锚点，在未池化的细特征上做有界偏移（±24 px）采样，找回 2×2 池化丢掉的厘米级起伏；只多 0.064 M 参数。
   - 训练只用 ±1° 俯仰/横滚旋转增强（p=0.5）；RoadBEV+Aug 用同样增强，并把投影改成 RδR（几何一致）。
3. **论文给出的证据**：RSRD-dense 联合 2–5° 下比 RoadBEV+Aug 低 11.6%–27.4%（Table I）；clean 和 1° 时 RoadBEV+Aug 更好（0.962 vs 1.184）；AFS 使 clean 1.241→1.184、单轴 1.419→1.327（Table II）；自采非铺装路 2.250→1.984（Table III，文中写“monocular RoadBEV+Aug”），高机动 139 帧 1.968→1.776。

### 1.1 为什么应该对姿态扰动更鲁棒 [分析]
标定式方法的特征“去哪取”由 K、R 写死，姿态一变，每个 BEV 格都取错位置，远端错得最多。EF 的取样位置由 query–token 的内容相似度决定，图像整体平移时 attention 峰值可以跟着移动。代价是近标定姿态时精度不如直接按像素索引（论文 clean/1° 结果，R550 的 T3 clean 也一样）。

### 1.2 为什么对俯仰有效、对横滚无效：R550 几何估算 [分析，用标定文件手算，待 CPU 脚本复核]
由 `best_calibration.json`（fx=523.65，相机光轴上仰 13.76°）和 `T_camera_optical_from_base` 推得：相机在 base 原点前方约 0.107 m、上方约 0.076 m；路面在 base 原点下方约 0.178 m（`base_c_m`），所以**相机离地约 0.25 m**。ROI 为 z∈[1.2, 4.08] m。
- **掠射角极小**：远端（z=4.08）的俯角只有约 3.7°，只比地平线低约 36 px；整个 ROI 在原图里只占约 v=404–480 这 **~76 行**（z<~1.42 m 的部分在画面下沿之外）。远端每个 3 cm 格对应不到 0.3 px。
- **俯仰**：俯角每变 1°，远端采样点前后移动约 0.85–1.5 m；3° 时远端要么取到约 2.2 m 处，要么接近地平线（约 20 m 以外）；5° 时相机抬头一侧的远端直接落到**地平线以上**。训练增强只有 ±1°（`rot_max_deg: 1.0`，EF 和 RoadBEV 都一样），所以 ≥3° 对所有模型都是外推。标定式方法在这里必然崩，EF 只要“大致跟上”就能占优，这和 T3 只在 ≥3° 显著一致。
- **横滚**：`axis_rotation('roll')` 绕相机光轴转（`geometry.py`）。ROI 像素位于主点下方约 165–240 px，横滚 5° 只带来约 17 px 横向偏移（远端约 0.13 m≈4 格，近端约 0.04 m），以及远端角落约 ±10 px 的纵向偏移（≈1° 俯仰的等效量，中间列为 0，左右反号）。也就是说，**横滚 5° 造成的最大错位还在 ±1° 训练范围内**，标定式基线本身几乎不退化（rb_dr clean 1.472 → roll±5 1.540，+0.07 cm），EF 没有可赢的空间。
- 结论：EF 的优势只在“错位超出训练增强覆盖范围”时出现，在 R550 上只有俯仰能达到这个量级。这条需要在第 5 节 E2 中用 CPU 脚本定量化，并先在 val 上检验。

---

## 2. 主张—证据表

| # | 主张 | 状态 | 证据（文件 → 数字） |
|---|---|---|---|
| C1 | R550 上大俯仰（≥3°）时 EF 比几何一致增强的 RoadBEV（rb_dr）MAE 更低 | **支持** | [复现] `T3_eval/paired_ci_table/paired_group_ci_MAE.md`：pitch3 −0.105 cm（−5.8%）CI[−0.179,−0.034]；pitch5 −0.300（−11.4%）[−0.496,−0.095]；joint3 −0.113（−6.2%）[−0.190,−0.039]；joint5 −0.307（−12.1%）[−0.484,−0.110]。注意：只有 18 个 block，CI 不含种子方差；pitch5 逐种子 −0.520/−0.527/**+0.146**，joint5 −0.472/−0.547/**+0.099**（s2202 反向）。 |
| C2 | EF 比**最强**标定基线更鲁棒 | **不支持** | [复现] 同文件 `ef_minus_rb_static`：所有条件 CI 都含 0；pitch5 −0.063 [−0.297,+0.174]，joint5 −0.080 [−0.301,+0.149]。REPORT 表 5.2b：rot_pitch_−5 时 rb_static 2.349 < EF 2.514。 |
| C3 | 无扰动 / 小扰动时标定式更准（论文自述的取舍） | **部分支持**（方向一致，不显著） | [复现] clean：EF 1.540 vs rb_dr 1.472，+0.068 [−0.037,+0.250]；pitch1 +0.031，roll1–5 +0.030~+0.066，全部不显著。 |
| C4 | EF 对横滚扰动更鲁棒 | **不支持** | [复现] roll 1/2/3/5°：ef−rb_dr = +0.066/+0.063/+0.055/+0.030，均不显著；所有模型在横滚下几乎不退化。[分析] 见 §1.2，R550 上 5° 横滚的错位还在训练范围内。 |
| C5 | AFS 提升精度 | **R550 不支持**；RSRD 只有论文数字 | [论文] Table II 1.241→1.184。[复现] T3 `ef_minus_ef_noafs` 全部条件 CI 含 0（clean −0.005 [−0.050,+0.057]）；REPORT §11.2：data1 旧 1,139 帧切分上 AFS 比 noAFS **差** +0.0758 cm。 |
| C6 | EF 对内参失配不变 | **支持，但这是结构性质，不是经验鲁棒性** | [复现] e13_fx570：EF 1.540 不变，rb_dr 1.472→1.580；T6d dAP clean→fx570：EF 0.0、rb_dr 5.84，差 −5.84 [−10.79,−2.30]。[分析] EF 推理不读 K，`fx_override` 只改投影，图像不变，所以 EF 必然逐位不变。 |
| C7 | 真实姿态（非合成）下 EF 更好 | **没有足够证据**；方向不一致 | [复现] `T4_attitude/t4_attitude_bins.csv`：pitch≥1（79 帧/9 block）−0.093 [−0.153,−0.036]，**CI 不含 0**（之前口头总结说“都不显著”，按文件这一档是显著的；但这是 12 个分箱之一的探索性分析，没有事先登记）；pitch<−1（80 帧）+0.366 [−0.172,+0.888]；tilt≥4（30 帧/4 block）+0.792 [−0.767,+1.437]。另见 §3.3：tilt≥4 这一箱几乎全是真值平面拟合撞上 4.5° 上限的帧，真值本身可疑。 |
| C8 | EF 的危险地图在姿态扰动下退化更少 | **形式上支持（事先登记），但有地板效应** | [复现] `T6d_costmap/decision.json` P2：dAP EF 4.42 vs rb_dr 8.34，差 −3.92 [−9.58,−0.61]，3 个种子同号。但 `contrasts.csv`：clean AP EF 14.41 < rb_dr 17.52；正例基率 7.6%（132,696/1,738,824），joint5 两者 AP 都只有 ~9–10。[分析] EF“退化少”有一部分是因为它起点更低、两者都向随机水平（≈7.6）收敛。P1（joint5 AP 本身）不支持：+0.81 [−0.58,+2.43]。 |
| C9 | EF 更利于规划 | **不支持** | [复现] `T6c/summary.csv` HR105 clean 致死命中率 EF 90.8 / rb_dr 84.4 / rb_static 85.1 / ef_noafs 91.1（越低越好）；`T6c_bumpy/decision.json` 主检验 joint5 +2.14 [−1.61,+6.25]、真实 \|pitch\|≥1 +0.69 [−12.5,+10.9] → NOT SUPPORTED。 |
| C10 | 单目高程能在 2.5 cm 量级直接检出危险 | **不支持** | [复现] T6d AP 绝对值 ~10–17%，基率 7.6%；交接文件记录固定门槛召回率 EF 0.04%、rb_dr 1.3%。 |
| C11 | 预测高程可以预瞄车身姿态 | **不支持（负结果，已结束）** | [复现] `T7_attitude_preview/gate_icp_mecanum/decision.json`：val pitch MAE 0.883 > 只用平面 0.790，且未达到 ≤0.8×零预测（0.834）→ FAIL；test 未执行。`gate_icp_geom/` 用了错误尺寸，已作废。注意：`gate_icp_mecanum/criteria.json` 的 `geometry.source` 字段写的是 “R550 Ackermann drawing”，和目录名、你描述的麦克纳姆轮版不一致，写论文前要在新文件里注明（不改原文件）。 |
| C12 | [论文] 自采非铺装路上 EF 优于**单目** RoadBEV+Aug | **数字部分支持；“单目”说法不成立** | [复现] REPORT §11 / `T10_data1/`：988 帧 3 种子 EF 2.023±0.068 vs RB 2.244±0.049，bag 聚类 CI [−0.409,−0.061]（9 个 bag，支持）；但 3 个种子的 RoadBEV+Aug 都是 `"stereo": true`，和论文 Table III / Fig.6“同一张单目 RGB”冲突。高机动 139 帧：3 种子 −0.071，bag 聚类 CI [−0.163,+0.016] **含 0**（论文是 −0.193 [−0.252,−0.130]，单种子、帧级区间）。 |
| C13 | [论文] RSRD 联合 2–5° 降低 11.6–27.4% | **未复现（本轮未执行）** | 只有论文数字。 |

---

## 3. 弱点原因排查（只读）

### 3.1 rb_dr 为什么在大俯仰下比 rb_static 差
- **增强范围**：没有覆盖到 5°。`runs/*/run_config.json` 和 `configs/roscar_ef_elev.yaml`：`rot_prob 0.5, rot_max_deg 1.0`。另外 `RosCarDataset.__getitem__` 不管什么方法都读 `cfg['train_ef']` 里的增强参数，`train_roadbev` 里那份同值配置实际没被用到（数值相同，所以不影响结果，但写论文时只引用 `train_ef`）。
- **投影方式**：代码层面是对的。`roscar_dataset.py` 里同一个 `delta_cam` 既用于图像单应变换（`warp_roscar_image_and_vis`），也用于 `build_roscar_proj_index(delta_cam=...)`；T0 的 `test_proj_consistency_{a..d}` 和 AC-T0-3/4 都通过（REPORT §2）。测试时投影保持静态（代码里有断言）。
- **真正的差别是“训练时见没见过错位”** [分析]：
  - rb_static：训练时图像转了 ±1°，投影**不变** → 模型在训练里就见过“特征和格子对不齐”的样本（相当于错位噪声注入），学会了容忍。
  - rb_dr：训练时投影跟着转 → 训练里特征**永远对齐**；测试时投影静态、图像转动 → 训练和测试分布不一致，在外推到 3–5° 时更脆。
  - 所以 rb_dr 正是论文里“几何一致的 RoadBEV+Aug”，但在“部署时不知道姿态”的设定下，它反而是更弱的基线。审稿人会要求和最强基线（rb_static）比，而 C2 在这一点上不成立。
- **其他混杂**：两者都走 `train_roscar.py` 的 RoadBEV 分支（OneCycle，max_lr 0.0008），`run_config` 里 rb_dr 的 `"scheduler": "onecycle"` 只是记录名，没有实际差异；验证集 MAE 也接近（rb_dr 0.766/0.779/0.770 vs rb_static 0.779/0.773/0.761）。5° 下种子方差很大（REPORT 表 5.2a：rb_static SD 0.375，rb_dr SD 0.383），3 个种子不足以区分两者。
- 待验证（E1）：只在 val 上比较两者在 ±1…±5° 的退化曲线；看 rb_dr 的误差是否集中在远端。

### 3.2 AFS 消融为什么没有差异 [分析]
1. **R550 上没有可找回的细节**：ROI 在原图只有约 76 行，远端每格 <0.3 px。AFS 的作用是找回 1/4 尺度特征里被 2×2 池化丢掉的信息（≈8 原图像素一个 token），但远端一个原图像素就覆盖好几格，细特征和池化 token 一样分辨不了；只有近端（z≲2 m，每格 ≳1 px）理论上有空间。
2. **偏移范围相对 ROI 太大**：`sampler_max_px 16`（1/4 尺度 = 64 原图像素），差不多盖住整个 ROI 高度，局部采样实际上不“局部”。
3. **指标对细节不敏感**：R550 的 GT 粗糙度只有 0.709 cm（Phase3 §3.2），MAE ~1.5 cm 主要受平面偏移/真值噪声影响，AFS 要改善的高频起伏在 MAE 里占比很小。
4. **训练很早就停**：EF 最优 epoch 只有 4–7，noafs 5–22（REPORT §4.2/4.3）；AFS 权重零初始化，如果前几个 epoch 学不起来，基本等于恒等。可以只读检查 AFS 残差的范数（E3）。
5. **跨数据集也弱**：data1 旧切分上 AFS 更差（+0.076），只有 RSRD 的论文数字支持 AFS。

### 3.3 测试集里真实俯仰 ≥3° 的帧有多少；原始 bag 里还有没有没用上的片段
（只用 split CSV 的 `pitch_deg/tilt_deg/c_m` 元数据，没有看任何模型误差。`pitch_deg` 是真值路面平面相对底盘的坡度，+ = 车头上仰，和 T4 一致。）

| 划分 | 帧数 | \|pitch\|≥1 | ≥2 | **≥3** | 其中车头上仰 / 下俯 | ≥5 |
|---|---:|---:|---:|---:|---:|---:|
| block60_train | 2466 | 888 | 338 | 160 | 27 / 133 | 0 |
| block60_val | 542 | 82 | 46 | 37 | 3 / 34 | 0 |
| **block60_test** | 543 | 162 | 49 | **30** | 4 / 26 | 0 |
| loro_r03_test | 264 | 21 | 6 | 4 | 1 / 3 | 0 |

- test 的 30 帧分布：r01 19、r03 4、r04 7；r01 的基本是两段连续帧（r01_001041–001055、r01_001065–001076），**独立事件只有大约 4–6 个**，不够做推断。
- **关键发现：真值平面拟合有硬约束**。`gt_v12_core.py`：`CHASSIS_MAX_TILT_DEG = 4.5`、`CHASSIS_C_BOUNDS_M = (0.155, 0.205)`，超出就投影回边界。所以所有划分的 \|pitch\| 最大值恰好是 4.50。train 里 37.8%（933/2466）、val 里 22.7%（123/542）的帧至少撞上一个边界（tilt=4.5：train 155、val 28；c=0.155：train 696、val 75；c=0.205：train 153、val 23）。test 那 30 帧里有 17 帧 tilt 正好是 4.5。
  - 影响：①“真实俯仰”标签在 4.5° 被截断，≥4.5° 的情况无法区分；② 撞边界的帧，真值高程里会残留没去掉的坡度/偏移，T4 的 tilt≥4 箱（MAE ~4 cm，所有模型都差）很可能主要反映真值问题，不是模型问题；③ 这个约束本来是为了压住“25 cm 轴距放大俯仰”的问题（文件头注释），和 T7 发现的“轮子尺度推出的倾斜约为实际 3 倍”是同一件事。
- **原始 bag**：`/data/lixl/bags/bags/` 只有 3 个录制，全部已经进入数据集（r01/r03/r04）。没进入真值的帧：r01 原始 2942 → 真值 1641（少 1301，其中前 234 帧未取）、r03 392 → 264、r04 1937 → 1803（`dataset_summary.json`、`gt_v12_manifest.csv`）。`README.md` 里没写排除原因。**不排除整理时恰好把颠簸片段删掉了**（模糊、ICP 失败、点云稀疏都和颠簸相关），需要用 IMU 扫一遍被排除的时间段（E4）。不存在第 4 个没用过的 bag。

---

## 4. 论文叙事候选

### N1 “免标定 = 超出训练范围的大俯仰与内参失配下更稳”（窄而稳）
- 能撑住：RSRD 联合 2–5°（论文）；R550 pitch/joint ≥3° 对 rb_dr 显著（C1）；内参不变（C6，写成设计性质）；T6d 退化更少（C8，要写清地板效应）。
- 缺：对 rb_static 不显著（C2）；s2202 反向；横滚无效（需要 §1.2 的几何解释）；真实大俯仰数据不足（§3.3）。
- 必须改写：标定基线要同时报告“几何一致增强”和“错位噪声增强”两种，诚实写“对后者差异不显著”。

### N2 “标定式 vs 免标定的工作区间”（取舍型，最诚实）
- 能撑住：clean/小扰动标定式略好（C3，论文 RSRD 也是）；≥3° 俯仰时 EF 好于 rb_dr；真实行驶里大多数帧 <2°（test 543 帧中 \|pitch\|≥2 只有 49 帧）。
- 缺：交叉点（多大角度开始 EF 更好）的估计和置信区间；真实大俯仰数据；对 rb_static 的交叉点。
- 好处：不需要声称“全面更好”，和现有负结果（C4、C9、C10）不冲突。

### N3 “几何错位预算决定免标定何时有用”（机制型，把弱点变成结论）
- 内容：用“错位 / 训练增强覆盖范围”这一个量，预测哪些条件（俯仰 vs 横滚、哪个距离段、哪个平台）EF 会赢。R550 相机只有约 0.25 m 高、掠射角极小，正好是极端例子。
- 能撑住：T3 的定性模式（俯仰 ≥3° 赢、横滚不赢、clean 输）和 §1.2 的估算一致。
- 缺：几何预测要先写成事先登记的预测，在 val 上检验，再在 test 上跑一次（E2）；按距离分段的误差分析；如果要跨平台，RSRD/data1 也要算同样的错位预算。

**无论选哪种，都要从论文里删掉或改写的**：“EF 利于规划”（C9）；R550 上的 AFS 贡献（C5）；data1 Table III / Fig.6 的“单目基线”措辞（C12）；高机动子集的显著性（C12，3 种子 + bag 聚类后含 0）。

---

## 5. 下一步实验计划（全部未执行，等授权）

通用约定：脚本放 `code/protrav_ros/` 下的新文件；输出放 `results/r550_v2/T11_*` 新目录；绘图/读 CSV 用 `/data/lixl/envs/isfusion/bin/python`，推理用 mamba 环境 + `CUDA_VISIBLE_DEVICES=1`（跑前先看 `nvidia-smi`）；凡是碰 test 的，先在 train/val 定规则写进 `prereg.json`，脚本内置只跑一次锁。

| 编号 | 目的 | 新建文件/目录 | 资源与耗时（估计） | 事先定好的判定规则 | 结果为正 → 论文怎么写 | 结果为负 → 论文怎么写 |
|---|---|---|---|---|---|---|
| **E1 rb_dr 排查** | 确认 rb_dr 在大俯仰下差是“训练没见过错位”，不是 bug | `code/protrav_ros/t11_e1_rb_variants_val.py`；`results/r550_v2/T11_E1_rb_dr_diag/`（`prereg.json`、`val_curves.csv`、`zband.csv`） | GPU 推理，只用 val 542 帧 × pitch ±1/2/3/5 × rb_static/rb_dr/ef 共 9 个 run；参考 T3（34 条件×12 run×543 帧 = 2697 s），约 10–15 min | 预测：pitch5 时 val 上 rb_static − rb_dr < 0，且 rb_dr 的额外误差 ≥60% 集中在 z≥3 m。两条都成立 = 机制成立 | 正文写“错位噪声增强本身是一种鲁棒化手段，EF 和它相当；EF 的优势是不需要知道错位分布” | 写“rb_dr 与 rb_static 差异为种子噪声”，主表改用两者中更强的那个 |
| **E2 几何错位预算** | 把 §1.2 定量化，给出“俯仰有效、横滚无效”的可检验预测 | `code/protrav_ros/t11_e2_misalign_budget.py`；`results/r550_v2/T11_E2_geometry/`（每个扰动下每格的 BEV 位移图、按距离段汇总、`prediction.json`） | 纯 CPU，只用标定和投影函数，<5 min；不读模型、不读 test | 先在 `prediction.json` 写死：位移中位数 > ±1° 俯仰对应量的条件 = “EF 应赢”。再只在 val 上检验命中率；命中率 ≥ 80% 才把它当论文论据，并按 prereg 在 test 上用已有 T3 per_frame 结果核对一次 | N3 的核心图：错位预算 vs EF 相对增益 | 只当附录里的几何描述，不作为机制论据 |
| **E3 AFS 排查** | 判断 AFS 是“没学起来”还是“R550 上没东西可学” | `code/protrav_ros/t11_e3_afs_probe.py`；`results/r550_v2/T11_E3_afs/` | GPU，只读 6 个 checkpoint，val 上加 hook，约 5 min | 记录 AFS 残差范数比 \|ĉ\|/\|c\| 和偏移分布；按 z<2 m / ≥2 m 分段比较 ef vs ef_noafs（只在 val）。规则：近端段差异 CI 不含 0 才说“AFS 在近端有用” | 写“AFS 在像素分辨率足够的近端有效” | 正文删掉 AFS 的 R550 主张，只保留 RSRD 数字，并写明平台依赖 |
| **E4 真值平面约束审计 + 排除片段扫描** | ①量化 4.5°/c 边界对真值的影响；②看被排除的帧里有没有颠簸片段 | `code/protrav_ros/t11_e4_gt_plane_audit.py`、`t11_e4_excluded_imu_scan.py`；`results/r550_v2/T11_E4_gt_audit/` | 纯 CPU；只在 train/val 上重拟合无约束平面并对比，约 20–40 min；IMU 扫描读 bag，约 10–20 min | 规则：如果撞边界的帧里，约束平面和无约束平面导致的真值差异中位数 >0.5 cm，就判定“tilt≥4 箱的结论不可用”，T4 这一箱在论文里只作为描述 | 在论文局限里写清真值平面约束；为大俯仰数据设计新真值（E5） | 写“约束对真值影响可忽略”，T4 结果照常报告 |
| **E5 真实大俯仰数据（需要实车）** | 让“真实姿态”主张有足够样本 | 采集方案 `docs/R550_PITCH_COLLECTION_PROTOCOL.md`（新）；数据新目录 | 实车：坡度 3°/5°/8° 的斜坡起止段、减速带，每个条件 ≥10 次独立通过；A100 上 CPU 生成真值，GPU 推理约 15 min | 在采集前写 prereg：主检验 = \|pitch\|≥3 的独立事件上 ef−rb_static 和 ef−rb_dr，按事件聚类 bootstrap；样本量门槛 ≥10 个独立事件 | 成为“真实大姿态”主证据 | 写“真实大姿态下与标定式持平”，叙事退到 N2 |
| **E6 三点支撑/动力学约束坡度（你点名的方向）** | 用刚性底盘落在 4 个轮子中 3 个上的约束（R550 无悬架，轮心距 171.9×198 mm）替代 MSAC+硬边界，给出更可信的车身/路面坡度 | `code/protrav_ros/t11_e6_tripod_plane.py`；`results/r550_v2/T11_E6_tripod/` | 纯 CPU，train/val 上约 30 min | 用 IMU 当参照，只在 train 上选方案；val 上判定规则：pitch MAE ≤ 0.8×零预测且低于现有平面法 | 替换真值平面方法，解开 4.5° 截断（为 E5 服务） | 维持现有真值，在局限里写明；T7 保持负结果 |
| **E7 增强范围对照（可选，最贵）** | 回答审稿人最可能的问题：“基线用 ±5° 增强会怎样” | 训练新 run：`runs/e11_roadbev_static_rot5_s{307,1101,2202}`、`runs/e11_ef_rot5_s{...}`；`results/r550_v2/T11_E7_aug5/` | GPU：每个 run 约 0.5–1.1 h，6 个 run 约 5–7 h | 只在 val 选 checkpoint；test 上主检验 = 联合 ±5° 下 ef_rot5 − rb_static_rot5，prereg 后跑一次 | 写“即使基线也用大角度增强，EF 仍更稳” | 写“优势来自增强范围而非架构”，叙事退到 N2/N3 |
| **E8 整理与推送** | REPORT 补写 T3 配对表、T4、T6c/c_bumpy/d、T7、T10，并推送新分支 | `results/r550_v2/REPORT_ADDENDUM_20261213.md`（新文件，不改 REPORT.md） | CPU，<10 min；本地 Windows 浅克隆推送 | — | — | — |

建议顺序：**E2 → E1 → E4**（都便宜，前两项直接回答 rb_dr 和俯仰/横滚问题，E4 决定 T4 能不能用）→ E3 → 再决定是否投入 E5/E6/E7。

---

## 6. 风险与待确认

- `REPORT.md` 顶部状态表仍写 “T6c / T7 / T9 按令未启动”，与实际不符；在 ADDENDUM 里更正，不改原文件。
- T3/T6 的 CI 只有 18 个 block、不含种子方差；论文里要同时报告逐种子结果。
- C7 的 pitch≥1 显著结果是 12 个分箱之一、没有事先登记，只能当探索性结果。
- `T7_attitude_preview/gate_icp_mecanum/criteria.json` 的几何来源字段写 “Ackermann drawing”，需要你确认图纸来源后在新文件里注明。
- 新分支名尚未确定；本轮没有建分支、没有推送。
