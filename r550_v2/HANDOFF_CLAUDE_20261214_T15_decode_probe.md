# HANDOFF 2026-12-14 — T15 解码 / 权重选择探针（EF-Elev 为什么学不到减速带）

上一份：`HANDOFF_CLAUDE_20261214_T14_scenes.md`（其中 T6d 表格有误，见第 4 节勘误；旧文件未改动）。

## 1. 做了什么（实际执行）
- 预注册：`T15_decode_probe/spec.json`（sha256 ffbacda6…，先于脚本写成；脚本启动时校验哈希）。
- 脚本：`code/protrav_ros/t15_decode_probe.py`（新建，只推理）。环境 mamba（torch 2.6；roadbev 环境 torch 1.10 缺 scaled_dot_product_attention，无法加载 EF）。GPU1，batch 8。
- 测速 64 帧 2.6 s → 预计 283 s，未超 45 min；全量实际 122 s。
- 8 个权重：EF s1101/s2202/s307 与 RB+Aug s1101 各 best（epoch 4/7/5/17）+ latest（epoch 30）× 解码 mean/mode/median。
- 数据：val 全 542 帧（判定集）；train 随机 300 帧（rng 20261214，id 列表已存）；test 只取 10 帧示例（r04_001494–001501、r01_001031/033），未算任何测试集统计。
- 校验：best 权重 mean 解码复算 val MAE 与 ckpt 记录差 ≤ 0.0004 cm。

## 2. 结果（文件：metrics_val.csv / metrics_train.csv / rules.json）
rho = 预测起伏在 GT 起伏上的投影比（1 = 完全恢复，0 = 平面）；起伏 = 值 − 31×31 邻域均值，起伏单元 |GT 起伏| > 1.5 cm。

| 权重（mean 解码） | val rho | val MAE（平面基线 0.820） | train rho | train MAE（平面 1.410） |
|---|---|---|---|---|
| EF best（3 seeds） | 0.003 / 0.006 / 0.008 | 0.803 / 0.772 / 0.781 | 0.058 / 0.140 / 0.118 | 1.23 / 1.07 / 1.14 |
| EF latest e30 | 0.024 / 0.024 / 0.025 | 0.866 / 0.825 / 0.812 | 0.364 / 0.352 / 0.346 | 0.74 / 0.74 / 0.73 |
| RB+Aug best e17 | 0.036 | 0.779 | 0.317 | 0.755 |
| RB+Aug latest e30 | 0.044 | 0.802 | 0.414 | 0.628 |

- 顺序 s1101 / s2202 / s307。val 起伏单元 189338，GT step-lethal 单元 46794（GT 平均 step 4.32 cm）。
- mode 解码：振幅变大（amp_ratio 上升），rho 基本不变，MAE 变差（EF best s1101 0.943）。median 介于两者之间。
- 起伏单元上 |mode − mean| 仅 0.37–0.51 cm（val EF best）；起伏单元熵高于平坦单元（EF best s1101 2.34 vs 1.96）。分布偏宽，但不是两个远离的峰。
- val 上 GT step-lethal 单元的平均预测 step：所有权重 0.09–0.55 cm（GT 4.32 cm）。

预注册判定（rules.json）：
- R1 权重选择：3/3 seeds 成立（latest rho ≥ 2× best）。**但绝对值只从约 0.005 升到约 0.024，仍几乎是平面**；比值规则在接近 0 时容易触发，这是规则设计的弱点（我们的分析，没有事后改规则）。
- R2 解码：1/3，不成立。
- R3 结构：不成立，因为 RB+Aug 在 val 上同样接近 0（EF 最大 0.032，不低于 0.5 × 0.036）。
- 容量检查：0/3 seed 失败。EF latest 在训练帧上的 rho（约 0.35）接近 RB+Aug latest（0.41）。

## 3. 我们的解读（分析，不是论文结论）
1. 解码不是原因；mode/median 只放大噪声。
2. 按 val MAE 选权重会偏向平面，因为 val MAE 本身约等于平面基线（0.82）。这是次要因素：换 latest 只多恢复约 2% 的起伏。
3. 主要现象是泛化断层：所有模型在训练帧上能拟合 30–40% 的起伏，到 val 只剩 ≤ 4.5%。两种解释此探针无法区分：
   - (a) 过拟合：只有 3 段录制，减速带/路沿帧少且高度相关；
   - (b) GT “起伏”多半是 LiDAR 环纹、草地、聚合噪声，图像上本来就预测不了。这时 train rho 是记住噪声，val rho 对任何模型都有上限。
4. 示例帧 r04_001497（测试集，仅示意，单帧、RB 只有 1 个 seed）：中心 |x| ≤ 0.3 m，减速带带内（z 2.535 ± 0.12 m）减去两侧（0.2–0.45 m）的对比。
   - GT 2.89 cm；RB+Aug best 1.26（mode 2.02），latest 1.07；EF best 0.00–0.10，latest 0.17–0.30。
   - 对真实减速带，RB 的“每个高度假设精确投影取特征”看起来比 EF 的“仅地面平面查询 + 8 px token”更能保留。与结构假设一致，但未证实。

## 4. 勘误（重要）
`HANDOFF_CLAUDE_20261214_T14_scenes.md` 第 3 节 T6d 表格把 F1@s>1 列误当成“平均预测 step”。按 `T6_planning/T6d_costmap/results.csv`（subset all，clean）应为：

| 模型 | 平均预测 step（GT step-lethal 单元） | recall@s>1 | F1@s>1 | AP |
|---|---|---|---|---|
| GT | 5.07 cm | — | — | — |
| EF | 0.196 cm | 0.042% | 0.085 | 14.41 |
| RB+Aug | 0.235 cm | 1.28% | 2.49 | 17.52 |
| RB static | 0.179 cm | 0.74% | 1.44 | 15.35 |
| ef_noafs | 0.189 cm | 0.17% | 0.33 | 13.79 |

结论随之修正：在 GT step-lethal 单元上，四个模型都压平到约 0.2 cm（GT 5.07），RB+Aug 并不显著更好。T6d 的地板效应 caveat 对所有模型都成立。

## 5. 未执行 / 下一步候选
- 结构标注评测（未执行）：从图像 + GT 人工确认 val/test 中真实减速带/路沿/台阶帧与单元，按预注册对比恢复率。此探针的 rho 混入了 GT 噪声，必须做这一步才能区分 3(a)/3(b)。
- 架构探针（未执行，需要训练，时长未估）：给 EF 查询加高度假设（多高度采样）或更细 token，对比 RB 的显式投影。
- 论文：主表加平面预测基线行（val 0.820 / train 1.410；测试集数值未算），加起伏类指标；T6d caveat 改为“所有模型都压平”。
- 其余沿用 T14 handoff 的未执行列表。

## 6. 文件
- `results/r550_v2/T15_decode_probe/`：spec.json、speedtest.json、run.log、metrics_val.csv、metrics_train.csv、rules.json、train_subset_ids.txt、scene_maps.npz（10 帧 × 8 权重：float16 logits、三种解码图、熵、step、GT/掩码）、scene_numbers_illustrative.csv（示例帧，非统计）。
- 无任何旧文件被修改。
