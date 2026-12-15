# HANDOFF 2026-12-14（T12/T13：期刊图、候选样例池、机理图）

接在 `HANDOFF_CLAUDE_20261214_T11_E1E2E4.md` 之后。本轮只新建文件，未改动任何已有代码或结果。

## 1. 用户要求（本轮）
- 投**期刊**（具体刊物未定，版式暂按 IEEE 双栏：通栏 7.16 in / 单栏 3.5 in）。
- 用户批评此前“敷衍”：没读参考论文、只看排版、只给单个样例。要求读懂四篇参考论文“放了什么图、为什么放”，可以放代价图等下游图；**尽可能多生成能体现创新点的样例，由用户挑选**。
- 实验图不提 RoadBEV（rb_static），对比对象用 RoadBEV+Aug（rb_dr）vs EF-Elev（ef）。
- 平台照片：用户将在户外重拍；标签上有 WiFi 名称/密码与二维码，任何图中必须裁掉或打码；`b478815…` 标签特写照片禁止使用。

## 2. 参考论文的图类型（来自论文 HTML/PDF 的图表清单）
- Prototype（arXiv 2504.12109）：Fig1 示意图（航拍 + 前视/BEV/可通行性）；Fig2 BEV 生成（LiDAR 着色累积）；Fig3/4 训练与在线流程；Fig5 定性（5 个场景 × 前视/输入 BEV/GT/两个对比方法/本文）；Fig6 固定 vs 自适应原型（消融可视化）；Fig7 实车规划结果。
- EVORA（arXiv 2311.06234v2）：Fig2 总览（数据/学习/MPPI-CVaR）；Fig3 机器人；Fig4 流程；Fig5 数据采集与牵引力标签累积到地图；Fig9 合成环境 + OOD 掩膜；Fig15 置信度地图；Fig17–24 实地试验（地图上的路径叠加 + 延时照片、OOD 规避）。
- RoadRunner（arXiv 2402.19341v3）：Fig7 数据集轨迹与场景；**Fig8 测试集逐单元平均误差图**；**Fig9 按距离分段的危险 P/R/F1/MSE**；Fig10 观测 vs 未观测单元误差；**Fig11–12 部署示例**（相机图 + 投影预测、BEV 风险图、高程图，成功/失败框）；明确列出失败案例与局限。
- GA-Nav（arXiv 2103.04233）：Fig1 机器人视角 + 分割；Fig3 分割→代价图示意；Fig4 定性行；Fig5 精度 vs 推理时间；**Fig6 4 个场景、5 种规划器的实机轨迹**；表 VI 导航成功率等。

## 3. 新建脚本与输出
运行环境：`/home/lixl/miniconda3/envs/roadbev/bin/python`（py3.7 / torch 1.10 / numpy 1.21 / mpl 3.5）。
mamba 环境的 `torch.from_numpy` 报错 `expected np.ndarray (got numpy.ndarray)`，不能用于需要 torch↔numpy 的脚本。全部仅 CPU。

| 脚本（code/protrav_ros/） | 输出（results/r550_v2/） | 内容 |
|---|---|---|
| t12_paper_figs.py / _v2.py | T12_paper_figs(_v2)/ | Fig4 鲁棒性曲线、E2 机理、定性图（v2 修复种子中位数 NaN 错误） |
| t12_platform_fig.py | T12_platform_fig/draft_v1/ | 平台草图（用户不满意，等户外照片） |
| t12_qual_grid.py / _v2.py | T12_qual_grid(_v2)/ | 行 = clean / 3° / 5° 的定性网格（与预测无关的选帧规则） |
| t13_fig_candidates.py | T13_fig_candidates/ | 候选画廊 A/B/C/F（规则先写 selection_spec.json，sha 766c6c11…） |
| t13b_costmap_v2.py | T13b_costmap_v2/ | 修订版代价图 C2 与局限 F2（spec 先写） |
| t13c_error_maps.py | T13c_error_maps/ | 机理图 M1/M1c/M2/M3（预注册 spec sha f72b60d0…，正式运行一次） |

### 候选画廊（仅供挑选示意样例，不用于任何定量结论；种子固定 1101）
- **A**：`A_elevation.pdf`，60 行（6 个强扰动条件：joint ±5 的 4 种符号组合 + pitch ±5 的 2 种，每个条件取前 10）。排序分数 g = [MAE_rb(c)−MAE_ef(c)] − [MAE_rb(clean)−MAE_ef(clean)]；过滤：n_cells≥2000、EF MAE(c)≤3 cm、RB+Aug clean MAE≤3 cm；同一 block 每个条件最多 1 帧。所有打分见 `all_scores_A.csv`。
- **B**：`B_sweep_cards.pdf`，15 张单帧扫描卡（clean、3°、5° joint、3°、5° pitch）。满足条件的 201 帧按 block 去重后只剩 15 个 block。
- **C**（有缺陷，**以 C2 为准**）：把 GT overflow（超出高程量程的物体）计为 lethal，排名被两模型都漏检的越界单元主导，与失准无关。
- **F**（有缺陷，**以 F2 为准**）：按最低 g 排序，会选到 RB+Aug 自己从较差的 clean 结果“恢复”的帧。
- **C2**：`C2_costmap.pdf`，60 行。危险单元定义与 T6d 相同（重算的 cells/pos = 1,738,824 / 132,696，与 T6d decision.json 一致）；按“扰动带来的误报+漏报危险单元减少量”排序；要求 oracle 路径可行（CPU 上 406/543 帧可行）。路径由 MPPI 重实现得到，在 oracle/rb_dr/ef 三条路径上与 `replay_planner.mppi_plan_and_score` 的 lethal_hit、goal_reach、mean_gt_cost 完全一致。注意：使用 CPU 随机数流，逐帧路径结果可能与 T6c 记录（可能是 GPU）不同。
- **F2**：`F2_limitations.pdf`，12 行。两模型 clean 都 ≤3 cm 的帧中，扰动下 EF 比 RB+Aug 差得最多的帧（局限/失败案例候选）。
- 突出候选（数值来自 index CSV / 图内 MAE）：
  - B01 r04_001503：joint +5/+5 下 RB+Aug 12.79 vs EF 0.68 cm；clean 0.28 / 0.27。
  - A011 r03_000216：joint +5/+5 下 18.04 vs 2.37 cm（RB+Aug 灾难性失效，可能过于极端）。
  - C2-001 r04_001066：joint −5/−5 下误报危险单元 472 vs 0。
  - C2-031 r04_001455：joint −5/+5 下 592 vs 16。
  - C2-051 r01_001758：pitch +5 下 456 vs 0。
- 图注必须写明：示例为说明而挑选，定量结论来自全测试集；路径面板仅作示意，规划层面的优势**没有**统计支持（T6c）。

### T13c 机理图（全测试集描述性分析，预注册，运行一次）
- 逐帧核对 42,354 个“模型 × 种子 × 条件 × 帧”组合：n_cells 0 处不一致，MAE 最大差 8.26e-4（阈值 1e-3）。
- M2 按前向距离分 8 段（每段 0.36 m）的 MAE，3 个种子取平均：
  - clean：两条曲线几乎重合，EF 处处略差（例如 1.38 m：1.33 vs 1.27；3.90 m：2.32 vs 2.27）。
  - pitch ±5（各符号合并）：近场 1.38 m 处 RB 2.73 vs EF 1.74；远场 3.90 m 处 3.59 vs 3.41。
  - joint ±5：近场 2.64 vs 1.72；远场 3.56 vs 3.44。
  - RB+Aug 在 ±5° 时种子间 min–max 带很宽，EF 的带较窄。
- **探索性（非预注册）逐符号拆分**（由 cell_maps.npz 计算）：
  - pitch 为正（近场仍在视野内，近场单元数与 clean 相当）：EF 的优势在近/中场（pitch +5，1.38 m 处 2.59 vs 1.55），远场持平（3.64 vs 3.60）。
  - pitch 为负：近场大部分移出图像（pitch −5 近场单元数 8,224，clean 为 149,629）；剩下的近场单元两模型误差都很大，且靠近镜像填充（BORDER_REFLECT_101）边界，属于协议伪影风险区；EF 的优势转到远场（pitch −5，3.90 m 处 3.53 vs 3.21）。
  - joint +5/−5 远场 EF 更差（3.88 vs 3.39）。
  - 因此合并后的“近场优势”主要来自正 pitch 符号，写论文时必须按符号说明，不能笼统说“近场优势”。
- **M3 有符号偏差图**：两模型在扰动下都有明显的、与姿态相关的倾斜平面型偏差，形状和量级相近；EF 降低了 |误差|，但没有消除这种偏差。正文若使用，应表述为局限或未来工作（例如显式估计地面平面/姿态），不能当作优势证据。
- 外观小问题：M1 相邻面板 x 轴刻度 “−0.9 / 0.9” 重叠，差值色条标签在右侧被截断；C2 页标题在右侧被截断。定稿时重排即可。

## 4. 证据边界（与之前相同）
- 有支持：joint 3°/5° EF 优于 RB+Aug（−6.2% / −12.1%），pitch-only 3°/5°（−5.8% / −11.4%）；代价图从 clean 到 joint5 的退化 EF 少 3.9 AP（CI [−9.6, −0.6]）。
- 无支持：roll-only 优势；EF vs rb_static；EF vs ef_noafs（R550 上做 AFS 消融可视化没有依据）；T4 真实姿态分箱；T5 时间一致性（对 EF 不利）；T6c 规划；T6d joint5 下的绝对 AP 差异。

## 5. 勘误（之前在交接/对话中写错的）
- 平台是 R550 PLUS 高配版常规型四驱车、**独立悬挂版本**、充气轮胎；不是“无悬架”，也不是“麦克纳姆轮”。
- “/tf 几何正确”：**未验证**，撤回。
- T7 “GT 太粗糙”的结论撤回，需要重新分析（未执行）。
- 相机是 LiDAR 后方朝前的黑色条状模组（用户已确认）。

## 6. 待办 / 未执行
- 用户挑选样例 ID 后按期刊版式出正式图（未执行）。
- 期刊名称待用户确认。
- 户外平台照片到位后做 R1 三联图：(a) 机器人，(b) 数据集相机帧 + 半透明 ROI，(c) 对应 GT 高程（未执行）。
- GT 生成示意图（LiDAR 累积 + ICP 位姿 → 平面拟合高程）：未执行。
- Orin 实测时延：只有 smoke bench，正式测量未执行。
- 实机闭环导航实验：未执行（需要新实验）。
- REPORT.md 更新、提交/推送：未授权，未执行。
