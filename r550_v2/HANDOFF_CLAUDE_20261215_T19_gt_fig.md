# HANDOFF — T19 期刊图 5：GT 生成示意图候选（2026-12-15，A100 时钟）

## 目的
为期刊扩展版做“GT 是怎么来的”示意图（图 5）。先按预先写好的规则批量出候选，由用户挑帧；挑完再出终稿。
选帧只用 split CSV 里的 GT 统计和用户 T16e 结构标注，不读任何模型预测。所有候选都是“为示意挑选”，图注须写明。

## 代码与输出（全部新建，未改动任何已有文件）
| 项 | 路径 | 状态 |
|---|---|---|
| v1 脚本 | code/protrav_ros/t19_gt_fig.py | 新建；之后未改 |
| v1 第 1 次运行 | results/r550_v2/T19_gt_fig/ | **中断**：exit 120，输出管道被切断（本机后台 ssh 丢失 stdout），只写出 spec.json、run.log 两行。原样保留作失败记录 |
| v1 第 2 次运行 | results/r550_v2/T19_gt_fig_run2/（stdout：T19_gt_fig_run2_stdout.log） | 同一脚本，经 import 只改 OUT；远端 nohup 运行；13/13 ok |
| v2 脚本 | code/protrav_ros/t19_gt_fig_v2.py | 新建；import v1 复用选帧/过滤/ROI 投影（运行时记录 v1 sha256 bdf7b501…） |
| v2 运行 | results/r550_v2/T19_gt_fig_v2/（stdout：T19_gt_fig_v2_stdout.log） | 13/13 ok；选帧与 run2 完全一致 |
| 本机副本 | fs\tmp\t19_gt_fig\（run2）、fs\tmp\t19_gt_fig_v2\（v2） | 只读拷回 |

v2 只改画法和侧视列规则（spec.json 的 changes_vs_v1）：
- 时间配色改为三类：之前（蓝）、之后（橙）、t 时刻那一帧（品红）。原因：v1 的 RdBu 在 t 附近接近白色，在白底上看不见。
- 侧视列限制在 |x| ≤ 0.6 m。原因：v1 对 S02/S05/R05 选到了 ROI 最边上的列。
- 图例移出数据区；(a) 加 ROI 标签；(e) 中“参与评测”改为绿色。

## 图的构成（单行，7.16 in 宽）
- (a) t 时刻相机帧：ROI 按路面高度投影，虚线以上不属于模型输入（crop_v_min = 224）。
- (b) 对齐后的多帧 LiDAR 俯视图 + 里程计位置。
- (c) 单列侧视：点、底盘锚定路面、3 cm GT 格。
- (d) GT 高程。
- (e) 评测掩码：valid & vis & ~overflow & ~obstacle。

## 核对（文件可追溯）
- 13 帧全部通过“扫描帧重建”核对：用 gt_v12_core.unpack_single_scans_v12 重建的扫描数、去除的车体点数，与 meta ct_diag 完全一致。
- 有点的扫描帧数（n_scan_ids）在 13 帧中全部等于 active_scans_v10。
- t 时刻扫描帧起始时间与 anchor 时间之差：13 帧全部为 0.000 s。
- 相机帧与 anchor 时间差 |image_delta|（manifest，n=3950）：中位 8.4 ms，p95 16.2 ms，最大 29.7 ms。
- ROI 内点数：t 时刻单帧 502–799 点，全部对齐帧 45,785–152,082 点；ROI 共 5,760 格（96×60）。单帧点数少于格数，可作为“必须多帧累积”的直观依据（属我们的分析，非论文结论）。

## 候选评估（我的目测判断；relief = GT p95−p5，来自 split CSV；sweeps = n_scan_ids）
| ID | 帧 | split | 内容 | relief cm | sweeps | 备注 | 建议 |
|---|---|---|---|---|---|---|---|
| S01 | r04_001494 | test | BUMP1 减速带，远端横带 | 2.82 | 113 | 干净；图像里减速带小且远 | 备选 |
| S02 | r04_001635 | val | BUMP2 黄黑减速带，相机与 GT 对应清楚 | 3.52 | 146 | 干净 | **首推** |
| S03 | r01_001550 | val | BUMP3，逆光暗图 | 1.85 | 105 | 远处环状缺测条纹 | 不推荐 |
| S04 | r04_000398 | test | MH1 草地，远端路沿 | 5.58 | 161 | 画面有行人，选用须打码 | 不推荐 |
| S05 | r04_000505 | test | MH2 井盖（近处可见） | 10.79 | 158 | filters_failed（vis 68.4%、span 1.85 m）；GT 噪声大 | 不推荐 |
| S06 | r04_000601 | test | MH4 | 13.09 | 95 | filters_failed（span 1.8 m）；GT 噪声大、缺测多 | 不推荐 |
| S07 | r04_000676 | val | POLE1 标注帧，GT 为圆形凹陷，点紧贴 GT | 8.43 | 81 | filters_failed（仅 span 1.92 m < 2.0）；图像中凹陷不明显 | 推荐（须注明标记） |
| R01 | r01_000892 | train | 草地凹陷，非常干净 | 14.97 | 89 | — | **推荐** |
| R02 | r01_000635 | train | 草地凹陷后上坡 | 14.96 | 132 | 近处有不可见区域 | 推荐 |
| R03 | r03_000183 | train | 斜向减速带，暗图 | 3.73 | 82 | 远处环状缺测 | 备选 |
| R04 | r03_000310 | train | 基本平坦 | 3.44 | 105 | 远处噪声、环状缺测 | 不推荐 |
| R05 | r04_001115 | train | 锯齿状条带 | 11.75 | 110 | 像 GT 伪影（通过全部过滤条件），以后值得查 | 不推荐 |
| R06 | r04_000309 | train | 坡道 | 10.11 | 161 | 远处缺测多；中间远处疑似有人，选用前核对 | 备选 |

供用户权衡（我们的分析）：T17v2 显示 EF 在近距离几乎恢复不出 BUMP1–3。若正文不讨论小结构恢复，图 5 用减速带可能让审稿人到后面的预测图里找减速带；R01/S07 这类大尺度凹陷可避开这一点。由用户决定。

## 图注草稿（终稿按所选帧改）
Fig. 5. Ground-truth generation on the R550 data (example selected for illustration). (a) Camera frame at time t with the BEV region of interest (ROI) projected at road-plane height; rows above the dashed line are not part of the model input. (b) LiDAR sweeps recorded before (blue) and after (orange) t, registered into the robot frame at t; the sweep at t alone (magenta) is sparse. (c) Side view of one grid column: points, chassis-anchored road plane and the resulting 3 cm GT cells. (d) GT elevation. (e) Cells used for evaluation: LiDAR support, visible in the model input, no overflow.

## 未执行
- 用户挑帧；按所选帧出终稿（字体对齐正文、必要时打码、定稿图注）。
- 可选变体“GT 投影回相机图像”：未执行。
- 图 6–10 重画、Orin 计时、REPORT.md 更新：未执行。
