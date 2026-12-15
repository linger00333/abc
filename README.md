# EF-Elev 期刊扩展版：R550 实验结果与画图交接（2026-12-15）

用途：给其他 agent 画论文图。这里只有文字和数字（交接、报告、CSV/JSON），**没有相机图像、GT/预测栅格或点云**。原始数据和缓存在作者的服务器上（`/data/lixl/protrav_project`，下文路径均相对 `results/r550_v2/`）。

## 先读
1. `r550_v2/HANDOFF_CLAUDE_20261214_T19_fig_plan.md`：期刊图总体规划（图 1–10，参考论文的版式对应）。
2. `r550_v2/HANDOFF_CLAUDE_20261215_T19_gt_fig.md`：图 5（GT 生成示意图）13 张候选、评估、图注草稿。
3. `r550_v2/REPORT.md`：主结果（T3 34 种姿态扰动条件，best.ckpt）。
4. 其余 `HANDOFF_CLAUDE_*` 按时间顺序记录每轮实验；后面的交接会更正前面的错误，以后面的为准。

## 主线与可用的显著结果（均有文件支撑）
论文主线是**姿态（俯仰/横滚）扰动下的鲁棒性**：EF-Elev（免标定）对比 RoadBEV+Aug（`rb_dr`）。图中不放 `rb_static`。
- REPORT §5.2b 配对 MAE 差（EF − RB+Aug，cm，95% CI）：pitch +5 −0.41 [−0.68, −0.13]；joint p+5 r+5 −0.59 [−0.83, −0.31]；joint p−5 r+5 −0.31 [−0.58, −0.10]；clean 与纯 roll 下 EF 略差（+0.03 到 +0.07），CI 含 0。
- 分组增益：joint 3°/5° −6.2% / −12.1%；pitch 3°/5° −5.8% / −11.4%。
- 危险图 AP 从 clean 到 joint5 的下降，EF 比 RB+Aug 少 3.9 AP（CI [−9.6, −0.6]）。
- 距离分段（`T13c_error_maps/range_mae.csv`）：pitch ±5 时 1.38 m 处 MAE RB 2.73 vs EF 1.74；joint ±5 为 2.64 vs 1.72。
- 不支持、不要写成优势：真实姿态分箱（T4）、时序一致性（T5）、规划（T6c）、R550 AFS 消融、LORO、小结构恢复（T17v2：近距离减速带 EF 几乎恢复不出）。

## 画图规则
- 样例只按图像和 GT 挑选，不按预测挑；图注写明 "selected for illustration"。
- 每类图多出候选、带编号和索引，让作者挑。
- 平台照片里机器人标签含 WiFi 密码和二维码，必须裁掉或打码；画面里的路人也要打码。不使用 GNSS/RTK，不取外部地图瓦片。
- IEEE 版式：通栏 7.16 in，单栏 3.5 in。
- 数字只引用文件里有的；没做的写“未执行”。

## 目录
`r550_v2/` 镜像服务器 `results/r550_v2/` 下 2 MB 以内的 md/csv/json。已排除轨迹坐标文件（`traj_*`）和以下划线开头的目录。
