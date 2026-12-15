# HANDOFF 2026-12-14 · T16e 人工标注核查与修正

前置：HANDOFF_CLAUDE_20261214_T16d2_label_tool_v2.md（标注网页 v2）、HANDOFF_CLAUDE_20261214_T15_to_T16d_summary.md（T15–T16d 汇总）。

## 输入
- 用户用 v2 网页标注后导出 7 次（本机 `C:\Users\13790\Desktop\标注\`，22:41–22:49）。每次都包含前一次的全部内容，最新的 22:49 共 15 个轮廓、14 帧（test 9、val 6）。
- 7 个文件原样上传到 `results/r550_v2/T16e_manual_label_check/raw/`，sha256 本机与 A100 一致。22:49 文件的 sha256 为 568ccde2…。

## 已执行
1. `code/protrav_ros/t16e_label_check.py`（新建，CPU，roadbev 环境）：只用 GT，不看预测。逐个轮廓统计 GT 对比（轮廓内中位数减去外圈 0.15–0.45 m 中位数）、轮廓内起伏、轮廓外 0.3 m 内的凸起格数、世界坐标中心、里程计分段，并画核对图。
   - run 1：写完 polygon_stats.csv 后，画图时崩溃。原因是 data.js 里的 M 是 4×4，脚本按 3×4 reshape。失败版本保存在 `T16e_manual_label_check/t16e_label_check_run1_failed.py`。
   - 修正脚本：M 取 reshape(4,4)[:3]；已有 csv 时重算并逐字节比对，不覆盖。run 2 因 read_text 把换行转换掉，比对失败（AssertionError）；改为 read_bytes 比对。run 3 成功：重算结果与 run 1 csv 逐字节相同，生成 check_sheet_1–3.png。
2. 核查结论（我们的分析，依据 polygon_stats.csv 和核对图）：
   - 位置基本正确。减速带 GT 对比 2.0–3.2 cm；井盖 2.7–6.8 cm，MH1.2 例外，只有 1.0 cm。
   - 减速带轮廓远侧普遍比 GT 凸起短 1–2 格（3–6 cm）。外圈从 0.15 m 开始，不影响对比指标，不修。
   - POLE1：GT 比周围低约 6 cm，是凹陷。
   - r01 里程计跳变：idx 1481→1482 之间航向 −8.2°→−49.1°，位移 0.98 m，一帧内不可能。所以 BUMP3（1477）与 BUMP3.1（1482）在世界坐标上相差 3.15 m，但实为同一减速带。后续按里程计推算时，不得跨过这一跳变。
   - r04 M 区域按“>15°/帧”规则也被切出多段（转弯处 16–19°/帧）。这条阈值可能过严，真实转弯也会被切开，未核实。
3. 用户在对话中确认的修正（2026-12-14），由 `code/protrav_ros/t16e2_label_corrections.py`（新建）一次生成新文件 `labels_manual_v2_corrected_20261214.json`、corrections.csv、check_sheet_corrected.png、run_corrections.log：
   - BUMP3.1/3.2 → BUMP3；MH1.1/1.3 → MH1。每帧都保留（用户说 .1/.2 是同一物体、重画；确认“都保留，统一编号”）。
   - MH1/MH2/MH4 类型 speed_bump → manhole（导出时一直是默认类型）。
   - 删除 MH1.2（r04_000403）。
   - r04_001635：同一减速带画了两遍，且它是 B2（距 B1 25 m）。保留无边交叉的那份（原名 BUMP1）并改名 BUMP2，删除自相交的原 BUMP2。
   - POLE1：类型改为 other，relief_sign = depression（用户：坑/凹陷，保留）。
   - 结果共 13 个轮廓：BUMP1 3 帧（B1，test）；BUMP2 1 帧（B2，val）；BUMP3 3 帧（B3，r01 val）；MH1 3 帧、MH2 1 帧、MH4 1 帧（test）；POLE1 1 帧（val，凹陷）。
4. 本机副本：`fs\tmp\t16e\`（核对图、修正版 json、csv、log；zoom_review/ 为我核查时裁的 5 张放大图）。

## 未执行 / 下一步
1. 掩码转换：把多边形转成每帧 3 cm BEV 掩码；未标帧从同结构最近的标注帧按里程计推算，不跨 r01 跳变（idx 1481/1482）。推算范围待定，需先出推算核对图给用户看。
2. T17 v2 spec：结构来源改为人工标注；按距离分层（≤ 2.5 m / > 2.5 m）；凹陷（POLE1）与凸起分开或排除，需在 spec 中预先写定。BUMP2 只有 1 帧标注、MH2/MH4 各 1 帧，推算质量需核对。
3. 写 spec 之后：脚本、测速、推理（GPU1，mamba 环境）。
4. 其余积压见 T15_to_T16d 汇总。
