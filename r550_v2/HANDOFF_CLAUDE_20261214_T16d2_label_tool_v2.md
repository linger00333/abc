# HANDOFF 2026-12-14 · T16d2 人工标注网页 v2（在 BEV 上画）

上一份：HANDOFF_CLAUDE_20261214_T15_to_T16d_summary.md（汇总了 T15–T16d，仍然有效，先读它）。

## 本轮做了什么（已执行）
- 新建 `code/protrav_ros/t16d2_label_tool.py`（353 行）；只读复用 `results/r550_v2/T16d_label_tool/` 的 frames/、maps/、data.js、frames_included.csv。v1 目录和脚本没有改动。
- CPU 运行一次（roadbev 环境，nice 10，2 s）→ 新目录 `results/r550_v2/T16d2_label_tool/`（27 MB）：label.html、data.js、frames/ 275 张、maps/ 550 张、frames_included.csv、README.txt、run.log。
- data.js 在 v1 的帧字段上，为每帧增加 pose / pose_inv：锚点时刻的 /odom_combined 位姿，world←base，4×4 行主序。275/275 帧都有位姿。Python 位姿往返误差 4.38e-14 m。
- 已复制到本机 `fs\tmp\t16d2\`（本机上 fs\tmp 对应系统临时目录，与 v1 的 `fs\tmp\t16d\` 并列）。

## 页面功能
- 在右侧 BEV GT 图上单击画多边形（S = 7 px/格，420×672），左侧图像实时显示投影；鼠标在 BEV 上时，左图显示黄色十字。
- 已完成轮廓的顶点可拖动；拖动后重算 uv，并加 edited 时间。
- 相邻帧推算：同一 rec、|Δidx| ≤ 15 内画过的结构，按里程计推算到本帧（虚线）。本帧已有同编号的结构不再显示推算。可点“采用”，记录为 drawn_on = 'propagated' 并附 source_frame。
- 结构改名（全局）、单个轮廓改类型/编号、删除、合并式导入、读取 v1 localStorage（键 r550_manual_labels_v1），v2 自己用 r550_manual_labels_v2。
- 导入 v1 标注：以 bev 为准，重算 uv；原 uv 保存在 uv_drawn；drawn_on = 'image_v1'。用户之后可在 BEV 上拖动修正。
- 导出文件：`labels_manual_v2_YYYYMMDD_HHMM.json`，格式 `{tool: 'R550 manual structure labels v2', exported, data_meta, labels: [{frame, split, type, struct, bev: [[x, z]], uv, drawn_on, time, ...}]}`。
- 离线：无外部库，不联网。

## 本机检查（Node v24，脚本 `fs\tmp\t16d2_check\check_label_page_v2.js`，用模拟 DOM 跑页面脚本）
- 内联脚本语法 OK；275 帧，组 B1/B2/B3/M1/M2；缺失文件 0；无位姿帧 0。
- 在 r04_001489 上画 4 点矩形 → uv 回投影与 bev 的最大差 1.8 mm（uv 只保留 0.1 px 所致）。
- 拖动顶点、切到下一帧、出现 1 条推算轮廓、采用都正常。r04 idx 1476→1477 同一地面点 z 减少 0.438 m，符号正确（车前进）。
- JS xform 往返误差 3.2e-14。v1 导入 1 条；重复导入第 2 次合并 0 条（去重生效）。
- 未执行：真实浏览器交互测试（用户使用即为实测）。注意：同一浏览器两个 file:// 页面能否共享 localStorage 取决于浏览器（Chromium 系一般可以，Firefox 不保证）；不能共享时用 v1“导出”→v2“导入 json”。

## 注意
- 投影按 GT 平面高度计算；凸起物体在图上的顶部会略高于轮廓（几 cm 高，对应几个 px），属正常。
- 远处（> 3 m）标定误差几 px 就相当于 0.35–0.6 m；以 BEV GT 起伏为准画边界，图像只用来认物体。
- 用户 v1 中 B1（r04_001493–1495）用了 MH1/MH2/MH3 三个编号且类型写成“减速带”，可用 v2 的“改名”统一为同一编号。

## 下一步（全部未执行）
1. 用户导出 json → 复制到 A100 新目录（如 `results/r550_v2/T16e_manual_masks/`）。
2. 多边形 → 每帧 3 cm BEV 掩码；未标帧用最近标注帧按里程计推算；出核对图。
3. 写 T17 v2 spec（结构来源 = 人工标注；按距离分层 ≤ 2.5 m / > 2.5 m），再写脚本、测速、推理（GPU1）。
4. 其余积压未执行项见上一份汇总交接。
