# HANDOFF 2026-12-14 · T17v2 结构评测规格（只写规格，未推理）

前置：HANDOFF_CLAUDE_20261214_T16f_propagation.md。

## 本轮
- 用户决定删除 MH2：T16f 推算不可靠，用户认为可能是该处 GT 叠加没做好。未改动任何已有文件，只在规格里排除。
- 新建 `results/r550_v2/T17v2_struct_eval_manual/spec.json`（sha256 12df4249…）和 `spec_addendum_1.json`（sha256 e91d46e1…），均在评测脚本和任何预测之前写定。v1 规格（T17_struct_eval/spec.json）未改。
- v2 相对 v1 的变化：
  - 结构来源改为 T16f 掩码（用户人工轮廓经里程计推算）；
  - 新增静止帧去重：同一结构相邻保留帧多边形最大顶点位移 < 0.02 m 视为重复；形状不同的多边形不比较；静止段中若有用户标注帧则保留它；
  - 新增距离分层（≤ 2.5 m / > 2.5 m，仅描述）；
  - 新增敏感性分析：只用用户标注帧，若与主分析结论不同，则不做架构决策；
  - MH1、MH4、POLE1 只描述；POLE1 为凹陷，对比为负；排除 MH2，但它的掩码仍从其他结构的外圈中扣除。
- 指标、模型、checkpoint、解码方式、判读规则 R_A/R_B/R_C 与 v1 相同。
- 只用 GT 的帧数预览（打印未保存，已记入 addendum）：BUMP1 6/7、BUMP2 16/18、BUMP3 14/35、MH1 32/33、MH4 13/14、POLE1 10/18。

## 未执行 / 下一步（需用户同意）
1. 新建 `code/protrav_ros/t17v2_struct_eval.py`，mamba 环境，GPU1。
2. 先用 1 个 checkpoint 测速；然后 6 个模型（EF、RB+Aug 各 3 个种子）× best/latest × 期望/众数解码全量推理一次。
3. 输出 per_frame.csv、per_structure.csv、rules.json、run.log，按规格判读并报告全部结果。
