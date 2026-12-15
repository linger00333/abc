# Claude 接手执行交接（2026-12-13，agy 额度用尽后）

## 规则（本轮一直遵守）
- 只新建文件/目录，不改不覆盖已有代码与结果；v2.1 算子锁定 traversability_v21.py sha dde5007e…
- 测试集分析先写 prereg.json（规则+判定）再跑，脚本内置"只跑一次"锁；结果无论好坏全部报告。
- 环境：/home/lixl/miniconda3/envs/mamba/bin/python，CUDA_VISIBLE_DEVICES=1（GPU0/1 常被用户 wh 占用，显存够用）。
- Cindy 自动审核：远端写入需用户点名具体路径；读取结果也最好写明目录。

## 本轮新增（全部为新文件）
| 项 | 脚本 (code/protrav_ros/) | 输出 |
|---|---|---|
| T3 分组配对 CI | t3_paired_ci_table.py | T3_eval/paired_ci_table/ |
| T6c 规划代理 | run_t6c_planning_proxy.py | T6_planning/T6c/ |
| 联合±5°预测 | gen_joint5_preds.py | cache/r550_v2/preds_joint5/ , T3_eval/joint5_predgen/ |
| 颠簸测试 | run_t6c_bumpy.py | T6_planning/T6c_bumpy/（prereg 8d102cd5） |
| 代价地图评估 | run_t6d_costmap_eval.py | T6_planning/T6d_costmap/（prereg e5b1ea39） |

## 关键结论
- T3（MAE，T=1，3种子）：ef−rb_dr 联合3° −0.113 [−0.190,−0.039]，联合5° −0.307 [−0.484,−0.110]；俯仰3/5°显著；横滚各档 EF 略差不显著；clean +0.068 不显著。5°逐种子 −0.47/−0.55/+0.10（s2202 反向，CI 不含种子方差）。AFS 在 R550 上无显著作用。
- T6c（HR105 LHR，越低越好）：clean EF 90.8 / rb_dr 84.4 / rb_static 85.1 / ef_noafs 91.1，各条件 EF 均不优。oracle 复现 407/105 逐帧一致。原因：EF 预测图几乎无致死格（clean 0.05% vs rb_dr 3.8%；315 次中 304 次为零）——地图问题非规划器问题。
- T6c_bumpy（预登记）：主检验 joint5 全HR +2.1 [−1.6,+6.3]、真实|pitch|≥1 +0.7 → NOT SUPPORTED。次要：车头上仰≥1°（29帧）EF 各组更好，joint3 −6.3 [−12.9,−1.7]；车头下俯 EF 显著更差（clean +10.5）。可行帧无"假危险堵路"现象。
- T6d（预登记，AP，正例基率 7.6%）：P1 joint5 AP EF 10.0 vs 9.2 不支持；P2 退化量 EF −4.4 vs rb_dr −8.3，差 −3.9 [−9.6,−0.6] 支持（3 种子一致）；焦距失配 rb_dr 掉 5.8、EF 不变（显著）。两者固定门槛召回率都≈0（EF 0.04%，rb_dr 1.3%）。
- T4（真实姿态分箱 MAE）：仅 pitch≥1 EF 显著好（−0.093）；tilt≥4 与 pitch<−1 EF 更差（不显著）。

## 论文口径建议
主线：高程/危险地图对姿态扰动和内参变化更稳（T3、T6d-P2）；如实写单目高程尚不足以在 2.5 cm 级直接检测危险（T6c、T6d 绝对值）；不得声称"规划更好"。

## 未完成
- REPORT.md 未更新、未 commit/push（未授权）；r03_top10 面板图例未修订；T10（Table III 口径、大车基线是否双目）未做。
- 下一步：姿态预瞄（预测高程 → 四轮接地 → 车身俯仰/横滚，对比 IMU；R550 无悬架）。
