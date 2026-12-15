# HANDOFF Claude 2026-12-14 — T14 特征场景图、真机数据图、EF 过度平滑

上一份交接：`HANDOFF_CLAUDE_20261214_T12_T13_figs.md`（其中的勘误仍有效）。本轮只新建文件，没有修改或删除任何已有代码/结果；`traversability_v21.py` 未动。

## 1. 本轮起因（用户反馈）
- 黑虚线“GT 路线”从哪来？是不是小车真实轨迹？
- 危险单元如何定义？采集时小车直接开过了减速带。
- EF-Elev 基本没有代价图；井盖场景里没识别出井盖。
- 要求：先挑减速带/井盖/凹坑场景，图里放高程图；全部重画；真机图没画。
- 用户选择：真机图 = “真机数据图”（离线回放，非闭环）；危险显示 = 只画连续代价 + 台阶高度，不画二值危险。

## 2. 对用户问题的回答（含证据）
1. **GT 路线**：在 GT 代价图上运行 MPPI 得到的 oracle 规划（T6c 设置：start (0, 1.28) m，goal z = 3.75 m，随机种子 900000+fi）。**不是**小车真实轨迹。真实轨迹（里程计）见 `T14_route_fig_v2` 的 (a)(b)。
2. **危险单元**：锁定的 v2.1 算子。step > 2.5 cm、或 slope > 15°、或 overflow（|h| ≥ 19.75 cm）判为 lethal。step = 27×21 cm footprint 内相对局部平面残差的 P90−P10。h_clr = 2.5 cm 依据 R550 四驱版 65 mm 轮（R_w 3.25 cm，取 < 0.7–0.8 R_w）。
   - **与实车矛盾**：实车是 PLUS 高配版（独立悬挂、充气胎），且实际开过了减速带。r04_001499（减速带在前方 1.55 m）的 GT step 最大 3.31 cm，GT cost = 1.0（lethal），但小车开过去了。r04_001497（减速带在前方 2.5 m）的 GT step 最大 1.97 cm，cost 0.39。
   - **结论**：二值 lethal 阈值需要按实车越障能力重新标定（建议另立 v2.2 并预注册；未执行）。本轮所有图只画连续代价。
3. **EF 代价图为空 = EF 预测过度平滑**。不是解码温度造成的（所有模型 T = 1.0），也不是可视化造成的（缓存与 T3 per-frame MAE 一致）。
   - T6d `results.csv`，全测试集，clean，在 GT step-lethal 单元上：

     | 模型 | 平均预测 step | recall@s>1 | AP |
     |---|---|---|---|
     | GT 本身 | 5.07 cm | — | — |
     | EF | 0.085 cm | 0.04% | 14.41 |
     | RB+Aug | 2.49 cm | 1.28% | 17.52 |
     | ef_noafs | 0.33 cm | — | — |

   - 单场景 r04_001497（clean，中心线 |x| ≤ 0.3 m）：剖面起伏 GT 3.79 / RB 1.90 / EF 0.35 cm；减速带处 ±0.12 m 均值 GT 2.47 / RB 1.58 / EF 0.21 cm。
   - **影响**：T6d 的“退化更小（EF AP 少降 3.9）”很可能受 EF 本身平坦（地板效应）混淆。写进论文前必须加 caveat 或重新做预注册分析（未执行）。
4. **井盖**：在 LiDAR GT 中井盖与周围铺装齐平。r01_001031 / r01_001033：前方 1.22–1.58 m 整行（全宽 1.8 m）比该帧中位数高 +5…+8 cm，1.6–1.9 m 处斜坡降到约 −1 cm。
   - 可见高差是铺装边缘：z_edge = 1.785 m，近端行均值 5.85 cm，远端 −0.97 cm。不是井盖凸起。
   - GT cost 最大约 0.28（斜坡，未达 15°）。
   - 齐平的井盖在高程图上不可识别，需要语义信息。
   - 两个模型都没恢复约 6 cm 的铺装高差（剖面起伏 GT 7.56 / RB 2.78 / EF 1.17 cm；RB 在近端符号还反了）。
5. **凹坑**：测试集中没有路面凹坑。
   - 草地段（r04 375–429、496–609）GT 起伏和凹陷很大，但多为草和 LiDAR 噪声，不适合展示。
   - 人行道“路沿”候选（r04_001075–001081）的 GT 主要是横向 LiDAR 环纹伪影（`T14_zoom_cand3`）。

## 3. 新文件（全部新建）
脚本在 `code/protrav_ros/`；默认 roadbev 环境（`/home/lixl/miniconda3/envs/roadbev/bin/python`），只用 CPU。

| 脚本 | 输出目录（results/r550_v2/） | 状态 |
|---|---|---|
| t14_scene_survey.py | T14_scene_survey/ | GT 起伏打分 frame_scores.csv、gt_relief_maps.npz、10 页 survey（只看图像和 GT） |
| t14_zoom.py | T14_zoom_cand1/2/3/ | 候选帧放大页（只有 GT） |
| t14_feature_figs.py | T14_feature_figs/ | v1，排版有问题，已被取代；`feature_numbers.csv` 仍有效 |
| t14_feature_figs_v2.py | T14_feature_figs_v2/ | 排版修正，已被取代 |
| t14_feature_figs_v3.py | T14_feature_figs_v3/ | 字号 ≥ 7 pt、预测只在相机视野内显示；图例被裁，已被取代 |
| **t14_feature_figs_v4.py** | **T14_feature_figs_v4/** | **当前版本**（见下方说明） |
| t14_route_map.py | T14_route_map/ | 每 2 帧取一帧 LiDAR，用里程计配准，5 cm 栅格 map_r04/r01.npz、traj_*.csv、预览图 |
| t14_route_fig.py | T14_route_fig/ | v1，标题被裁、start 压线，已被取代 |
| **t14_route_fig_v2.py** | **T14_route_fig_v2/** | **当前版本**：真机数据图 + route_fig_numbers.csv |

- **feature v4 内容**：8 张图 = 减速带 r04_001497 / r04_001499、井盖 r01_001031 / r01_001033，各分 neg（−3°/−5°）和 pos（+3°/+5°）两组 joint 扰动。
  - 列：相机输入 | 高程 GT / RB+Aug / EF | 连续代价 GT / RB+Aug / EF | 中心线剖面。
  - 种子 1101。高程以 clean GT 中位数为零点，范围 ±3 cm。
- **真机数据图内容**：(a) r04 和 (b) r01 的 LiDAR 俯视图 + 行驶路径 + 测试帧 + 场景位置；(c) 减速带 r04_001497；(d) 铺装上的井盖 r01_001031。
- 每张图内都校验 MAE 与 T3 per-frame 一致（|Δ| ≤ 1e-3）。

## 4. 关键数字（均来自上述文件）
- r04_001499 clean，减速带 ±0.15 m 带内：step 最大 GT 3.31 / RB 0.75 / EF 0.20 cm；cost 最大 GT 1.0 / RB 0.077 / EF 0.008。
  - joint −3°：RB step 6.46 cm、cost 1.0（虚高）；EF step 0.30 cm。
- r01_001031 joint +5°：MAE RB 10.68 vs EF 3.20 cm。r04_001497 clean：MAE RB 0.51 vs EF 0.66 cm。
- 路线：
  - r04 308.9 m、1893 帧、253 测试帧
  - r01 270.2 m、1792 帧、235 测试帧
  - r03 的 55 帧测试未画
- **里程计跳变**：相邻样本间距 > 1 m 的，r04 有 15 处，其中 12 处在 0.40 s 内（是里程计不连续，不是缺帧）；r01 有 27 处（dt 0.4–277 s）。
  - 未修正；路线图只用于可视化。
  - 跳变对 GT 累积窗口有没有影响：**未检查**（r04_001463→001464 落在减速带测试段内，但离 1497 有 34 帧）。
- **视野掩码**：BEV 单元按地面平面投影到 640×256 裁剪图（原始内参，未做畸变）。只有 r01_001031 有 7 个评测单元落在近似视野外（5335 vs 5342），可忽略。

## 5. 图注草稿（英文）
- **特征图**：Examples were selected for illustration from image and GT only; quantitative results are computed on the full test set. Elevation is relative to the clean-GT median; predictions and costs are shown inside the camera field of view; cost from the locked v2.1 operator shown as a continuous value.
- **真机图**：Real-robot data, offline replay (not closed-loop).
  - (a,b) Top-down LiDAR map registered with wheel/IMU odometry (no loop closure; dotted: jumps > 1 m between consecutive samples), driven path, test frames and scene locations.
  - (c) Speed bump: GT shows a ~3 cm bump 2.5 m ahead; RoadBEV+Aug partially recovers it, EF-Elev predicts an almost flat surface.
  - (d) Manhole cover on raised paving: the cover is flush with the paving in the LiDAR GT; the ~6 cm change is the paving edge 1.8 m ahead, which neither model recovers.
  - Seed 1101, clean condition.

## 6. 证据边界
- 示例为说明而挑选（只依据图像和 GT，未看预测），定量结果来自全测试集。
- “EF 过度平滑”来自 T6d 全测试集统计和本轮单场景数值。换 mode/argmax 解码能否恢复：未执行（logits 未缓存，需要重新推理）。
- 真机图是离线回放，不是闭环；E16 闭环（路沿/减速带/草地）未执行。
- 路线图用里程计配准，无回环，方向任意。未使用 GNSS/RTK，未获取任何外部地图瓦片。

## 7. 未执行 / 待办
- 按实车越障能力重新标定 h_clr（需要实测能越过的最大台阶），并预注册 v2.2 算子。
- T6d 退化结论的地板效应复核（例如按各模型 clean 能检出的单元做条件分析），需先写 spec。
- EF 平滑原因调查（解码方式、损失与正则、AFS 模块），需要推理或训练：未执行。
- 平台照片图：等用户户外照片，必须裁掉或模糊 WiFi 标签，不能用 b478815… 那张。
- GT 生成流程图、Orin 计时、REPORT.md 更新、commit/push：未执行。
- 自动审核对 code/ 下每个新文件都要求单独确认；被拦时先问用户，不要原样重试。
