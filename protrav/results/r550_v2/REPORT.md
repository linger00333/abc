# R550 补充实验工单执行报告（Checkpoint A）

> **日期**：2026-12-13  
> **工单版本**：`R550补充实验工单.md`（v1）  
> **服务器根目录**：`/data/lixl/protrav_project/`  
> **仓库基线 Commit Hash**：`97bf28b0654574affd2792b34c5c1aace1d63a85`（`/data/lixl/protrav_project/code/abc/` `main` 分支；详见第 5 节推送说明）  
> **当前阶段**：**已抵达检查点 A 并按工单要求暂停**（未修改任何既定阈值，未启动 T6c）

---

## 1. 任务总览状态

| 编号 | 任务 | 状态 | 说明 |
|---|---|---|---|
| **T0** | 修正 RoadBEV 增强投影；支持联合扰动 | **已完成 ✅** | `AC-T0-1..4` 全部通过 |
| **T1** | 重训 `rb_dr`（3 seeds + `loro_r03` s307） | **部分完成 / 训练中 ⏳** | `s307` **已完成**（`best_val_MAE=0.7656 cm` @ ep11）；GPU 0 正在续跑 `s1101`、`s2202`；GPU 1 即将跑 `s307_loro` |
| **T2** | 训练 `ef_noafs`（3 seeds） | **3 seeds 全部完成 ✅** | `s307`（软链复用, `0.7934`）、`s1101`（`0.8110`）、`s2202`（`0.7876`）全部完工，`no_afs: true` |
| **T3** | 统一评测 `eval_roscar_v2.py` | **Checkpoint A 回归已过 ✅（全量待 T1/T2）** | `AC-T3-1, 2, 6, 7` 全部完成并通过；34 工况全量跑待 T1/T2 结束 |
| **T4 / T5** | R1 真实姿态误差 / R2 时序一致性 | 待执行 | 依赖 T3 全量结果 |
| **T6a** | 新危险定义 `traversability_v2.py` 与单测 | **已完成 ✅** | 5 项合成规则 + 30% 掩膜单测全部通过 |
| **T6b** | GT 门槛检查（G1–G4 + 40 帧可视化面板） | **已完成并触发暂停 ⏸** | **G4 通过（HR=99 帧 ≥ 50）**；**G1（`1.6919% > 1.0%`）与 G2（`14.708% > 13.369%`）未过门槛**，按工单已停止于检查点 A |
| **T6c / T7–T10** | 开环规划代理、R4、Orin 压测、闭环与 `data1` | 待验收裁决 / 后续执行 | 等待检查点 A 验收方结论 |

---

## 2. 实际运行的命令行

```bash
# 1. T0 修改前 20 样本 static 模式基准哈希抓取
/home/lixl/miniconda3/envs/mamba/bin/python /tmp/snapshot_static.py

# 2. 全量单元测试（含 T0 + T6a，替代未安装的 pytest）
/home/lixl/miniconda3/envs/mamba/bin/python -m unittest discover \
  -s /data/lixl/protrav_project/code/protrav_ros/tests -p 'test_*.py' -v \
  2>&1 | tee /data/lixl/protrav_project/results/r550_v2/T0_proj/test_output_all.txt

# 3. AC-T0-2 smoke 验证
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/data/lixl/protrav_project/code \
/home/lixl/miniconda3/envs/mamba/bin/python -m protrav_ros.train_roscar \
  --method roadbev_mono --rb-aug-proj consistent --smoke \
  --run-dir /data/lixl/protrav_project/results/r550_v2/T0_proj/smoke_rb_dr

# 4. AC-T0-3 & AC-T0-4 核验
/home/lixl/miniconda3/envs/mamba/bin/python /tmp/verify_t0_ac.py

# 5. T1 & T2 后台双卡并行训练队列（nohup）
nohup bash /tmp/run_gpu0_t1.sh </dev/null > /data/lixl/protrav_project/results/r550_v2/logs/gpu0_train.log 2>&1 &
nohup bash /tmp/run_gpu1_t2.sh </dev/null > /data/lixl/protrav_project/results/r550_v2/logs/gpu1_train.log 2>&1 &

# 6. AC-T3-1 (T=1 clean) 与 AC-T3-2 (T_scalar 三条件，batch_size=1) 回归
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/lixl/protrav_project/code \
/home/lixl/miniconda3/envs/mamba/bin/python -m protrav_ros.eval_roscar_v2 \
  --models ef,rb_static --split block60 --temperature-mode t1 --conds clean --batch-size 1 \
  --out-dir /data/lixl/protrav_project/results/r550_v2/T3_eval/reg_t1

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/lixl/protrav_project/code \
/home/lixl/miniconda3/envs/mamba/bin/python -m protrav_ros.eval_roscar_v2 \
  --models ef,rb_static --split block60 --temperature-mode scalar --conds clean,rot_pitch_+5,e13_fx570 --batch-size 1 \
  --out-dir /data/lixl/protrav_project/results/r550_v2/T3_eval/reg_scalar

# 7. T6b GT 门槛全量统计、Oracle MPPI 与图件绘制
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/lixl/protrav_project/code \
/home/lixl/miniconda3/envs/mamba/bin/python -m protrav_ros.run_t6b_gt_gates

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/data/lixl/protrav_project/code \
/home/lixl/miniconda3/envs/mamba/bin/python /tmp/diag_t6b.py

/data/lixl/envs/isfusion/bin/python /data/lixl/protrav_project/code/protrav_ros/plot_v2_checkpoint_a.py
```

---

## 3. 验收标准（AC）证据与核心数值

### 3.1 T0（投影一致性与联合扰动）

| AC | 验证结果 | 关键证据与数值 |
|---|---|---|
| **AC-T0-1** | **通过 ✅** | `results/r550_v2/T0_proj/test_output_all.txt`：`Ran 15 tests in 20.617s -> OK`（含 `test_proj_consistency` 四项检查及全部原有 13 项测试）。 |
| **AC-T0-2** | **通过 ✅** | `results/r550_v2/T0_proj/smoke_rb_dr/smoke/reports/preflight.json`：`losses=[5.1769, 4.9608]`，`grad_norm=3.5745`，`params_changed=398`，`peak_vram_gb=15.349`，`val_smoke_mae=2.0136`。 |
| **AC-T0-3** | **通过 ✅** | `results/r550_v2/T0_proj/ac_t0_3_4_check.json`：前 50 个训练样本（seed 307, ep 1）中 `28` 帧施加旋转，`proj_index` 元素变更率均值 `0.5474`（体素变更率 `0.8208`）；其余 `22` 帧未旋转样本变更率为严格 `0.0`。 |
| **AC-T0-4** | **通过 ✅** | `results/r550_v2/T0_proj/static_before_hashes.json`、`ac_t0_3_4_check.json`、`t0_code.diff`：修改前后 `static` 模式 20 样本 × 6 张量字段（`image, proj_index, proj_valid, sup_mask, inrange_mask, overflow_mask`）`mismatches=0`，逐位一致。 |

### 3.2 T1 / T2（最新完成情况与校验码）

- **`T2 ef_noafs` 参数量差（AC-T2-2 ✅）**：`num_params(ef) - num_params(ef_noafs) = 5,318,434 - 5,254,130 = 64,304`（约 `0.0643M`），与稿件 `~0.064M` 一致。配置差分见 `results/r550_v2/T2_ef_noafs/s307_config.diff`。
- **`T2 ef_noafs` 全部 3 个种子已完成（AC-T2-1 / AC-T2-3 ✅）**：
  - `s307`（软链至 `runs/e7_ef_elev_no_afs_s307`）：`best_epoch=22`，`best_val_MAE_cm=0.7934`，ckpt sha256 `b93fed88bf33cbce86f5acfaeb131599f3ce2747fd003c7a8373b84e218724e4`。
  - `s1101`：`best_epoch=6`，`best_val_MAE_cm=0.8110`，耗时 `2033.3 s`，ckpt sha256 `7f1da5a6cc22c0fc3e4d9e5b990a0e020a190112e4ad0b3a04b51b9d5f7a58a2`。
  - `s2202`：`best_epoch=5`，`best_val_MAE_cm=0.7876`，耗时 `1721.7 s`，ckpt sha256 `d9dbd2ff91d4dfab6d9634614383c2c3ed44a36cd988740d29e030631941c810`。
  - `run_config.json`、`history.json`、`training_complete.json` 已归档至 `results/r550_v2/T2_ef_noafs/s{307,1101,2202}/`。
- **`T1 rb_dr`**：
  - `s307` **已完成 ✅**：`best_epoch=11`，`best_val_MAE_cm=0.7656`（对比旧 `rb_static s307` `val_MAE=0.7787`，仅差 `-1.68%` < 15%），耗时 `3399.8 s`，ckpt sha256 `ea96ecdc022fab90b3d7504ceb2b7b6f6affe8fa59ce251cc3f284a871e7fabf`；元信息已归档至 `results/r550_v2/T1_rb_dr/s307/`。
  - GPU 0 正在训练 `s1101`（随后 `s2202`）；GPU 1 队列正衔接 `e6v2_roadbev_mono_dr_s307_loro`。

### 3.3 T3 Checkpoint A 回归、符号检查与内参来源

| AC | 验证结果 | 关键证据与数值 |
|---|---|---|
| **AC-T3-1** | **通过 ✅** | `results/r550_v2/T3_eval/reg_t1/summary.csv`（`T=1, clean`）：`ef = 1.5402 cm`（参考 `1.5403`，差 `0.0001`）；`rb_static = 1.4931 cm`（参考 `1.4931`，差 `0.0000`）。 |
| **AC-T3-2** | **通过 ✅** | `results/r550_v2/T3_eval/reg_scalar/summary.csv`（`T_scalar, batch_size=1`）：`ef` clean `1.5405`（ref `1.5405`）、`rot_pitch_+5` `2.1525`（ref `2.1525`）、`e13_fx570` `1.5405`（ref `1.5405`）；`rb_static` clean `1.4934`（ref `1.4934`）、`rot_pitch_+5` `2.4691`（ref `2.4691`）、`e13_fx570` `1.6113`（ref `1.6113`），6 项误差均 `≤ 0.0001 cm`。 |
| **AC-T3-6** | **通过 ✅** | `results/r550_v2/T3_eval/pitch_sign_check.png`（基于 `r01_000243`）：施加 `rot_pitch_+3` 时标称地平线在图像中**上移**（`v_crop` 从 `144.0` 移至 `115.3` px），物理上对应相机**低头**；`rot_pitch_-3` 时地平线**下移**（`144.0 → 173.5` px），对应相机**抬头**。 |
| **AC-T3-7** | **通过 ✅** | `fx=570.34` 来源于 `/data/lixl/roscar_dataset_20261207/gt_preview/reports.json`（及 `roadbev5mix_v2/index.html`）记载的原始 ROS2 bag `/camera/color/camera_info` 名义出厂未标定焦距（`570.3422047415297`），区别于本项目正式使用的 V5 Plan B 重标定内参 `/data/lixl/roscar_dataset_20261207/gt_preview/calibration_planb_v5/best_calibration.json`（`fx = fy = 523.6494`）。 |

### 3.4 T6a & T6b（新危险定义与 GT 门槛检查）

- **T6a 合成单测**：已并入 `results/r550_v2/T0_proj/test_output_all.txt`（`test_traversability_v2_pred_and_gt_masked` 全部通过）。
- **G1 & G2 对比总表**（证据：`results/r550_v2/T6_planning/gt_gates_table.csv`、`gt_gates_summary.json`、`gt_gates_diagnosis.json`）：

| 集合 / 分区 | 帧数 | 有效格数 | `v1` 非溢出致死 % | `v1` 溢出 % | **`v2` 非溢出致死 %** | `v2` 溢出 % | 门槛状态 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`loro_r03_test`（G1 全 264 帧）** | 264 | 1,171,809 | 1.9342% | 0.0008% | **1.6919%** | 0.0008% | **未过（要求 ≤ 1.0%）** |
| **`block60_test` 总体（G2）** | 543 | 2,140,570 | 13.3686% | 0.3632% | **14.7080%** | 0.3632% | **未过（不降反升）** |
| └ `block60_test_r01` | 235 | 854,419 | 7.6920% | 0.8107% | **8.6202%** | 0.8107% | — |
| └ `block60_test_r03` | 55 | 249,374 | 4.2017% | 0.0000% | **3.3849%** | 0.0000% | — |
| └ `block60_test_r04` | 253 | 1,036,777 | 20.2516% | 0.0818% | **22.4484%** | 0.0818% | — |
| `block60_train` | 2,466 | 10,809,295 | 9.5968% | 0.4997% | **9.5887%** | 0.4997% | — |
| `block60_val` | 542 | 2,321,449 | 5.2117% | 0.0951% | **5.9044%** | 0.0951% | — |

- **G3 可视化面板**：`results/r550_v2/T6_planning/gt_hazard_panel/`（共 `40` 张 PNG：30 张按录制等间隔 + 10 张非溢出致死占比最高）。目视抽检结论：
  - 真障碍定位准确：例如 `r01_001798`（`97.14%`）角隅红棕区严格对应画面右侧实测长椅；`r04_000597`（`90.17%`）对应大面积颠簸高草丛与下沉井盖；
  - 误报/放大来源明确：如 `r03_000189`（`5.64%`）在 `z=3.1–3.7 m` 稀疏扫描带/路缘过渡处因 `9×7` 足迹窗跨接扫描线与路缘，出现成片红色 `step_fp > 2.5 cm`。
- **G4 Oracle MPPI（`block60_test` 543 帧）**：
  - 可行帧数：**`300` 帧**；
  - **危险相关可行帧数（HR 帧）**：**`99` 帧**（**通过 AC-T6-G4 ≥ 50 帧门槛 ✅**）；
  - 溢出格占 HR 判定的比例：**`0.0%`**（99 帧 HR 全部由走廊内几何致死格触发，不含溢出格）。

---

## 4. G1/G2 未过门槛的原因诊断（供检查点 A 裁决）

`gt_gates_diagnosis.json` 对 `step` 与 `slope` 的拆解说明了两个精确原因（**已严格按工单暂停，未擅自改任何阈值或公式**）：

1. **`block60_test` 上 `v2` 非溢出致死率反升（`13.369% → 14.708%`）**：`v1_step = 12.441%`, `v1_slope = 2.716%`；而 `v2_step = 14.569%`, `v2_slope = 2.691%`，`step_mean` 从 `1.367 cm` 升至 **`1.574 cm`**（p95 从 `4.785 cm` 升至 `5.749 cm`）。物理原因是 `v1` 仅在 `3×3`（`9×9 cm`）邻域取极差，而 `v2` 将台阶窗扩大为 `9×7`（`27×21 cm`）且两端仅各去 `1` 个极值——这使每一条真实路缘/草丛起伏的致死晕圈沿足迹半宽大幅扩张，同时把 `27×21 cm` 窗口内的曲面曲率与剩余离散噪声计入残差全距。
2. **`r03_all_264` 上 `v2` 仍为 `1.692%`（高于 `1.0%`）**：`v1_step = 1.900% → v2_step = 1.687%`, `v2_slope = 0.058%`。虽然 `r03` 主路面平整，但其中包含靠近路缘、排水沟、盲道条纹（如 `r03_000189`）及远端稀疏扫描带交替的高程过渡格，`9×7` 窗口的 `2nd-max - 2nd-min` 仍将其判为 `> 2.5 cm`。

---

## 5. 遇到的问题与环境/工单偏离说明

1. **`pytest` 未安装**：A100 `mamba` 环境中无 `pytest` 模块，已用 `unittest.TestCase` 编写 `tests/test_r550_v2.py`（同时兼容 `pytest`）并以 `python -m unittest discover` 跑通全部 15/15 项测试。
2. **`eval_roscar_v2.py` batch size 精度细节**：`batch_size=4` 在 `cudnn.allow_tf32=True` 下导致 `ef, rot_pitch_+5` 产生 `0.0025 cm` 微差（`2.1550 vs 2.1525`）；将默认 `--batch-size` 锁定为 `1`（与 `eval_roscar.py` 一致）后，所有 6 项 `AC-T3-2` 回归结果与参考表吻合至 `< 0.0001 cm`。
3. **Git 推送方式**：因 A100 无 GitHub 推送私钥且 `/data/lixl/protrav_project/code/protrav_ros/` 独立于 `code/abc` 目录，本次检查点 A 全部改动代码与小体积结果（`< 20 MB`、不含 checkpoint 与 `.npz` 缓存）已通过本地临时浅克隆同步提交并推送至 `linger00333/abc` 的 `protrav` 分支，推送后已删除本地临时目录。
