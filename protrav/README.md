# ProTrav (EF-Elev → Probabilistic Traversability & Orin Nano / ROS1 Deployment)

> **Branch Policy**: This `protrav` branch extends [`linger00333/abc`](https://github.com/linger00333/abc) with Phase 1–3 research, code, splits, evaluation results, publication figures, and deployment artifacts under [`protrav/`](./). The [`main`](https://github.com/linger00333/abc/tree/main) branch remains the unmodified original EF-Elev reproducible evidence release (`verify_release.py` intact).

## Directory Map

| Path | Description |
|---|---|
| [`PROTRAV_EXPERIMENT_PLAN.md`](./PROTRAV_EXPERIMENT_PLAN.md) | Master roadmap & changelog (`v2.4`, Phase 1–3 offline complete; onboard E16/E17 pending) |
| [`PROJECT_RULES.md`](./PROJECT_RULES.md) | Project engineering, calibration, numerical parity, and environment isolation rules |
| [`docs/`](./docs/) | Phase 2 & Phase 3 handoff manuals ([`HANDOFF_PHASE2_20261211.md`](./docs/HANDOFF_PHASE2_20261211.md), [`HANDOFF_PHASE3_20261212.md`](./docs/HANDOFF_PHASE3_20261212.md)) |
| [`code/gt_v12/`](./code/gt_v12/) | Self-contained ROS V12.2 (`V12.2_LevelGuardClean`) LiDAR-IMU ground-truth pipeline, viewer & tests |
| [`code/protrav_ros/`](./code/protrav_ros/) | Training, uncertainty calibration, PIT-Copula spatial propagation (`traversability.py`), counterfactual MPPI & blind-zone replay (`replay_planner.py`), pure-NumPy/TensorRT FP16 ROS1 node (`ros1_deploy/`), and unit tests (`tests/`) |
| [`splits/`](./splits/) | Frozen temporal-block (`block60`) and leave-one-recording-out (`loro_r03`) dataset splits |
| [`results/`](./results/) | Phase 2 (`zero_retrain/`, `e6_roscar/`, `e6_lr_ablation/`, `stageB_ablations/`) and Phase 3 (`phase3_propagation/`, `phase3_replay/`, `phase3_figures/`, `phase3_orin_bundle/` metadata & Cholesky factors, `phase2_stageA_summary.md`, `phase3_summary.md`) |

## Intentionally Excluded from Git

- Raw/generated ground-truth point cloud & `.npz` caches (`gt/roscar_v12/`, ~5.2 GB)
- Training checkpoints (`runs/`, ~2.5 GB)
- Exported TorchScript weights (`*.pt`, two 24 MB files under `stageB_ablations/export_e6_s307/` and `phase3_orin_bundle/`)
- Manuscript drafts (`paper/*.tex`)
- Python bytecode caches (`__pycache__/`, `*.pyc`)
