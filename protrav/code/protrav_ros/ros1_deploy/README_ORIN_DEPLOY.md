# ProTrav ROS1 Noetic + Jetson Orin Nano 8GB Deployment Guide

## 1. Architecture & Memory Budget (`< 3.5 GB` RAM, `>= 8-10 Hz`)
- **Zero PyTorch Onboard**: `ros1_deploy/` uses **TensorRT 8.5+ FP16** (`trt_infer.py`) + **pure NumPy** (`numpy_traversability.py`, `rolling_map.py`) so no PyTorch runtime is loaded on Orin Nano 8GB.
- **Inputs / Outputs**:
  - Subscribes: `/camera/color/image_raw` (`sensor_msgs/Image`, `480x640`, cropped `v in [224, 480)` -> `256x640`), `/odom` (`nav_msgs/Odometry`), `/tf`.
  - Publishes: `/protrav/costmap` (`nav_msgs/OccupancyGrid`, `96x60 @ 3 cm`, `origin=(1.20, -0.90, 0)`), `/protrav/grid_map` (`grid_map_msgs/GridMap`), `/protrav/diagnostics` (JSON stage timings + RSS MB).
  - Velocity-spike guard: Resets `RollingElevationMap` if `ds > 0.45 m`, `|dyaw| > 25 deg`, `v > 2.2 m/s`, or `|w| > 90 deg/s`.

## 2. Build TRT Engine on Orin Nano
1. Export ONNX (`opset >= 16`) on a clean environment with `onnx` installed using `code/protrav_ros/export_onnx_trt.py`.
2. Build FP16 TensorRT engine:
   ```bash
   bash scripts/build_trt_engine_orin.sh protrav_ef_elev_256x640.onnx protrav_ef_elev_fp16.engine
   ```
3. Verify §3.7 FP32 vs TRT FP16 numerical parity (`|Δμ|_p99 <= 0.10 cm`, `|Δσ|_p99 <= 0.10 cm`, `ΔMAE <= 0.01 cm`, cost agreement `>= 99.5%`).

## 3. Launch Navigation (`move_base` + `TEB`)
```bash
roslaunch protrav_ros protrav_nav.launch mode:=copula_cvar num_samples:=16
```
For **E16 field A/B trials** (curb, speed bump, grass; `>= 10` runs/terrain/method), switch `mode` between:
- `det` (Deterministic EF-Elev baseline)
- `copula_ucb` (Copula + `UCB_1.0`)
- `copula_cvar` (ProTrav main: Copula + `CVaR_0.125`)

## 4. Field Speed Calibration Protocol (§3.8, 15 min)
1. Measure `/protrav/diagnostics` frequency `f_Hz` and total latency `t_lat` on Orin Nano (`M=16` vs `M=32`).
2. Run 2 m straight emergency-stop tests on grass/gravel at `0.45 / 0.60 / 0.80 m/s`; verify stopping distance `d_stop` and blind-zone odom drift `< 5 cm`.
3. Verify Laplacian sharpness across 20 images/speed and lock max safe speed satisfying `v / f_Hz <= 0.10 m` (default `0.45-0.60 m/s`).
