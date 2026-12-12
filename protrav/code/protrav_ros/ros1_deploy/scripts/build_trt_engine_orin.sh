#!/usr/bin/env bash
set -euo pipefail

# Run on Jetson Orin Nano 8GB (ROS1 Noetic + TensorRT 8.5+) inside the unpacked phase3_orin_bundle dir.
# Step 1: Export opset 16 ONNX from the TorchScript / checkpoint in a clean Python env with `onnx` installed:
#   python3 export_onnx_trt.py --ckpt runs/e6_ef_elev_s307/checkpoints/best.ckpt --export-onnx
# Step 2: Build pure TensorRT FP16 engine while keeping FP32 precision on grid_sample/softmax/moments:

ONNX_PATH="${1:-protrav_ef_elev_256x640.onnx}"
ENGINE_PATH="${2:-protrav_ef_elev_fp16.engine}"

trtexec \
  --onnx="${ONNX_PATH}" \
  --saveEngine="${ENGINE_PATH}" \
  --fp16 \
  --precisionConstraints=obey \
  --layerPrecisions="*:fp16" \
  --memPoolSize=workspace:1024M \
  --inputIOFormats=fp32:chw \
  --outputIOFormats=fp32:chw \
  --verbose

echo "Built TensorRT engine: ${ENGINE_PATH}"
