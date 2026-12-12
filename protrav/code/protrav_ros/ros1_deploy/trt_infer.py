"""Pure TensorRT 8.5+ FP16 inference backend for Jetson Orin Nano 8GB (zero PyTorch onboard)."""
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


def crop_and_normalize_bgr(
    bgr_480x640: np.ndarray,
    crop_v_min: int = 224,
) -> np.ndarray:
    """Crop raw 480x640 BGR camera frame -> [1, 3, 256, 640] float32 NCHW RGB in [-1, 1]."""
    img = np.asarray(bgr_480x640)
    if img.shape[0] > 256:
        img = img[int(crop_v_min) : int(crop_v_min) + 256, :640]
    rgb = img[:, :, ::-1].astype(np.float32)  # BGR -> RGB
    nchw = np.transpose(rgb, (2, 0, 1))[None, ...] / 127.5 - 1.0
    return np.ascontiguousarray(nchw, dtype=np.float32)


class TensorRTProTravEngine:
    """Pure TensorRT 8.5+ FP16 engine runner (requires `tensorrt` + `pycuda` on Orin Nano)."""

    def __init__(self, engine_path: str):
        import pycuda.autoinit  # noqa: F401,E402
        import pycuda.driver as cuda  # noqa: E402
        import tensorrt as trt  # noqa: E402

        self.cuda = cuda
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, 'rb') as f, trt.Runtime(self.logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.bindings = []
        self.host_outputs = {}
        self.dev_buffers = {}
        self.input_name = None

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = int(np.prod(shape)) * np.dtype(dtype).itemsize
            dev = cuda.mem_alloc(size)
            self.dev_buffers[name] = dev
            self.context.set_tensor_address(name, int(dev))
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_name = name
                self.input_shape = shape
                self.input_dtype = dtype
            else:
                self.host_outputs[name] = cuda.pagelocked_empty(shape, dtype=dtype)

    def infer(self, img_nchw: np.ndarray) -> Dict[str, np.ndarray]:
        x = np.ascontiguousarray(img_nchw, dtype=self.input_dtype)
        self.cuda.memcpy_htod_async(self.dev_buffers[self.input_name], x, self.stream)
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        for name, host_arr in self.host_outputs.items():
            self.cuda.memcpy_dtoh_async(host_arr, self.dev_buffers[name], self.stream)
        self.stream.synchronize()

        # Map output tuple order (logits, mu, sigma, p_ovf, p_tail15) cleanly by tensor name or shape
        out = {k: np.asarray(v[0], dtype=np.float32) for k, v in self.host_outputs.items()}
        if 'logits' in out:
            return out
        # Fallback positional mapping if engine uses default ONNX output names
        ordered = [np.asarray(v[0], dtype=np.float32) for v in self.host_outputs.values()]
        keys = ['logits', 'mu', 'sigma', 'p_ovf', 'p_tail15']
        return {keys[i]: ordered[i] for i in range(min(len(keys), len(ordered)))}


class MockTorchScriptBackend:
    """Offline A100/CI inference backend using exported TorchScript (`protrav_ef_elev_256x640_ts.pt`)."""

    def __init__(self, ts_path: str, device: str = 'cpu'):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.model = torch.jit.load(ts_path, map_location=self.device).eval()

    def infer(self, img_nchw: np.ndarray) -> Dict[str, np.ndarray]:
        t = self.torch
        with t.inference_mode():
            x = t.tensor(np.ascontiguousarray(img_nchw), dtype=t.float32, device=self.device)
            logits, mu, sigma, p_ovf, p_tail15 = self.model(x)
        return {
            'logits': logits[0].detach().cpu().tolist() if False else np.array(logits[0].detach().cpu().tolist(), dtype=np.float32),
            'mu': np.array(mu[0].detach().cpu().tolist(), dtype=np.float32),
            'sigma': np.array(sigma[0].detach().cpu().tolist(), dtype=np.float32),
            'p_ovf': np.array(p_ovf[0].detach().cpu().tolist(), dtype=np.float32),
            'p_tail15': np.array(p_tail15[0].detach().cpu().tolist(), dtype=np.float32),
        }
