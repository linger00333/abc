"""Safe NumPy <-> PyTorch conversion helpers immune to mixed NumPy C-API installations."""
import numpy as np
import torch


_NP_TO_TORCH = {
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float64,
    np.dtype(np.float16): torch.float16,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int16): torch.int16,
    np.dtype(np.int8): torch.int8,
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.bool_): torch.bool,
}


def to_torch(arr: np.ndarray, dtype=None) -> torch.Tensor:
    """Convert numpy.ndarray to owned torch.Tensor via buffer protocol."""
    ac = np.ascontiguousarray(arr)
    t_dtype = _NP_TO_TORCH[ac.dtype]
    if ac.size == 0:
        out = torch.empty(ac.shape, dtype=t_dtype)
    else:
        out = torch.frombuffer(bytearray(ac.tobytes()), dtype=t_dtype).reshape(ac.shape)
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """Convert torch.Tensor to owned standard numpy.ndarray via memoryview."""
    t = tensor.detach().cpu().contiguous()
    if t.numel() == 0:
        return np.empty(tuple(t.shape), dtype=np.float32)
    return np.array(memoryview(t.numpy()), copy=True)
