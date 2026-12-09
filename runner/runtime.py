# CUDA selection, random generators and small training helpers.

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch


def device_for(name):
    device = torch.device(name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This CNN requires CUDA-enabled PyTorch and a CUDA device.")
    index = torch.cuda.current_device() if device.index is None else device.index
    torch.cuda.set_device(index)
    return torch.device("cuda", index)


def deterministic(seed):
    # Seed the CUDA work and use deterministic algorithms with TF32 disabled.
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.preferred_linalg_library("cusolver")


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def batches(indices, size):
    for start in range(0, len(indices), size):
        yield indices[start : start + size]


def cpu_state(model):
    # Clone the state so later updates cannot alter the checkpoint tensors.
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def ensure_finite(value, label):
    if not torch.isfinite(value).all():
        raise FloatingPointError(label + " is nonfinite.")
