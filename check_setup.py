# A small synthetic check of the CUDA environment and model.
import argparse
import importlib.metadata
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "evaluation"))

import numpy as np
import torch
from model import BandVAE
from runtime import deterministic, device_for
from settings import defaults
from spangy_cudss import CuDSS
from training import Objective


def main():
    parser = argparse.ArgumentParser(
        description="Check CUDA, model outputs and gradients with synthetic data.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--modes", type=int, default=2200, help="Integer mode count, at least 4.")
    parser.add_argument("--cudss-library", type=Path)
    args = parser.parse_args()
    for package in ("numpy", "scipy", "torch", "matplotlib", "nibabel", "threadpoolctl"):
        print(f"{package}: {importlib.metadata.version(package)}")
    device = device_for(args.device)
    print("GPU:", torch.cuda.get_device_name(device))
    deterministic(2032)
    CuDSS(args.cudss_library)
    config = defaults(args.modes)
    model = BandVAE(config["architecture"]).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if args.modes == 2200 and parameters != 36551124:
        raise RuntimeError(f"Unexpected default model size: {parameters}")
    print("Trainable parameters:", parameters)
    print("Eigenmodes:", args.modes)
    inputs = torch.randn(2, args.modes, 3, device=device)
    prediction, kl, latent = model(inputs)
    with torch.no_grad():
        deterministic_prediction, _, _ = model(inputs, sample=False)
    if prediction.shape != inputs.shape or latent.shape != (2, 240):
        raise RuntimeError("Unexpected model output shapes.")
    if not torch.isfinite(deterministic_prediction).all():
        raise RuntimeError("Nonfinite deterministic reconstruction.")
    # A synthetic tetrahedron is enough to exercise the area loss.
    mesh = SimpleNamespace(
        phi=torch.randn(4, args.modes, device=device),
        faces=torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], device=device),
    )
    scaler = dict(mean=np.zeros((args.modes, 3), dtype="f4"), scale=np.ones((args.modes, 3), dtype="f4"))
    objective = Objective(config, mesh, scaler)
    losses = objective.training_terms(prediction, inputs, kl, torch.arange(4, device=device))
    if not torch.isfinite(losses).all():
        raise RuntimeError("Nonfinite synthetic loss.")
    losses[0].backward()
    if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
        raise RuntimeError("Missing or nonfinite gradients.")
    print("PASS: model sampling, deterministic forward pass, three-term loss, gradients and cuDSS loading.")
    print("Synthetic setup check only; no thesis results or output files were produced.")


if __name__ == "__main__":
    main()
