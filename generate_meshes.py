# Generate another mesh cohort using a saved training folder.

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "runner"))
import numpy as np
import torch
import data as io
from settings import check
from runtime import deterministic, device_for
from training import load_selected
from geometry import MeshReference
from generation import export


def main():
    parser = argparse.ArgumentParser(
        description="Generate meshes from a completed training folder.",
        allow_abbrev=False,
    )
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epoch", type=int, default=220)
    parser.add_argument("--mesh-count", type=int, default=100)
    parser.add_argument("--mesh-seed", type=int, default=74629)
    parser.add_argument("--temperature", type=float, choices=(0.85,), default=0.85)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    training, out = args.training_dir.resolve(), args.out.resolve()
    check(not out.exists(), "Choose a new mesh output folder.")
    check(
        out != training and training not in out.parents and out not in training.parents,
        "Keep generated meshes separate from the saved training folder.",
    )
    check(args.mesh_count > 0 and args.mesh_seed >= 0, "Invalid mesh count or mesh seed.")
    checkpoint = io.load_pt(training / "vae" / f"epoch_{args.epoch:03d}.pt")
    check("settings" in checkpoint,
          "Use a training folder produced by this repository. Older checkpoints need their original runner.")
    cfg = checkpoint["settings"]
    check(
        args.epoch == cfg["training"]["epochs"],
        "GMM and calibration belong to the final training epoch.",
    )
    device = device_for(args.device)
    deterministic(cfg["training"]["seed"])
    model = load_selected(training, cfg, device, args.epoch)
    mesh = MeshReference(training / "reference.npz", device)
    with np.load(training / "normalization.npz", allow_pickle=False) as archive:
        data = {name: archive[name] for name in ("mean", "scale")}
    mixture = io.load_pt(training / "gmm.pt")
    for name in ("weights", "means", "factors"):
        mixture[name] = mixture[name].to(device)
    with np.load(training / "calibration.npz", allow_pickle=False) as archive:
        calibration = {
            name: torch.as_tensor(archive[name], device=device)
            for name in ("center", "shift", "gain")
        }
    export(
        out,
        model,
        mesh,
        data,
        cfg,
        mixture,
        args.mesh_count,
        args.mesh_seed,
        args.temperature,
        calibration,
    )


if __name__ == "__main__":
    main()
