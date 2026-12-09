# Run the cortical mesh workflow from prepared OBJ inputs through evaluation.

import argparse
import gc
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "runner"))

import numpy as np
import torch
import data as io
from settings import add_config_arguments, configuration, check
from runtime import deterministic, device_for
from prepare_data import prepare, load_training_data, reference_modes
from geometry import MeshReference
from training import train, load_selected
from latent_mixture import fitted_prior
from generation import calibrate, export


def main():
    parser = argparse.ArgumentParser(
        description="Prepare data, train the model, generate meshes and evaluate them.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--obj-source",
        type=Path,
        required=True,
        help="Common-reference OBJ folder, including _reference.",
    )
    parser.add_argument(
        "--splits-json", type=Path,
        help="Optional fixed split; otherwise create a subject split using --seed.",
    )
    parser.add_argument(
        "--reference", type=Path, help="Reference NPZ; normally detected in OBJ source/_reference."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="New output folder outside the code and input folders.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--cudss-library",
        type=Path,
        help="Optional path to cudss64_0.dll; also supports CUDSS_LIBRARY.",
    )
    parser.add_argument("--mesh-count", type=int, default=100)
    parser.add_argument("--mesh-seed", type=int, default=74629)
    parser.add_argument("--temperature", type=float, choices=(0.85,), default=0.85)
    parser.add_argument(
        "--prepare-only", action="store_true", help="Prepare data only, for a separate evaluation."
    )
    add_config_arguments(parser)
    args = parser.parse_args()
    modes = reference_modes(args.obj_source, args.reference)
    cfg = configuration(args, modes=modes)
    epochs = cfg["training"]["epochs"]
    if not hasattr(args, "training__periodic_epochs"):
        cfg["training"]["periodic_epochs"] = sorted(
            {epoch for epoch in (120, 160, 190, epochs) if epoch <= epochs}
        )
    check(
        epochs in cfg["training"]["periodic_epochs"],
        "Include the final epoch in --periodic-epochs.",
    )
    check(
        args.mesh_count >= 2 and args.mesh_seed >= 0,
        "Use at least two meshes and a nonnegative mesh seed.",
    )
    source, root = args.obj_source.resolve(), args.run_dir.resolve()
    check(source.is_dir(), f"OBJ source not found: {source}")
    if args.splits_json is not None:
        check(args.splits_json.is_file(), f"Split file not found: {args.splits_json}")
    check(
        not root.exists(),
        f"Output already exists: {root}. There is no resume; choose a new --run-dir.",
    )
    for protected in (source, PROJECT):
        check(
            root != protected and root not in protected.parents and protected not in root.parents,
            "Keep the output folder separate from the input and program folders.",
        )
    device = device_for(args.device)
    print(
        f"Reference basis: {modes} modes; pooling lengths: {cfg['architecture']['pooled_lengths']}",
        flush=True,
    )
    deterministic(2032)
    # Check cuDSS before spending time on training.
    if not args.prepare_only:
        sys.path.insert(0, str(PROJECT / "evaluation"))
        from spangy_cudss import CuDSS

        CuDSS(args.cudss_library)
    root.mkdir(parents=True)
    io.save_settings(root / "experiment_settings.csv", cfg)
    prepared = root / "prepared_data"
    print("Stage 1: project subject OBJs onto the saved reference basis", flush=True)
    prepare(
        source, prepared, args.splits_json, device, args.reference,
        seed=cfg["training"]["seed"],
    )
    if args.prepare_only:
        print(f"Preparation complete: {prepared}", flush=True)
        return
    gc.collect()
    torch.cuda.empty_cache()
    training = root / "training"
    training.mkdir()
    data = load_training_data(prepared, training, device)
    mesh = MeshReference(prepared / "reference.npz", device)
    print("Stage 2: train the CNN variational autoencoder", flush=True)
    train(training, data, cfg, mesh)
    deterministic(cfg["training"]["seed"])
    # Use the final epoch here, even if an earlier checkpoint scored better.
    model = load_selected(training, cfg, device, epochs)
    print("Stage 3: fit the GMM and calibrate coefficient adjustments", flush=True)
    mixture = fitted_prior(model, data, cfg)
    calibration = calibrate(model, data, cfg, mixture, args.temperature)
    io.save_pt(
        training / "gmm.pt",
        {
            name: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for name, value in mixture.items()
        },
    )
    io.save_npz(
        training / "calibration.npz",
        **{name: calibration[name].cpu().numpy() for name in ("center", "shift", "gain")},
    )
    io.save_csv(
        training / "calibration.csv",
        [dict(band=band, **values) for band, values in calibration["high_spread"].items()],
    )
    shutil.copy2(prepared / "reference.npz", training / "reference.npz")
    print("Stage 4: generate every requested mesh", flush=True)
    meshes = root / ("meshes_100" if args.mesh_count == 100 else "meshes")
    export(
        meshes,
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
    # Free the training tensors before the evaluator takes over the GPU.
    del model, mesh, data, mixture, calibration
    gc.collect()
    torch.cuda.empty_cache()
    print("Stage 5: evaluate against the test subjects only", flush=True)
    command = [
        sys.executable,
        "-B",
        "-u",
        str(PROJECT / "evaluation" / "evaluate.py"),
        "--mesh-dir",
        str(meshes),
        "--test-source",
        str(prepared),
        "--out",
        str(root / "heldout_test"),
        "--device",
        args.device,
    ]
    if args.cudss_library:
        command += ["--cudss-library", str(args.cudss_library)]
    subprocess.run(command, check=True)
    print(f"Complete. Read {root / 'heldout_test' / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
