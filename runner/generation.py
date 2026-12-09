# Decode latent samples, calibrate coefficients and export meshes.

import numpy as np
import torch
import data as io
from geometry import write_obj
from latent_mixture import draw_latents, unstandardize
from runtime import batches
from settings import check

# These ranges use inclusive, one-based mode numbers.
HIGH_SPREAD = ((601, 1000, 0.935), (1001, 1600, 0.900), (1601, 2200, 0.890))
MEAN_GAINS = ((601, 1000, 1.24), (1001, 2200, 1.28))
MODE_GAINS = ((2, 5, 1.08), (6, 18, 0.65), (19, 70, 0.74), (301, 600, 1.12))


def decode(model, z, data, cfg):
    # Undo normalization before applying the physical coefficient adjustments.
    return torch.cat(
        [
            unstandardize(model.decode(part), data)
            for part in batches(z, cfg["training"]["batch_size"])
        ]
    )


@torch.inference_mode()
def calibrate(model, data, cfg, mixture, temperature):
    # Use pilot draws and training statistics to set the saved shifts and gains.
    synthetic = decode(model, draw_latents(mixture, 512, 73253, temperature), data, cfg)
    training = torch.as_tensor(data["raw"][data["indices"]["train"]], device=synthetic.device)
    center = synthetic.mean(0)
    modes = center.shape[0]
    shift = torch.zeros_like(center)
    detail = slice(600, min(modes, 2200))
    shift[detail] += (1.33 - 1) * (center[detail] + shift[detail])
    for lo, hi, gain in MEAN_GAINS:
        hi = min(hi, modes)
        if lo > hi:
            continue
        band = slice(lo - 1, hi)
        shift[band] += (gain - 1) * (center[band] + shift[band])
    gain = torch.ones((modes, 1), dtype=synthetic.dtype, device=synthetic.device)
    gain[:600] = 0.4
    spread = {}
    for lo, hi, target in HIGH_SPREAD:
        hi = min(hi, modes)
        if lo > hi:
            continue
        band = slice(lo - 1, hi)
        training_sd = training[:, band].var(0, unbiased=True).mean().sqrt()
        pilot_sd = synthetic[:, band].var(0, unbiased=True).mean().sqrt()
        ratio = float(pilot_sd / training_sd)
        # Limit the correction when the pilot estimate is noisy.
        scale = min(1.55, max(0.8, target / ratio))
        gain[band] = scale
        spread[f"{lo}-{hi}"] = dict(uncorrected_ratio=ratio, gain=scale)

    return dict(center=center, shift=shift, gain=gain, high_spread=spread)


@torch.inference_mode()
def export(out, model, mesh, data, cfg, mixture, count, seed, temperature, calibration):
    # Export every draw after calibration; no meshes are filtered by their scores.
    center, shift, gain = (calibration[name] for name in ("center", "shift", "gain"))
    modes = model.modes
    check(
        mesh.phi.shape[1] == modes
        and data["mean"].shape == data["scale"].shape == (modes, 3)
        and center.shape == shift.shape == (modes, 3)
        and gain.shape == (modes, 1),
        "Model, reference basis, normalization and calibration mode counts must agree.",
    )
    z = draw_latents(mixture, count, seed, temperature)
    coefficients = center + shift + gain * (decode(model, z, data, cfg) - center)
    for lo, hi, multiplier in MODE_GAINS:
        coefficients[:, lo - 1 : hi] *= multiplier
    check(bool(torch.isfinite(coefficients).all()), "Nonfinite generated coefficients.")
    out.mkdir(parents=True, exist_ok=False)
    faces = mesh.faces.cpu().numpy()
    for index in range(count):
        write_obj(
            out / f"mesh_{index:04d}.obj", mesh.vertices(coefficients[index]).cpu().numpy(), faces
        )
        if (index + 1) % 25 == 0 or index + 1 == count:
            print(f"Wrote {index + 1}/{count} meshes", flush=True)
    io.save_npz(out / "latent_codes.npz", draw=np.arange(count), z=z.cpu().numpy())
    io.save_csv(
        out / "generation_settings.csv",
        [
            dict(
                mesh_count=count,
                mesh_seed=seed,
                temperature=temperature,
                training_subjects=mixture["n_train"],
                calibration_seed=73253,
                calibration_draws=512,
                coarse_deviation_gain=0.4,
                high_detail_mean_gain=1.33,
                size_scale=1.0,
            )
        ],
    )
    print(f"All {count} draws are in {out}", flush=True)
