# Fit coefficient means and scales using training subjects only.

import numpy as np
from settings import check, report_bands, valid_modes


def validate_arrays(mean, scale):
    check(
        mean.ndim == 2
        and mean.shape == scale.shape
        and valid_modes(mean.shape[0])
        and mean.shape[1] == 3
        and mean.dtype == scale.dtype == np.dtype("float32")
        and np.isfinite(mean).all()
        and np.isfinite(scale).all()
        and (scale > 0).all(),
        "Expected finite float32 per-mode XYZ means and positive training scales.",
    )


def fit_training_normalization(training):
    training = np.asarray(training, dtype=np.float64)
    check(
        training.ndim == 3
        and valid_modes(training.shape[1])
        and training.shape[2] == 3
        and len(training) >= 2
        and np.isfinite(training).all(),
        "Normalization needs finite training subjects [N,modes,3].",
    )
    mean = training.mean(0)
    variance = ((training - mean) ** 2).mean(0)
    global_variance = float(variance.mean())
    check(np.isfinite(global_variance) and global_variance > 0, "No finite training variation.")
    scale = np.empty_like(mean)
    for lo, hi in report_bands(training.shape[1]):
        band_variance = float(variance[lo:hi].mean())
        # Blend with the range variance and floor small scales before dividing by them.
        scale[lo:hi] = np.sqrt(
            np.maximum(
                0.9 * variance[lo:hi] + 0.1 * band_variance,
                max(0.01 * band_variance, 1e-12 * global_variance),
            )
        )
    mean, scale = mean.astype("f4"), scale.astype("f4")
    validate_arrays(mean, scale)
    return mean, scale
