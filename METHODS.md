# Cortical surface method and default settings

This document describes how the code represents surfaces, trains the model,
generates meshes and evaluates them. Installation and commands are in README.md;
the recorded verification runs are in VERIFICATION.md.

The settings below describe the 2,200-mode baseline. The complete workflow
accepts any integer mode count from four up to one fewer than the mesh's
vertex count, subject to memory and eigensolver limits. Pooling lengths scale
with the mode count and remain strictly decreasing. Training ranges retain
their original lower boundaries; the final nonempty range ends at the chosen
count. The existing weight for each retained range is preserved.

Calibration and coefficient-spread reporting use intersections with the
original ranges up to mode 2,200. Higher modes are reconstructed without
empirical calibration adjustments. Counts at or below 600 have no high-mode
spread criteria. All seven mesh-based SPANGY bands are still measured.
These calibration factors have not been retuned for different mode counts.
At 1,000 modes, pooling lengths remain `750,545,406`, with five coefficient
ranges and 11 evaluation criteria. The 2,200-mode defaults are unchanged.

## Data and common representation

The project identifies the input as HCP Young Adult, August 2025 release,
T1w left-white MSMAll 32k surfaces. The cohort has 1,063 subjects, with the
original assignments of 851 training, 106 validation and 106 test subjects.
Training subject 100206 provides the reference geometry.

For a new cohort, omitting `--splits-json` creates a reproducible subject
shuffle using the training seed. Validation and test each receive about
10%, with a minimum of two subjects per group; the rest form training.
The reference subject remains in training. The generated `splits.json`
records the seed and assignments. This automatic split does not group relatives.

The split file records `family_grouped=false`, so relatives are not guaranteed
to be in the same partition. To reproduce the baseline, use the supplied lists; the training
seed does not establish which seed was used to create those lists.

Connectome Workbench uses BARYCENTRIC resampling with the HCP fs_LR-to-fsaverage
bridge sphere and the fsaverage6 target sphere. Each corresponding ico6 surface
has 40,962 vertices and 81,920 triangles. Conversion preserves their order.

The common-reference stage builds a cotangent finite-element stiffness matrix
and a barycentric lumped vertex mass matrix. The shared basis contains the
constant mode and 2,199 nonconstant modes. Projection and reconstruction use
XYZ coordinates `V`, reference basis `Phi_ref` and vertex-area weights `mass_ref`:

```text
C = Phi_ref.T @ (mass_ref[:, None] * V)
V_reconstructed = Phi_ref @ C
```

Coordinates keep their input position, orientation and scale, and every
subject uses the same basis. Anatomical correspondence must already be present:
the code checks topology but does not perform registration. A new reference
basis uses the original symmetric ARPACK shift-invert calculation, with
initial-vector seed 12345, tolerance 1e-8, at most 5,000 iterations and 12 BLAS
threads by default. Orthogonality and residual checks validate the solution.

Use the saved reference basis when reproducing the recorded baseline.
A new eigensolve can change the coefficient coordinates through small
eigenvector differences, especially in nearly repeated eigenspaces.

Training preparation reads the reconstructed OBJs and projects their
coordinates again in float64. It saves the resulting `[1063, 2200, 3]`
coefficient array as float32. Training uses these projections, with no
principal component analysis or input from the per-subject coefficient sidecars.

## Training-only normalization

The training mean `mu` and population variance `variance` are computed in
float64 for each mode and XYZ coordinate. The scale is then stabilized within
each of the seven fixed mode ranges:

```text
band_variance = mean(variance within the range, over modes and XYZ)
global_variance = mean(variance over all modes and XYZ)
scale = sqrt(max(0.9 * variance + 0.1 * band_variance,
                 0.01 * band_variance,
                 1e-12 * global_variance))
X = (C - mu) / scale
```

The maximum is taken element by element. Means and scales are saved as
float32 for reuse in validation and generation. They are fitted only to
training subjects; test subjects and generated samples do not affect them.

## Single-stage CNN VAE

A single encoder and decoder share one 240-dimensional latent vector.
The three pooling levels below are layers within that VAE.

| Encoder step | Output shape per subject |
| --- | --- |
| Normalized XYZ plus a spectral-position channel | 4 x 2200 |
| Convolution, ELU and learned pooling | 16 x 1650 |
| Convolution, ELU and learned pooling | 24 x 1200 |
| Convolution, ELU and learned pooling | 36 x 893 |
| Flatten | 32148 |
| Separate mean and log-variance heads | 240 each |

ELU is the exponential linear unit activation. Log variances are clamped to
[-12, 6]. Sampling uses `z = mean + exp(0.5 * log_variance) * noise`, with
standard normal noise. The decoder expands the latent vector and applies
learned unpooling and convolutions to return `[2200, 3]` normalized coefficients.
The default model contains 36,551,124 trainable parameters.

## Loss, optimization and checkpoint selection

```text
loss = weighted_coefficient_MSE + 0.0004 * KL + 7.5 * triangle_log_area_loss
```

Mean squared error (MSE) is calculated within each coefficient range, then
combined as a weighted average using:

| Modes, inclusive and counted from 1 | Weight |
| --- | ---: |
| 1-20 | 8 |
| 21-100 | 18 |
| 101-300 | 22 |
| 301-600 | 20 |
| 601-1000 | 30 |
| 1001-1600 | 56 |
| 1601-2200 | 76 |

The `--report-weights` option sets these training-loss weights, despite its
name. Mode 1 is the constant mode.

KL is the Kullback-Leibler divergence between the latent Gaussian posterior
and a standard normal distribution. For the triangle loss, coefficients are
first returned to physical units and used to reconstruct corresponding edges.
Smooth L1 compares the logarithms of their cross-product magnitudes, with
transition parameter 0.25. A cross-product magnitude is twice the triangle
area; that factor cancels in the log difference because the stabilizer scales
with it. The target-based validity masks and numerical stabilizers retain
their original definitions.

| Setting | Default |
| --- | --- |
| Training seed | 2032 |
| Epochs | 220 |
| Batch size | 64 |
| Optimizer | AdamW |
| Initial learning rate | 0.00035 |
| Weight decay | 0.0005 |
| Gradient norm clipping | 3 |
| Learning-rate schedule | Cosine, minimum 0.000001 |
| Training faces per batch | 2048 |
| Validation faces | 4096 |
| Validation posterior draws | 1 |
| Periodic checkpoints | 120, 160, 190, 220 |
| Best-checkpoint score | Sampled weighted coefficient MSE + weighted KL |
| Exported checkpoint | Epoch 220 |

Validation records area error, while checkpoint ranking uses coefficient
error and KL. Training includes all three terms in the loss above.
No normal-vector loss is used.

The runtime enables PyTorch deterministic algorithms, disables TF32 and cuDNN
benchmarking, and selects cuSOLVER. OpenMP, MKL and OpenBLAS each default to
two threads unless their environment variables are already set. Subject order
uses NumPy seed `training_seed + epoch`; posterior noise, face sampling and
CUDA keep their separate seed offsets. See `training.py` and `runtime.py`
for the exact sequence.

## GMM and fixed coefficient adjustments

Six posterior samples per training subject produce 5,106 latent observations.
A four-component, full-covariance GMM is fitted in float64 for 150 iterations.
The covariance shrinkage is 0.10, and the relative covariance floor is 0.0001.
Posterior and mixture-initialization seeds are `training_seed + 3000000` and
`training_seed + 3000001`. Generation uses seed 74629 and temperature 0.85;
temperature multiplies deviations within the selected Gaussian component.

After decoding, coefficients are returned to physical units and adjusted
as follows:

- Calibration uses 512 pilot draws with seed 73253 and training-subject
  coefficient statistics.
- Deviations from the pilot mean in modes 1-600 are multiplied by 0.4.
- Spread in modes 601-1000, 1001-1600 and 1601-2200 is adjusted toward
  training-relative ratios 0.935, 0.900 and 0.890. Gains are clipped to 0.8-1.55.
- High-mode means receive the original common factor 1.33, followed by
  factors 1.24 for modes 601-1000 and 1.28 for modes 1001-2200.
- Additional coefficient multipliers are 1.08 for modes 2-5, 0.65 for 6-18,
  0.74 for 19-70, and 1.12 for 301-600.

The reference basis reconstructs the vertices from the adjusted coefficients.
Every draw is exported, with no global size multiplier or filtering by mesh
quality. The training folder stores the normalization, final checkpoint, GMM,
calibration and reference needed for later generation; keep these files together.

## Test-subject evaluation

The default reference cohort is the 106 subjects in the original test list.
Their stored float32 coefficients are reconstructed in float64 at 2,200 modes.
For native signed-mean-curvature SPANGY power, the evaluator uses each mesh's
own geometry. The CUDA implementation retains the original finite-element
spectral projector, 32 Ritz steps and tolerance 3e-7.

Native SPANGY B0-B6 bands are not the fixed coefficient-index ranges used for
the training loss. Band powers are squared spectral curvature coefficients.
Reported percentages divide generated cohort means by test cohort means.
The saved plotting code reports sample standard deviations, not confidence
intervals. High-mode spread is the square root of the mean sample variance
across coefficient features (`ddof=1`), divided by the corresponding reference
value.

The triangle-intersection result counts unique **flagged faces**, not unique
intersection pairs. The 13 study-defined criteria are:

- Surface-area mean: 95-105% of the test mean.
- Maximum degenerate faces: zero.
- Generated meshes above 800 flagged faces: zero.
- Seven native SPANGY mean ratios: each 90-110% of its test mean.
- Three high-mode spread ratios: each 0.85-1.10.

These thresholds were chosen for the study and are not clinical acceptance
standards. Completing the measurements does not imply that the targets were
met: the historical cohort passes 9/13, with surface area and B4-B6 below
their target intervals.

## Output files and repeatability

Each experiment needs a new result directory. The original `splits.json`
is the only JSON file read or copied; reports are CSV or text. Checkpoints
save model parameters and settings, but omit the optimizer state needed to
resume training. Prepared data stay in the result directory for reevaluation.
Input checks reject missing or malformed data before the relevant calculations.

Standalone generation expects the checkpoint settings and arrays written by
this repository, along with the rest of the completed training folder.
Deterministic settings alone do not guarantee bitwise agreement across systems.
`VERIFICATION.md` records what was compared and on which setup.
