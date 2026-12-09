# Cortical surface generation and evaluation

This workflow converts left-white GIFTI surfaces to corresponding OBJ meshes,
builds a shared eigenbasis, trains a CNN VAE, fits a Gaussian mixture, generates
meshes and evaluates them.

The example commands use **2,200 eigenmodes**, **seed 2032**, **220 training
epochs** and **100 generated meshes**. The split is created automatically.
With ten input subjects, it contains six training, two validation and two
test subjects. To reproduce the recorded full-cohort result, see
[Reproduce the recorded 2,200-mode baseline](#reproduce-the-recorded-2200-mode-baseline).

## 1. Prepare the software and inputs

- Install [Miniconda or Anaconda](https://www.anaconda.com/docs/getting-started/installation).
- Use 64-bit Windows, an NVIDIA GPU and a driver compatible with CUDA 13.2.
  Checks used a 16 GB GPU and about 32 GB system RAM; minimum requirements
  have not been established.
- Download and extract [Connectome Workbench](https://www.humanconnectome.org/software/get-connectome-workbench).
  Version 2.2.1 was tested. Keep its DLLs beside `wb_command.exe`.
- Choose a project folder. Put this package in its `code` folder and the
  HCP T1w left-white MSMAll 32k surfaces in `input_surfaces`, with one numeric
  folder per subject:

```text
cortical_project\code\README.md
cortical_project\code\run_pipeline.py
cortical_project\input_surfaces\100206\100206.L.white_MSMAll.32k_fs_LR.surf.gii
cortical_project\input_surfaces\100307\100307.L.white_MSMAll.32k_fs_LR.surf.gii
```

Use the same surface type and registration for every subject. Training needs
at least eight distinct subjects. Subject data must be obtained separately;
the public example described below is not an HCP training subject.

Open **Miniconda Prompt or Anaconda Prompt**. These commands use Windows
Command Prompt syntax, not PowerShell. Keep the same window open, run the
blocks in order, and stop if a command reports an error. A final `^` continues
onto the next line; do not put spaces after it.

## 2. Set the paths and mode count

Replace `C:\path\to\cortical_project` with your project folder and set
`CORTICAL_WB` to your Workbench executable. The other paths are built from
the project folder shown above.

```bat
set "CORTICAL_ROOT=C:\path\to\cortical_project"
set "CORTICAL_CODE=%CORTICAL_ROOT%\code"
set "CORTICAL_GIFTI=%CORTICAL_ROOT%\input_surfaces"
set "CORTICAL_ENV=%CORTICAL_ROOT%\env"
set "CORTICAL_WB=C:\path\to\workbench\bin_windows64\wb_command.exe"
set "CORTICAL_TEMPLATES=%CORTICAL_ROOT%\templates"
set "CORTICAL_RESULTS=%CORTICAL_ROOT%\results\run_2200_01"
set "CORTICAL_MODES=2200"
cd /d "%CORTICAL_CODE%"
```

Choose an unused results folder for each new run. The scripts create `ico6`,
`common_basis` and `experiment` inside it; those three folders must not
already exist. Keep results outside the code and raw-input folders.

**Modes can be any valid integer count**, not just 1,000 or 2,200. For the
complete workflow, use at least **4** and fewer than the mesh's vertex count.
The converted ico6 meshes have 40,962 vertices. Memory limits and eigensolver
convergence still apply. Change `CORTICAL_MODES` before starting a new run.

## 3. Install and check the environment

The first command creates the environment only if it is absent. The remaining
commands also work with the existing environment.

```bat
if not exist "%CORTICAL_ENV%\python.exe" conda env create --prefix "%CORTICAL_ENV%" --file "%CORTICAL_CODE%\environment.yml"
conda activate "%CORTICAL_ENV%"
set "PYTHONNOUSERSITE=1"
set "CUDSS_LIBRARY="
python -m pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r "%CORTICAL_CODE%\requirements.txt"
python --version
python -m pip check
"%CORTICAL_WB%" -version
python -B check_setup.py --modes %CORTICAL_MODES%
```

Continue when Python reports **3.12.0**, `pip check` finds no broken
requirements, Workbench prints its version and the setup check reports **PASS**.
The setup check uses synthetic data, including model gradients.

## 4. Download the two resampling spheres

These are the fixed HCP template spheres needed for GIFTI conversion. They
can be reused on later runs.

```bat
if not exist "%CORTICAL_TEMPLATES%" mkdir "%CORTICAL_TEMPLATES%"

curl.exe --fail --location --retry 3 ^
  "https://raw.githubusercontent.com/Washington-University/HCPpipelines/ec7295569797d08deae36df1821bb07e40c65cea/global/templates/standard_mesh_atlases/resample_fsaverage/fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii" ^
  --output "%CORTICAL_TEMPLATES%\fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii"

curl.exe --fail --location --retry 3 ^
  "https://raw.githubusercontent.com/Washington-University/HCPpipelines/ec7295569797d08deae36df1821bb07e40c65cea/global/templates/standard_mesh_atlases/resample_fsaverage/fsaverage6_std_sphere.L.41k_fsavg_L.surf.gii" ^
  --output "%CORTICAL_TEMPLATES%\fsaverage6_std_sphere.L.41k_fsavg_L.surf.gii"
```

Wait for both downloads to finish without errors.

## 5. Convert the GIFTI surfaces to ico6 OBJ meshes

```bat
python -B -u preprocessing\gii_to_obj.py ^
  --input-root "%CORTICAL_GIFTI%" ^
  --output-root "%CORTICAL_RESULTS%\ico6" ^
  --workbench "%CORTICAL_WB%" ^
  --template-dir "%CORTICAL_TEMPLATES%"
```

This processes all numeric subject folders. Each output mesh has 40,962
vertices and 81,920 triangles. Wait for the completion message before
continuing; the number of pairs should match the number of input subjects.

## 6. Compute the shared basis and reconstruct the meshes

```bat
python -B -u preprocessing\cortical_common.py ^
  --input-root "%CORTICAL_RESULTS%\ico6" ^
  --output-root "%CORTICAL_RESULTS%\common_basis" ^
  --reference "100206\100206.L.white_MSMAll.ico6.obj" ^
  --modes %CORTICAL_MODES%
```

The command above uses 2,200 modes with the settings in step 2. It solves the
eigenproblem once on subject 100206, then uses that basis for every subject.
If using another cohort, select a reference subject present in that cohort.
The automatic split keeps the reference in training.

Wait for the common-reference reconstruction completion message. Recomputing
a basis can introduce numerical differences from an earlier saved run.

## 7. Train, generate and evaluate with seed 2032

```bat
python -B -u run_pipeline.py ^
  --obj-source "%CORTICAL_RESULTS%\common_basis" ^
  --run-dir "%CORTICAL_RESULTS%\experiment" ^
  --seed 2032 ^
  --mesh-seed 74629
```

No split file is needed beforehand. `--seed 2032` controls the automatic
subject split and model training. The split and seed are saved in
`experiment\prepared_data\splits.json`. With ten subjects the split is 6/2/2;
larger cohorts reserve about 10% each for validation and test, with at least
two in each group. Automatic splitting does not group relatives.

Training reads the mode count from the basis. This command prepares the data,
fits normalization on training subjects, trains for 220 epochs, fits the GMM
and calibration, generates 100 meshes, and evaluates them against the test
subjects. Generation uses the final epoch, seed 74629 and temperature 0.85.

The run is finished when it prints:

```text
Complete. Read ...\experiment\heldout_test\summary.csv
```

## Results

All paths below are inside `CORTICAL_RESULTS`.

| Location | Contents |
| --- | --- |
| `ico6\` | Resampled GIFTI and OBJ files |
| `common_basis\` | Shared basis, reconstructed meshes, coefficients and reconstruction errors |
| `experiment\prepared_data\splits.json` | Subject assignments and seed for an automatic split |
| `experiment\training\` | Checkpoints, normalization, GMM and calibration |
| `experiment\training\vae\history.csv` | Training and validation history |
| `experiment\meshes_100\` | Generated OBJ meshes and latent codes |
| `experiment\heldout_test\summary.csv` | Evaluation summary |
| `experiment\heldout_test\evaluation_dashboard.png` | SPANGY and coefficient-spread plots |

Evaluation also saves the detailed CSV reports and figures as PNG images.
A `complete` status means measurements finished; `milestones.csv` records
which study-defined criteria passed. There is no automatic resume. After an
interruption, choose a new output folder for the failed stage. Completed
preprocessing can be reused for a new training run.

## Using another mode count or a fixed split

For another mode count, change `CORTICAL_MODES` in step 2 and select a new
results folder. Training adjusts pooling lengths and coefficient ranges to
the basis. All retained coefficients are included in normalization and loss.
The final training range extends to the selected count.

Calibration and spread reporting use the retained portions of the original
601-1000, 1001-1600 and 1601-2200 ranges. Higher modes take part in training
and reconstruction but receive no empirical calibration adjustment. At 600
modes or fewer, the spread CSV has only its header and the plot states that
no modes above 600 are retained. All seven mesh-based SPANGY bands are still
measured. Calibration factors have not been retuned for other mode counts.

The 2,200-mode example uses pooling lengths `1650,1200,893`, seven loss ranges
and 13 evaluation criteria. For comparison, 1,000 modes use `750,545,406`,
five loss ranges and 11 criteria. Different mode counts require newly trained
models and are different experiments from the recorded baseline.

To use an existing split, add this option to the training command in step 7:

```bat
--splits-json "C:\path\to\splits.json"
```

The supplied file must cover the input subjects exactly once and place the
reference subject in training. Its assignments are preserved even when
`--seed` changes. Without this option, the bundled full-cohort split is not
used automatically.

## Reproduce the recorded 2,200-mode baseline

To reproduce the recorded result, use the original 1,063 common-reference
OBJ meshes, their original saved 2,200-mode basis in `_reference`, and the
bundled 851/106/106 split. Keep the original settings and pinned environment.
Step 7 creates a new split automatically; it does not select the original
assignments. After software setup, replace the input placeholder below with
the original saved-input folder and choose a new output directory:

```bat
python -B -u run_pipeline.py ^
  --obj-source "C:\path\to\saved_2200_mode_meshes" ^
  --run-dir "%CORTICAL_ROOT%\results\baseline_2200_01" ^
  --splits-json "%CORTICAL_CODE%\data\splits.json" ^
  --seed 2032 ^
  --mesh-seed 74629
```

This route skips raw conversion and eigensolving. In the earlier fresh Conda
verification, these saved inputs reproduced all 220 training-history rows
and 100 generated OBJ files exactly; 65 compared evaluation columns agreed
within relative and absolute tolerance 1e-10.

Using 2,200 modes and seed 2032 alone does not guarantee the original result.
A recomputed basis, a different split or a smaller cohort can change the
numbers. The ten-subject example and public sample do not reproduce the
original full-cohort result. Different hardware or software can also affect
numerical agreement.

The mode-count updates passed component checks, but the current revision
has not had another full 220-epoch reproduction run. The full-run comparison
above applies to the earlier verified revision. See
[VERIFICATION.md](VERIFICATION.md) for those recorded checks.

## Sample file for running the code

[examples/public_surface](examples/public_surface/README.md) contains an
unmodified left-white GIFTI surface from TemplateFlow's **dhcpSym** atlas,
cohort 42, at **32k density**: 32,492 vertices and 64,980 triangles.

Use this file to run GIFTI-to-OBJ conversion and eigenmode decomposition:

```bat
python -B -u run_public_sample.py ^
  --out "%CORTICAL_ROOT%\results\public_sample_01" ^
  --modes 2200
```

The sample command uses the same eigensolver as the cohort workflow and
keeps the original 32k vertices. It saves `original.obj`, `reconstructed.obj`,
`reference.npz`, `coefficients.npz` and `summary.csv` in the selected folder.
Use a new output folder for each run.

This is a neonatal template whose registration differs from adult HCP
`32k_fs_LR MSMAll`. The sample command therefore uses its own geometry without
the HCP resampling step. Full model training requires at least eight distinct,
corresponding subjects; this single-file example covers preprocessing.

The sample is distributed under **CC BY 4.0**. Attribution, source links and
the license are included beside it and in [CREDITS.md](CREDITS.md).
To download the same sample again:

```bat
if not exist "examples\public_surface" mkdir "examples\public_surface"
curl.exe --fail --location --retry 3 ^
  "https://templateflow.s3.amazonaws.com/tpl-dhcpSym/cohort-42/tpl-dhcpSym_cohort-42_hemi-L_den-32k_white.surf.gii" ^
  --output "examples\public_surface\tpl-dhcpSym_cohort-42_hemi-L_den-32k_white.surf.gii"
```

See [METHODS.md](METHODS.md) for calculations and [CREDITS.md](CREDITS.md)
for scientific and software references. Each script also accepts `--help`.
