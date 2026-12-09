# Verification results

Verification date: **7 December 2026**. General documentation updated on
**8 December 2026**.

The reports replace machine-specific paths with descriptive placeholders.
`{environment}` names the tested Conda environment, `{environment_name}` its
activation name, and `{validation_root}` the workspace used for verification.
The three runs are `{baseline_reproduction}` (the first full comparison),
`{recomputed_basis_run}` (the raw-data experiment) and `{saved_basis_run}` (the
control with saved common-reference inputs). `{code}`, `{gifti_source}`,
`{common_source}`, `{python}` and `{workbench}` stand for the input folders and
executables.

These placeholders explain the reports; they cannot be run as literal paths.
Use the README examples with your own paths. Numerical results, package versions
and measured timings are retained as recorded.

The Conda environment is now named `cortical-surfaces`. Its name changed
after verification; the dependency specification stayed the same.

The first comparison reused the saved common-reference meshes, basis and
subject split. Its training history, generated meshes and measurements were
checked against the saved baseline. The reports call this run
`{baseline_reproduction}`.

## Baseline comparison

| Check | Outcome |
| --- | --- |
| Fresh preparation | All 1,063 OBJ subjects projected; 851/106/106 split preserved |
| Fresh training | All 220 epochs completed |
| Training history | All 26 fields in every one of the 220 rows exactly equal to the original |
| Final model | Every epoch-220 parameter tensor exactly equal |
| Normalization | Training means and scales exactly equal |
| GMM | Mixture weights, means and Cholesky factors exactly equal |
| Calibration | Center, shift and gain arrays exactly equal |
| Latent generation | Saved latent codes exactly equal |
| Mesh generation | All 100 OBJ files byte-identical to the original 100 meshes |
| Standalone regeneration | A second process using only saved training files reproduced all 100 meshes byte for byte |
| Full evaluation | Completed for 106 test subjects and all 100 generated meshes; all 65 compared numeric columns agree within tolerance |
| JSON inventory | Repository: only `data/splits.json`; new experiment: only `prepared_data/splits.json`; standalone generation: none |

This run used the default scientific settings and the original assignments
of 851 training, 106 validation and 106 test subjects. The source dataset,
baseline results and archived code were left intact.

## Evaluation results

Evaluation results were compared with relative tolerance **1e-10** and absolute
tolerance **1e-10**. Across six reports, 65 numeric columns were checked:
38 matched exactly and 27 differed only by small floating-point amounts.
The largest difference in a SPANGY cohort percentage was **1.8602e-11 percentage
points**. Five PNGs and five PDFs were generated, and the dashboard and
relative-band PNG were visually checked.

| Reproduced metric | Result |
| --- | ---: |
| Surface area relative to test mean | 92.84068955% |
| B0 | 95.28572492% |
| B1 | 103.79049362% |
| B2 | 102.87169201% |
| B3 | 104.91249606% |
| B4 | 87.33336680% |
| B5 | 62.95344212% |
| B6 | 72.19159284% |
| Maximum degenerate faces | 0 |
| Flagged faces, mean and sample SD | 341.81 +/- 119.96411037 |
| Maximum flagged faces | 654 |
| Meshes above 800 flagged faces | 0/100 |
| Spread, modes 601-1000 | 0.9309267120 |
| Spread, modes 1001-1600 | 0.8944380737 |
| Spread, modes 1601-2200 | 0.8846431341 |
| Study-defined criteria passed | 9/13 |

## Preprocessing and software checks

- Converted original GIFTI surfaces for subjects **100206 and 100307** using
  Workbench 2.2.1. Both resulting OBJ files were byte-identical to the supplied
  ico6 OBJs.
- Reconstructed both subjects with the original 2,200-mode reference basis.
  Both common-reference OBJs were byte-identical, and their coefficient arrays
  matched exactly, with maximum absolute difference **0**.
- Executed a fresh 12-mode eigensolve on a synthetic 48-vertex surface. Original
  and revised eigenvalues, basis and masses matched exactly. This small check
  is not a cortical experiment or a thesis result.
- Compared executable numerical syntax for **55** functions, classes and
  blocks, including the complete numeric epoch computation. Formatting and
  comments did not change those calculations.
- Executed `check_setup.py`: model sampling, deterministic reconstruction,
  all three loss terms, backpropagation and cuDSS loading passed. The model
  contained **36,551,124** trainable parameters.
- Ran all six command entry points with `--help`, compiled all 22 Python files,
  and checked that missing inputs, wrong split cohorts and nonfinite OBJ
  coordinates fail clearly. The additional check report contains 13 passes, including the optional evaluator check below.
- Executed the optional all-coefficient-subject evaluator on a two-subject,
  two-generated-mesh functional sample. It completed, distinguished its
  reference as `all_coefficient_subjects`, produced CSV/PNG/PDF outputs, and
  produced no JSON. Its small-cohort metrics are not used as thesis results.
- Downloaded both template spheres from fixed HCPpipelines commit
  `ec7295569797d08deae36df1821bb07e40c65cea`. Both files matched the original local
  templates byte for byte.

An early development run stopped during its first validation pass because
of an indentation error introduced while adding a model comment. After the
error was fixed and the numerical syntax rechecked, the 220-epoch experiment
was restarted from scratch in a new folder. The results above come from that
successful run; they include nothing from the failed attempt.

## Report files

- `verification/key_results.csv`: baseline and reproduced headline metrics.
- `verification/evaluation_comparison.csv`: all 65 compared numeric columns
  across six evaluation tables, with tolerances and exact-match indicators.
- `verification/training_history_comparison.csv`: each epoch and its maximum
  difference from the baseline.
- `verification/mesh_comparison.csv`: byte equality for all 100 original and
  newly generated OBJs.
- `verification/saved_array_comparison.csv`: normalization, calibration,
  latent, GMM and model comparisons.
- `verification/repeat_generation_comparison.csv`: standalone generation.
- `verification/preprocessing_comparison.csv`: the two actual surface checks.
- `verification/numerical_code_audit.csv`: the 55 numerical syntax comparisons.
- `verification/additional_checks.csv`: setup and error-path checks.
- `verification/template_check.txt`: the fixed public template revision.
- `verification/environment.txt`: observed software and hardware versions.

These files record the development checks. File-hash checks, resume records
and JSON result files are not part of the training workflow.

## What the initial comparison covers

Execution used Windows 10 build 19044, Python 3.12.0, NumPy 2.5.2, PyTorch
2.14.0+cu132, cuDSS 0.8.0.10 and an RTX 5060 Ti with 16 GB GPU memory. The full
list is in `verification/environment.txt`.

- The baseline comparison used the existing CPython environment and saved
  basis. Raw-data checks covered two subjects, and the new eigensolve check
  used a small synthetic mesh. Training, generation and evaluation covered
  the full supplied cohort.
- The fresh Conda run below extends this to all 1,063 raw GIFTI surfaces,
  a newly computed 2,200-mode reference basis and the full workflow in a
  new environment.
- The reproduced result still misses four study criteria: area and B4-B6.


## Full workflow in a fresh Conda environment

This follow-up completed on **7 December 2026**, on the same Windows computer
with its RTX 5060 Ti 16 GB GPU, NVIDIA driver 616.92 and Workbench 2.2.1.
It used a fresh software environment.

### Installation and environment isolation

A new environment was created from `environment.yml`, followed by the README
commands for pinned PyTorch and `requirements.txt`. Python **3.12.0** came from
conda-forge. Installation began with only the base packaging tools, without
cloning or reusing an existing scientific environment.

The system drive was nearly full, so `CONDA_ENVS_PATH`, `CONDA_PKGS_DIRS`,
the pip cache and temporary files were placed under `{validation_root}`.
The environment was installed at `{environment}`, and activation with
`conda activate {environment_name}` was checked using that search path.
Only the storage locations changed; package versions and scientific settings
were the same.

`PYTHONNOUSERSITE=1` excluded user-site packages. `CUDSS_LIBRARY` was unset,
so cuDSS was discovered inside the new environment. The Python executable,
all six directly used scientific packages, and the cuDSS DLL resolved to that
environment. `pip check` reported no broken requirements. The synthetic setup
check passed and reported **36,551,124** trainable model parameters.

Additional cuDSS checks covered real and complex factorization, solves,
refactorization and negative-eigenvalue counts. Real solve residuals were zero;
the complex residual was approximately **4.45e-16**. These checks exercised
the installed CUDA dependencies in actual computations. The workflow completed
without dependency or numerical-code changes.

### Data and full decomposition

The run used each subject's `*.L.white_MSMAll.32k_fs_LR.surf.gii` from the
existing `{gifti_source}` collection, identified by the project as HCP Young
Adult August 2025 T1w left-white data. Subject surfaces were already local.
The two template spheres were downloaded again from the README's fixed
HCPpipelines revision and matched the original templates byte for byte.

All **1,063** surfaces were converted in the new environment. **All 1,063
converted OBJ files were byte-identical to the existing original conversions.**

The next step computed **one new 2,200-mode eigenbasis for reference
subject 100206**, including the constant mode, instead of loading the saved
reference NPZ. Convergence, orthogonality and residual checks passed. Every
subject was projected and reconstructed with this shared basis and its vertex
masses. All **1,063** reconstructions completed with finite errors.

Direct comparison of the newly computed basis with the original saved basis:

| Array | Shape | Exactly equal | Maximum absolute difference |
| --- | --- | --- | ---: |
| `phi` | `(40962, 2200)` | False | 1.59433e-12 |
| `mass` | `(40962,)` | True | 0 |
| `eigenvalues` | `(2200,)` | False | 1.73472e-15 |
| `faces` | `(81920, 3)` | True | 0 |
| `reference_vertices` | `(40962, 3)` | True | 0 |

Of the 1,063 reconstructed common-reference OBJs, **0** matched the original
files byte for byte. The workflow completed successfully, but its new basis
produced numerical differences. The array and file comparisons above distinguish
those differences from an installation or execution failure.

### Complete training, generation and evaluation

The raw-data workflow is in `{validation_root}`:

```text
ico6/                    Newly converted subject meshes
common_new_basis/        New reference basis and all reconstructed subjects
{recomputed_basis_run}/         Prepared data, training, meshes and evaluation
logs/                    Installation and workflow execution logs
executed_commands.csv    Actual workflow commands, exit codes and timings
installed_packages.csv   Resolved packages and their installation roots
```

The prepared coefficient tensor had shape **[1063, 2200, 3]**. The original
**851/106/106** split was preserved byte for byte. Training completed all
**220 epochs** with finite history values, the GMM and coefficient calibration
completed, and **100 OBJ meshes** were generated. Evaluation completed against
the **106 test subjects** and wrote all five PNG and five PDF plots.

The research output folders contain only the required
`{recomputed_basis_run}/prepared_data/splits.json` as JSON. Conda's internal package
metadata and caches are separate from those research outputs and are not
included in the code archive.

All **24** completion checks in `verification/fresh_conda_checks.csv`
passed. Observed command wall times were:

| Command stage | Seconds | Exit code |
| --- | ---: | ---: |
| Source template download | 0.8 | 0 |
| Target template download | 0.5 | 0 |
| GIFTI conversion for 1,063 subjects | 916.4 | 0 |
| Reference eigensolve plus 1,063 common-basis reconstructions | 1778.5 | 0 |
| Preparation, 220 epochs, generation and full evaluation | 1020.5 | 0 |

These times exclude installation. Decomposition includes the reference
eigensolve and every subject's projection and reconstruction. The final command
includes preparation, training, GMM fitting, calibration, generation and
evaluation. They are timings from this run, rather than a separate benchmark.

### Scientific results of the new-basis run

Evaluation finished with status `complete`, and the cohort met **9/13** study
criteria. The four missed criteria were **surface_area_ratio, B4_mean_ratio,
B5_mean_ratio, B6_mean_ratio**.

| Metric | New-basis run |
| --- | ---: |
| Surface area relative to test mean | 93.170348% |
| B0 relative to test mean | 95.498474% |
| B1 relative to test mean | 101.93144% |
| B2 relative to test mean | 101.19889% |
| B3 relative to test mean | 104.62585% |
| B4 relative to test mean | 87.416963% |
| B5 relative to test mean | 63.064043% |
| B6 relative to test mean | 71.828913% |
| Maximum degenerate faces | 0 |
| Flagged faces, mean | 334.62 |
| Flagged faces, sample SD | 116.83968 |
| Maximum flagged faces | 619 |
| Meshes above 800 flagged faces | 0 |
| Spread, modes 601-1000 | 0.93241635 |
| Spread, modes 1001-1600 | 0.89717313 |
| Spread, modes 1601-2200 | 0.8872798 |

`verification/fresh_conda_results.csv` compares these measurements with the
earlier saved-basis run.

In the full training history, **0/220 epochs** matched every recorded field
exactly, and **0/100 generated OBJ files** were byte-identical to the earlier
run. Across six evaluation tables, **23/65 numeric columns** agreed within
relative and absolute tolerance **1e-10**. These are direct comparisons of
the outputs from the two runs.

### Follow-up report files

- `fresh_conda_checks.csv`: installation and complete-workflow conditions.
- `fresh_conda_commands.csv`: executed command templates with normalized paths and measured timings.
- `fresh_conda_packages.csv`: every resolved installed package and version.
- `fresh_conda_environment.txt`: executable, module and cuDSS paths.
- `fresh_conda_setup_check.txt`: synthetic CUDA/model check output.
- `fresh_conda_cudss_checks.txt`: native solver computation checks.
- `fresh_conda_preprocessing_comparison.csv`: all 1,063 OBJ comparisons.
- `fresh_conda_basis_comparison.csv`: new versus original reference arrays.
- `fresh_conda_results.csv`: scientific result comparison.
- `fresh_conda_training_comparison.csv`: all recorded fields for every epoch.
- `fresh_conda_generated_mesh_comparison.csv`: the 100 generated OBJ comparisons.
- `fresh_conda_evaluation_comparison.csv`: numeric columns across six tables.

All files listed above are under `verification/`. No environments, data,
trained checkpoints or generated subject meshes are bundled in the code ZIP.


## Original-basis control in the fresh Conda environment

The fresh-basis workflow completed, with eigenbasis entries differing from
the saved basis by at most **1.594334e-12**. A second full run used the original
`{common_source}` inputs in the **same fresh Conda environment** to check
whether the changed inputs explained the difference. Packages and scientific
settings were held fixed between the two runs.

From `{code}`, with that environment activated, the command was:

```bat
python -B -u run_pipeline.py --obj-source "{common_source}" --run-dir "{saved_basis_run}" --splits-json "data\splits.json"
```

This control used the existing common-reference meshes and basis; it did not
repeat GIFTI conversion or recompute the basis. It completed 220 epochs,
generated 100 meshes and evaluated them against the original 106 test subjects.
The comparison baseline was the earlier verified run in
`{baseline_reproduction}`, which had already reproduced the
supplied historical baseline experiment.

| Comparison | Result |
| --- | --- |
| Training epochs with every recorded field exactly equal | 220/220 |
| Saved file/array/model comparisons exactly equal | 15/15 |
| Generated OBJ files byte-identical | 100/100 |
| Evaluation numeric columns within rtol=atol=1e-10 | 65/65 |

With the original inputs, the fresh Conda environment reproduced the baseline:
training history, prepared coefficients, normalization, final model tensors,
GMM, calibration, latent draws and OBJ files matched exactly. Evaluation
measurements agreed within the stated tolerance.

The recomputed-basis experiment is reported separately because its inputs
and numerical trajectory differed. Neither comparison guarantees identical
results on other hardware or software.

The generated dashboard from the fresh-basis run was also visually inspected;
its labels, legends and panels rendered correctly in the new environment.

Additional reports under `verification/`:

- `fresh_conda_original_basis_training.csv`: all 220 epoch comparisons.
- `fresh_conda_original_basis_arrays.csv`: reference/split files, prepared coefficients,
  normalization, calibration, latent draws, GMM and final model tensors.
- `fresh_conda_original_basis_meshes.csv`: all 100 generated OBJ comparisons.
- `fresh_conda_original_basis_evaluation.csv`: numeric columns across six evaluation tables.
- `fresh_conda_original_basis_results.csv`: headline scientific measurements.


## Checks after comment and documentation edits

An earlier revision replaced docstrings in all 122 functions and methods
with short `#` comments. Compilation, executable-syntax comparisons and all
six command-line help checks passed. The results are recorded in
`verification/documentation_checks.txt`.

After the later comment edits, all Python files compiled and their syntax
trees and executable tokens matched the previous version. Changes to
README.md, METHODS.md, CREDITS.md and this document were limited to explanatory
text. Commands, equations, result tables and scientific references were
unchanged. Training was not rerun for either revision.

## Figure styling

The plots now use grayscale bars, serif text, shaded targets and dashed
reference lines. A two-panel dashboard follows the supplied design, without a caption or figure number.
Samples were rendered from the saved 100-mesh, 106-test-subject comparison.
Plotted values and sample-SD error bars matched the stored CSVs exactly.
All five PNG/PDF pairs were generated and visually reviewed. Measurements
and training were not rerun; see `verification/figure_style_checks.txt`.
