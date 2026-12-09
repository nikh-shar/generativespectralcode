# Compare generated OBJ meshes with test subjects or coefficient sidecars.

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import numpy as np
import torch

from evaluation_plots import save_plots
from evaluation_metrics import (
    FLAGGED_FACE_LIMIT, SCORING_VERSION, evaluate_milestones, milestones_for_modes, spread_bands,
)
from obj_io import read_exported_obj
from spangy_cuda import MeshTopology, Spangy
from spangy_cudss import CuDSS
from tune_cuda_intersections import flagged

ROOT = Path(__file__).resolve().parent
NATIVE_KEYS = tuple(f"B{i}" for i in range(7))
MEASUREMENTS = ("surface_area", "flagged_faces", *NATIVE_KEYS)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_file(path, callback):
    # Replace the report only after the temporary file has been fully written.
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            callback(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_csv(path, rows, fields=None):
    if rows or fields:
        fields = fields or list(dict.fromkeys(key for row in rows for key in row))

        def write(stream):
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        write_file(path, write)


def load_basis(path):
    with np.load(path, allow_pickle=False) as archive:
        phi, mass, faces = archive["phi"], archive["mass"], archive["faces"]
    check(
        phi.ndim == 2 and phi.shape[1] >= 4 and np.isfinite(phi).all(),
        "Expected a finite eigenbasis with at least four modes.",
    )
    check(
        mass.shape == (len(phi),) and np.isfinite(mass).all() and (mass > 0).all(),
        "Invalid reference masses.",
    )
    check(
        faces.ndim == 2 and faces.shape[1] == 3 and faces.dtype.kind in "iu",
        "Invalid reference faces.",
    )
    return phi, mass, faces


def load_source(source):
    # Keep the test cohort in the order recorded in splits.json.
    record = read_json(source / "splits.json")
    record = record.get("splits", record)
    splits = {name: [str(s) for s in record[name]] for name in ("train", "validation", "test")}
    combined = sum(splits.values(), [])
    check(len(combined) == len(set(combined)), "Split subjects overlap or repeat.")
    test_ids = splits["test"]
    check(len(test_ids) >= 2, "At least two test subjects are required.")
    with np.load(source / "dataset.npz", allow_pickle=False) as archive:
        all_ids = archive["subjects"].astype(str).tolist()
    check(
        len(all_ids) == len(set(all_ids)) and set(all_ids) == set(combined),
        "Dataset subjects differ from the splits.",
    )
    selected = set(test_ids)
    phi, mass, faces = load_basis(source / "reference.npz")
    modes = phi.shape[1]
    rows = {}
    with zipfile.ZipFile(source / "dataset.npz") as archive, archive.open(
        "coefficients.npy"
    ) as stream:
        version = np.lib.format.read_magic(stream)
        check(version in ((1, 0), (2, 0)), "Unsupported coefficient array format.")
        reader = (
            np.lib.format.read_array_header_1_0
            if version == (1, 0)
            else np.lib.format.read_array_header_2_0
        )
        shape, fortran, dtype = reader(stream)
        check(
            shape == (len(all_ids), modes, 3) and not fortran and dtype.kind in "fiu",
            f"Expected [N,{modes},3] raw coefficients matching the reference basis.",
        )
        offset, row_bytes = stream.tell(), modes * 3 * dtype.itemsize
        for position, subject in enumerate(all_ids):
            if subject in selected:
                stream.seek(offset + position * row_bytes)
                payload = stream.read(row_bytes)
                check(len(payload) == row_bytes, "Incomplete test coefficient row.")
                rows[subject] = (
                    np.frombuffer(payload, dtype=dtype).reshape(modes, 3).astype(np.float32)
                )
    coefficients = np.stack([rows[s] for s in test_ids])
    check(np.isfinite(coefficients).all(), "Nonfinite test coefficients.")
    info = dict(
        kind="prepared_test",
        label="Test",
        split="test",
        subject_ids=test_ids,
        reconstruction=f"{modes}-mode prepared test coefficients",
    )
    return coefficients, phi, mass, faces, info


def load_coefficient_source(source):
    # This option uses every sidecar subject, regardless of the training/test split.
    paths = sorted(source.rglob("*.coefficients.npz"))
    check(len(paths) >= 2, "Expected at least two coefficient sidecars.")
    candidates = sorted((source / "_reference").glob("*.npz"))
    check(len(candidates) == 1, "Keep exactly one reference NPZ in source/_reference.")
    phi, mass, faces = load_basis(candidates[0])
    modes = phi.shape[1]
    subjects = {}
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            subject = str(archive["subject"].item())
            check(int(archive["k"].item()) == modes, "Coefficient and reference mode counts differ.")
            check(str(archive["method"].item()) in ("common", "synchronized"),
                  "Expected common-reference coefficients.")
            values = np.asarray(archive["coefficients"], dtype=np.float64)
        check(subject not in subjects, f"Duplicate subject: {subject}")
        check(
            values.shape == (modes, 3) and np.isfinite(values).all(), f"Invalid coefficients: {path}"
        )
        subjects[subject] = values
    ids = sorted(
        subjects,
        key=lambda value: (
            (0, int(value), value) if value.isascii() and value.isdigit() else (1, value)
        ),
    )
    info = dict(
        kind="coefficient_npz",
        label="Source",
        split="all_coefficient_subjects",
        subject_ids=ids,
        reconstruction=f"{modes}-mode reconstruction from coefficient NPZ files",
        coefficient_precision="float64",
    )
    return np.stack([subjects[subject] for subject in ids]), phi, mass, faces, info


def statistics(rows):
    # Report sample standard deviations across subjects.
    result = {}
    for key in MEASUREMENTS:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        check(np.isfinite(values).all(), "Nonfinite reference metric: " + key)
        result[key] = dict(mean=float(values.mean()), sd=float(values.std(ddof=1)))
    return result


def real_reference(coefficients, phi, faces, solver, info):
    rows = []
    for index, coefficients_i in enumerate(coefficients, 1):
        vertices = phi @ torch.as_tensor(coefficients_i, device=phi.device, dtype=torch.float64)
        measured = solver.measure(vertices)
        rows.append(
            dict(
                surface_area=float(measured["surface_area"]),
                flagged_faces=int(flagged(vertices, faces).sum()),
                **{key: float(value) for key, value in zip(NATIVE_KEYS, measured["bands"])},
            )
        )
        if index % 10 == 0 or index == len(coefficients):
            print(
                f"Scored {index}/{len(coefficients)} {info['label'].lower()} reconstructions",
                flush=True,
            )
    return dict(info=info, rows=rows, statistics=statistics(rows))


def coefficient_spread(generated, real, info):
    # Spread is sqrt(mean(sample variance)) across each range's coefficient features.
    check(
        generated.ndim == real.ndim == 3
        and generated.shape[1:] == real.shape[1:]
        and real.shape[1] >= 4 and real.shape[2] == 3,
        "Generated and reference coefficients must use the same mode count, at least four.",
    )
    result = []
    for lo, hi in spread_bands(real.shape[1]):
        a = np.asarray(generated[:, lo - 1 : hi], dtype=np.float64)
        b = np.asarray(real[:, lo - 1 : hi], dtype=np.float64)
        generated_sd = float(np.sqrt(a.var(axis=0, ddof=1).mean()))
        reference_sd = float(np.sqrt(b.var(axis=0, ddof=1).mean()))
        check(reference_sd > 0, f"Zero reference coefficient spread in modes {lo}-{hi}.")
        item = dict(
            band=f"{lo}-{hi}",
            generated_rms_sd=generated_sd,
            reference_rms_sd=reference_sd,
            ratio_to_reference=generated_sd / reference_sd,
        )
        if info["kind"] == "prepared_test":
            item.update(test_rms_sd=reference_sd, ratio_to_test=item["ratio_to_reference"])
        result.append(item)
    return result


def summarize(rows, spread, reference, modes=2200):
    milestones = milestones_for_modes(modes)
    count = len(rows)
    errors = [dict(file=row["file"], error=row["error"]) for row in rows if row["error"]]
    for row in rows:
        if not row["error"] and not all(
            row.get(key) is not None and np.isfinite(row[key])
            for key in (*MEASUREMENTS, "degenerate_faces")
        ):
            errors.append(dict(file=row["file"], error="Missing or nonfinite measurement."))
    expected_bands = {f"{lo}-{hi}" for lo, hi in spread_bands(modes)}
    spread_complete = (
        len(spread) == len(expected_bands)
        and {item["band"] for item in spread} == expected_bands
        and all(np.isfinite(item["ratio_to_reference"]) for item in spread)
    )
    if not spread_complete:
        errors.append(
            dict(file="cohort", error="Missing or nonfinite coefficient-spread measurements.")
        )
    if errors:
        return dict(
            status="measurement_error",
            count=count,
            failed_meshes=len({item["file"] for item in errors if item["file"] != "cohort"}),
            errors=errors,
            milestones_total=len(milestones),
            milestones_met=None,
            all_targets_pass=False,
        )
    flags = np.asarray([row["flagged_faces"] for row in rows], dtype=np.float64)
    areas = np.asarray([row["surface_area"] for row in rows], dtype=np.float64)
    area_ratio = float(areas.mean() / reference["statistics"]["surface_area"]["mean"])
    degenerate = max(row["degenerate_faces"] for row in rows)
    draws_over_800 = int((flags > FLAGGED_FACE_LIMIT).sum())
    values_by_metric = dict(
        surface_area_ratio=area_ratio,
        max_degenerate_faces=degenerate,
        draws_over_800=draws_over_800,
    )
    bands = []
    for name in NATIVE_KEYS:
        values = np.asarray([row[name] for row in rows], dtype=np.float64)
        real = reference["statistics"][name]
        ratio = float(values.mean() / real["mean"])
        values_by_metric[name + "_mean_ratio"] = ratio
        bounds = milestones.get(name + "_mean_ratio")
        item = dict(
            band=name,
            generated_mean=float(values.mean()),
            generated_sd=float(values.std(ddof=1)),
            reference_mean=real["mean"],
            reference_sd=real["sd"],
            mean_pct_reference=100 * ratio,
            target_role="study_defined_milestone" if bounds else "descriptive_only",
            target_lower_ratio=bounds[0] if bounds else None,
            target_upper_ratio=bounds[1] if bounds else None,
        )
        if reference["info"]["kind"] == "prepared_test":
            item.update(test_mean=real["mean"], test_sd=real["sd"], mean_pct_test=100 * ratio)
        bands.append(item)
    for item in spread:
        values_by_metric["xyz_sd_" + item["band"]] = item["ratio_to_reference"]
    targets = evaluate_milestones(values_by_metric, modes)
    for band in bands:
        band["mean_target_pass"] = targets.get(band["band"] + "_mean_ratio", {}).get("passed")
    for item in spread:
        target = targets["xyz_sd_" + item["band"]]
        item.update(
            target_lower_ratio=target["lower"],
            target_upper_ratio=target["upper"],
            target_pass=target["passed"],
        )
    met = sum(item["passed"] for item in targets.values())
    return dict(
        status="complete",
        count=count,
        surface_area_mean=float(areas.mean()),
        surface_area_sd=float(areas.std(ddof=1)),
        surface_area_pct=100 * area_ratio,
        max_degenerate_faces=degenerate,
        flagged_faces_mean=float(flags.mean()),
        flagged_faces_sd=float(flags.std(ddof=1)),
        flagged_faces_max=int(flags.max()),
        draws_over_800=draws_over_800,
        bands=bands,
        coefficient_spread=spread,
        targets=targets,
        milestones_total=len(milestones),
        milestones_met=met,
        milestones_failed=len(milestones) - met,
        all_targets_pass=met == len(milestones),
    )


@torch.inference_mode()
def evaluate(args):
    folder, out = args.mesh_dir.resolve(), args.out.resolve()
    source = (args.test_source or args.coeff_source).resolve()
    check(folder.is_dir(), f"Mesh folder does not exist: {folder}")
    check(not out.exists(), f"Choose a new evaluation output folder: {out}")
    for protected in (folder, source, ROOT):
        check(
            out != protected and protected not in out.parents and out not in protected.parents,
            "Keep evaluation output separate from the meshes, source and program folder.",
        )
    paths = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".obj"),
        key=lambda p: p.name.lower(),
    )
    check(
        len(paths) >= 2, "At least two OBJ meshes are required for coefficient-spread measurements."
    )
    device = torch.device(args.device)
    check(device.type == "cuda" and torch.cuda.is_available(), "CUDA-enabled PyTorch is required.")
    torch.cuda.set_device(device)
    torch.manual_seed(2032)
    torch.cuda.manual_seed_all(2032)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.preferred_linalg_library("cusolver")
    loader = load_source if args.test_source else load_coefficient_source
    real, basis, mass, face_array, info = loader(source)
    modes = basis.shape[1]
    print(f"Reference: {info['label']} cohort; {len(real)} subjects; {modes} modes", flush=True)
    phi = torch.as_tensor(basis, device=device, dtype=torch.float64)
    del basis
    mass = torch.as_tensor(mass, device=device, dtype=torch.float64)
    faces = torch.as_tensor(face_array, device=device, dtype=torch.int64)
    topology = MeshTopology(faces, len(phi))
    solver = Spangy(CuDSS(args.cudss_library), topology, steps=32, tolerance=3e-7)
    rows, projected = [], []
    try:
        reference = real_reference(real, phi, faces, solver, info)
        for index, path in enumerate(paths):
            row = dict(
                draw=index,
                file=path.name,
                degenerate_faces=None,
                flagged_faces=None,
                surface_area=None,
                **{key: None for key in NATIVE_KEYS},
                error="",
            )
            errors = []
            try:
                xyz = read_exported_obj(path, face_array, len(phi))
                vertices = torch.as_tensor(xyz, device=device, dtype=torch.float64)
                # Reproject the exported vertices so spread reflects the meshes being evaluated.
                coefficients = phi.T @ (mass[:, None] * vertices)
                check(bool(torch.isfinite(coefficients).all()), "Nonfinite projected coefficients.")
                projected.append(coefficients.cpu().numpy())
                triangle = vertices[faces]
                area2 = torch.linalg.cross(
                    triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]
                ).norm(dim=1)
                row["degenerate_faces"] = int(
                    (area2 <= max(float(area2.mean()) * 1e-8, 1e-30)).sum()
                )
                row["surface_area"] = float(area2.sum() / 2)
                try:
                    row["flagged_faces"] = int(flagged(vertices, faces).sum())
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    errors.append("intersection: " + str(exc))
                try:
                    measured = solver.measure(vertices)
                    row.update(
                        surface_area=float(measured["surface_area"]),
                        **{key: float(value) for key, value in zip(NATIVE_KEYS, measured["bands"])},
                    )
                    check(
                        all(np.isfinite(row[key]) for key in ("surface_area", *NATIVE_KEYS)),
                        "Nonfinite SPANGY measurement.",
                    )
                except (ValueError, ArithmeticError, RuntimeError) as exc:
                    errors.append("SPANGY: " + str(exc))
            except (ValueError, ArithmeticError, RuntimeError, OSError) as exc:
                errors.append(str(exc))
            row["error"] = "; ".join(errors)
            rows.append(row)
            if (index + 1) % 10 == 0 or index + 1 == len(paths):
                print(f"Scored {index+1}/{len(paths)} generated OBJ meshes", flush=True)
    finally:
        solver.close()
    spread = (
        coefficient_spread(np.stack(projected), real, info) if len(projected) == len(paths) else []
    )
    # A completed evaluation can still fall short of the study's target intervals.
    result = summarize(rows, spread, reference, modes)
    result.update(
        evaluation_protocol="obj_folder_dual_reference_spangy_spread_v3",
        mesh_directory=str(folder),
        scoring_version=SCORING_VERSION,
        tolerance_basis="Study-defined milestones; not published or clinical acceptance standards. B0-B6 cohort means: 90-110%; high-mode spread: 0.85-1.10. Not comparable to earlier 10-, 13- or 29-check scores.",
        source=str(source),
        reference_kind=info["kind"],
        reference_split=info["split"],
        reference_label=info["label"],
        reference_subjects=len(real),
        reference_subject_ids=info["subject_ids"],
        coefficient_method="mass_weighted_projection_of_OBJ_vertices",
    )
    result["test_subjects" if args.test_source else "source_subjects"] = len(real)
    if modes != 2200:
        result.update(coefficient_modes=modes, scoring_version=f"{SCORING_VERSION}_k{modes}")
    save_csv(out / "per_mesh.csv", rows)
    save_csv(
        out / "coefficient_variability.csv", spread,
        fields=None if spread else ["band", "generated_rms_sd", "reference_rms_sd", "ratio_to_reference"],
    )
    save_csv(
        out / "reference_per_mesh.csv",
        [
            dict(subject=subject, **row)
            for subject, row in zip(info["subject_ids"], reference["rows"])
        ],
    )
    flat = {
        key: value for key, value in result.items() if isinstance(value, (str, int, float, bool))
    }
    if result["status"] == "complete":
        save_csv(out / "spangy_bands.csv", result["bands"])
        save_csv(
            out / "milestones.csv",
            [dict(criterion=name, **target) for name, target in result["targets"].items()],
        )
        for band in result["bands"]:
            flat[band["band"] + "_mean_pct"] = band["mean_pct_reference"]
        for item in spread:
            flat["xyz_sd_" + item["band"]] = item["ratio_to_reference"]
        save_plots(out, rows, result, reference)
        print(
            f"Study-defined milestones met: {result['milestones_met']}/{result['milestones_total']}",
            flush=True,
        )
        print(
            "Unmet milestones: "
            + ", ".join(name for name, item in result["targets"].items() if not item["passed"]),
            flush=True,
        )
    save_csv(out / "summary.csv", [flat])
    print(f"Evaluation results: {out}", flush=True)
    return 0 if result["status"] == "complete" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare generated OBJ meshes with test subjects or coefficient sidecars.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--mesh-dir",
        type=Path,
        required=True,
        help="Folder containing generated OBJ meshes; no training-run files needed",
    )
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--test-source",
        "--source",
        dest="test_source",
        type=Path,
        help="Prepared dataset: select only its test subjects (--source remains an alias)",
    )
    sources.add_argument(
        "--coeff-source",
        type=Path,
        help="Original common-reference output folder: use all coefficient NPZ subjects",
    )
    parser.add_argument(
        "--out",
        "--output-dir",
        dest="out",
        type=Path,
        required=True,
        help="New evaluation output folder",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cudss-library", type=Path)
    try:
        return evaluate(parser.parse_args(argv))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ArithmeticError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
