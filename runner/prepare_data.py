# Project corresponding OBJ meshes into the supplied reference basis.

from pathlib import Path
import json
import shutil
import numpy as np
import torch
import data as io
from settings import check, valid_modes
from normalization import fit_training_normalization


def subject_key(value):
    # Numeric IDs should sort by value, rather than as strings.
    return (0, int(value), value) if value.isascii() and value.isdigit() else (1, value)


def discover(source):
    # Require one surface per subject and keep the subject order stable.
    source = Path(source).resolve()
    check(source.is_dir(), f"OBJ input does not exist: {source}")
    found = {}
    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".obj":
            continue
        relative = path.relative_to(source)
        if any(part.startswith(("_", ".")) for part in relative.parts[:-1]):
            continue
        check(len(relative.parts) >= 2, "Use one subject directory per OBJ.")
        subject = relative.parts[0]
        check(subject not in found, f"Multiple OBJs for {subject}; select one surface per subject.")
        check(
            path.resolve().is_relative_to(source), "Input links must stay within the source folder."
        )
        found[subject] = path
    check(
        len(found) >= 8,
        "At least eight subjects are needed for nonempty fitting and holdout splits.",
    )
    return {s: found[s] for s in sorted(found, key=subject_key)}


def read_obj(payload, label):
    # Convert Wavefront face indices to zero-based arrays.
    lines = payload.decode("utf-8-sig").splitlines()
    vertex_lines, face_lines = [], []
    for raw in lines:
        text = raw.split("#", 1)[0].strip()
        if text.startswith("v "):
            vertex_lines.append(text[2:])
        elif text.startswith("f "):
            face_lines.append(text[2:])
        elif text.startswith("P ") and not vertex_lines:
            raise ValueError(
                f"{label}: MNI/BIC OBJ is not Wavefront OBJ. Convert without reordering vertices."
            )
    check(vertex_lines and face_lines, f"{label}: missing vertices or triangular faces.")
    check(all(len(line.split()) == 3 for line in vertex_lines), f"{label}: expected v x y z.")
    xyz = np.fromstring(" ".join(vertex_lines), sep=" ", dtype=np.float64).reshape(-1, 3)
    if all("/" not in line and len(line.split()) == 3 for line in face_lines):
        faces = np.fromstring(" ".join(face_lines), sep=" ", dtype=np.int64).reshape(-1, 3)
        check((faces > 0).all(), f"{label}: use positive Wavefront vertex indices.")
        faces -= 1
    else:
        parsed = []
        for line in face_lines:
            parts = line.split()
            check(len(parts) == 3, f"{label}: all faces must be triangles.")
            values = [int(v.split("/")[0]) for v in parts]
            check(min(values) > 0, f"{label}: use positive Wavefront vertex indices.")
            parsed.append([v - 1 for v in values])
        faces = np.asarray(parsed, dtype=np.int64)
    check(np.isfinite(xyz).all(), f"{label}: nonfinite coordinates.")
    check(faces.min() >= 0 and faces.max() < len(xyz), f"{label}: face index out of range.")
    check(
        not (np.diff(np.sort(faces, axis=1), axis=1) == 0).any(),
        f"{label}: repeated face vertices.",
    )
    return xyz, faces


def topology_key(faces):
    # Ignore face ordering for this comparison; leave the mesh itself untouched.
    key = np.sort(faces, axis=1)
    return key[np.lexsort((key[:, 2], key[:, 1], key[:, 0]))]


def read_splits(path, subjects):
    # The saved split must cover every input subject exactly once.
    check(Path(path).is_file(), f"Split file not found: {path}")
    record = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    record = record.get("splits", record)
    check(
        isinstance(record, dict) and set(record) == {"train", "validation", "test"},
        "splits.json must contain train, validation and test lists.",
    )
    check(all(isinstance(values, list) for values in record.values()), "Expected subject-ID lists.")
    splits = {name: [str(subject) for subject in values] for name, values in record.items()}
    combined = sum(splits.values(), [])
    check(len(combined) == len(set(combined)), "Split subjects overlap or repeat.")
    check(set(combined) == set(subjects), "Split IDs must match the OBJ dataset exactly.")
    check(
        len(splits["train"]) >= 4
        and min(len(splits[name]) for name in ("validation", "test")) >= 2,
        "Need at least four training, two validation and two test subjects.",
    )
    return splits


def make_splits(subjects, seed, reference_subject=None):
    # Reserve at least two subjects for each holdout and keep the reference in training.
    check(
        len(subjects) >= 8 and len(subjects) == len(set(subjects)),
        "Need at least eight distinct subjects.",
    )
    check(type(seed) is int and seed >= 0, "Use a nonnegative split seed.")
    shuffled = [
        str(s) for s in np.random.default_rng(seed).permutation(sorted(subjects, key=subject_key))
    ]
    holdout = max(2, round(len(shuffled) * 0.1))
    train_count = len(shuffled) - 2 * holdout
    if reference_subject in shuffled:
        shuffled.remove(reference_subject)
        shuffled.insert(0, reference_subject)
    return dict(
        train=shuffled[:train_count],
        validation=shuffled[train_count:train_count + holdout],
        test=shuffled[train_count + holdout:],
    )


def find_reference(source, reference=None):
    # Use an explicit basis, or the single basis stored with the input meshes.
    candidates = (
        [Path(reference)] if reference else sorted((Path(source) / "_reference").glob("*.npz"))
    )
    check(
        len(candidates) == 1 and candidates[0].is_file(),
        "Keep one reference NPZ in input/_reference, or supply --reference.",
    )
    return candidates[0]


def reference_modes(source, reference=None):
    # Read the small eigenvalue array before allocating the basis or model.
    with np.load(find_reference(source, reference), allow_pickle=False) as archive:
        eigenvalues = archive["eigenvalues"]
    check(
        eigenvalues.ndim == 1 and valid_modes(len(eigenvalues)),
        "Use a reference basis with at least four modes.",
    )
    return len(eigenvalues)


def prepare(source, output, splits_file, device, reference=None, seed=2032):
    # Project in float64, then store the coefficients as float32 for training.
    source, output = Path(source).resolve(), Path(output).resolve()
    paths = discover(source)
    subjects = list(paths)
    reference_file = find_reference(source, reference)
    with np.load(reference_file, allow_pickle=False) as archive:
        phi, mass, faces, eigenvalues = (
            archive[name] for name in ("phi", "mass", "faces", "eigenvalues")
        )
        reference_subject = None
        if "reference_subject" in archive:
            reference_subject = str(archive["reference_subject"].item())
        elif "reference_path" in archive:
            reference_subject = Path(str(archive["reference_path"].item())).parent.name
    check(
        phi.ndim == 2 and valid_modes(phi.shape[1]) and np.isfinite(phi).all(),
        "Expected a finite basis with at least four modes.",
    )
    modes = phi.shape[1]
    check(
        mass.shape == (len(phi),) and np.isfinite(mass).all() and (mass > 0).all(),
        "Invalid vertex masses.",
    )
    check(
        eigenvalues.shape == (modes,)
        and np.isfinite(eigenvalues).all()
        and abs(eigenvalues[0]) < 1e-10,
        "The reference must contain the constant mode first.",
    )
    check(
        faces.ndim == 2 and faces.shape[1] == 3 and faces.dtype.kind in "iu",
        "Invalid reference triangles.",
    )
    splits = (
        read_splits(splits_file, subjects) if splits_file is not None
        else make_splits(subjects, seed, reference_subject)
    )
    if reference_subject in subjects:
        check(
            reference_subject in splits["train"], "The reference subject must belong to training."
        )
    output.mkdir(parents=True, exist_ok=False)
    reference_topology = topology_key(faces)
    phi_gpu = torch.as_tensor(phi, device=device, dtype=torch.float64)
    mass_gpu = torch.as_tensor(mass, device=device, dtype=torch.float64)
    coefficients_by_subject = []
    for index, (subject, path) in enumerate(paths.items(), 1):
        vertices, subject_faces = read_obj(path.read_bytes(), path)
        check(
            vertices.shape == (len(phi), 3) and subject_faces.shape == faces.shape,
            f"Mesh counts differ from the reference: {path}",
        )
        check(
            np.array_equal(subject_faces, faces)
            or np.array_equal(topology_key(subject_faces), reference_topology),
            f"Indexed topology differs: {path}. Anatomical vertex correspondence is required.",
        )
        with torch.inference_mode():
            vertices_gpu = torch.as_tensor(vertices, device=device, dtype=torch.float64)
            coefficients = (
                (phi_gpu.T @ (mass_gpu[:, None] * vertices_gpu)).cpu().numpy().astype("f4")
            )
        check(np.isfinite(coefficients).all(), f"Nonfinite projected coefficients for {subject}.")
        coefficients_by_subject.append(coefficients)
        if index % 25 == 0 or index == len(subjects):
            print(f"Prepared {index}/{len(subjects)} OBJ subjects", flush=True)
    io.save_npz(
        output / "dataset.npz",
        coefficients=np.stack(coefficients_by_subject),
        subjects=np.asarray(subjects),
    )
    shutil.copy2(reference_file, output / "reference.npz")
    if splits_file is not None:
        shutil.copy2(splits_file, output / "splits.json")
    else:
        record = dict(seed=seed, family_grouped=False, splits=splits)
        (output / "splits.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    io.save_csv(
        output / "subjects.csv",
        [
            dict(subject=subject, split=part, input_file=str(paths[subject].relative_to(source)))
            for part, ids in splits.items()
            for subject in ids
        ],
    )
    print(
        "Prepared split counts: " + str({name: len(ids) for name, ids in splits.items()}),
        flush=True,
    )


def load_training_data(prepared, training, device):
    with np.load(prepared / "dataset.npz", allow_pickle=False) as archive:
        all_ids = archive["subjects"].astype(str).tolist()
        all_raw = archive["coefficients"]
    splits = read_splits(prepared / "splits.json", all_ids)
    # Only training and validation subjects belong in the training tensors.
    selected = set(splits["train"] + splits["validation"])
    positions = [index for index, subject in enumerate(all_ids) if subject in selected]
    ids = [all_ids[index] for index in positions]
    raw = np.asarray(all_raw[positions], dtype=np.float32)
    by_id = {subject: index for index, subject in enumerate(ids)}
    indices = {
        part: np.asarray([by_id[subject] for subject in splits[part]], dtype=np.int64)
        for part in ("train", "validation")
    }
    # Validation subjects use the training mean and scale without affecting the fit.
    mean, scale = fit_training_normalization(raw[indices["train"]])
    io.save_npz(training / "normalization.npz", mean=mean, scale=scale)
    x = torch.as_tensor(raw, device=device)
    x = (x - torch.as_tensor(mean, device=device)) / torch.as_tensor(scale, device=device)
    check(bool(torch.isfinite(x).all()), "Standardized coefficients are nonfinite.")
    return dict(raw=raw, ids=ids, indices=indices, x=x, mean=mean, scale=scale)
