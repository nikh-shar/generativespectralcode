# Resample left-white GIFTI surfaces to ico6 and export OBJ meshes.

import argparse
from pathlib import Path
import subprocess
import nibabel as nib
import numpy as np

SOURCE_TEMPLATE_NAME = "fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii"
TARGET_TEMPLATE_NAME = "fsaverage6_std_sphere.L.41k_fsavg_L.surf.gii"


def get_surface_arrays(gifti_file):

    gii = nib.load(str(gifti_file))

    pointsets = gii.get_arrays_from_intent("NIFTI_INTENT_POINTSET")

    trianglesets = gii.get_arrays_from_intent("NIFTI_INTENT_TRIANGLE")

    if len(pointsets) == 0:
        raise ValueError(f"No POINTSET array found in {gifti_file.name}")

    if len(trianglesets) == 0:
        raise ValueError(f"No TRIANGLE array found in {gifti_file.name}")

    vertices = np.asarray(pointsets[0].data)
    triangles = np.asarray(trianglesets[0].data)

    return vertices, triangles


def validate_surface(gifti_file, expected_vertices=None, expected_triangles=None):

    vertices, triangles = get_surface_arrays(gifti_file)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"{gifti_file.name}: invalid vertex shape " f"{vertices.shape}")

    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError(f"{gifti_file.name}: invalid triangle shape " f"{triangles.shape}")

    if not np.isfinite(vertices).all():
        raise ValueError(f"Nonfinite coordinates: {gifti_file}")

    number_vertices = len(vertices)
    number_triangles = len(triangles)

    if expected_vertices is not None:
        if number_vertices != expected_vertices:
            raise ValueError(
                f"{gifti_file.name}: expected "
                f"{expected_vertices} vertices but found "
                f"{number_vertices}"
            )

    if expected_triangles is not None:
        if number_triangles != expected_triangles:
            raise ValueError(
                f"{gifti_file.name}: expected "
                f"{expected_triangles} triangles but found "
                f"{number_triangles}"
            )

    if triangles.size > 0:

        if triangles.min() < 0:
            raise ValueError(f"{gifti_file.name}: negative triangle index detected")

        if triangles.max() >= number_vertices:
            raise ValueError(f"{gifti_file.name}: triangle index exceeds " f"number of vertices")

    return number_vertices, number_triangles


def gifti_to_obj(gifti_file, obj_file):
    # Keep vertex and face order intact so correspondence survives the conversion.

    vertices, triangles = get_surface_arrays(gifti_file)

    with open(obj_file, "w", encoding="utf-8", newline="\n") as f:

        f.write("# HCP fs_LR 32k -> fsaverage6 / ico6\n")
        f.write(f"# Source: {gifti_file.name}\n")
        f.write(f"# Vertices: {len(vertices)}\n")
        f.write(f"# Triangles: {len(triangles)}\n")


        for x, y, z in vertices:

            f.write(f"v " f"{float(x):.8f} " f"{float(y):.8f} " f"{float(z):.8f}\n")


        # OBJ uses one-based indices; GIFTI uses zero-based indices.
        for a, b, c in triangles:

            f.write(f"f " f"{int(a) + 1} " f"{int(b) + 1} " f"{int(c) + 1}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Resample left-white GIFTI surfaces to ico6 and export OBJ meshes.",
        allow_abbrev=False,
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workbench", type=Path, required=True, help="Path to wb_command.exe.")
    parser.add_argument("--template-dir", type=Path, required=True)
    parser.add_argument(
        "--subjects", nargs="+", help="Optional subject IDs for a small preprocessing check."
    )
    args = parser.parse_args()
    source, output = args.input_root.resolve(), args.output_root.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Input folder not found: {source}")
    if not args.workbench.is_file():
        raise FileNotFoundError(f"Workbench executable not found: {args.workbench}")
    if output.exists():
        raise FileExistsError(f"Choose a new output folder: {output}")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Use separate input and output folders.")
    source_sphere = args.template_dir / SOURCE_TEMPLATE_NAME
    target_sphere = args.template_dir / TARGET_TEMPLATE_NAME
    validate_surface(source_sphere, expected_vertices=32492)
    validate_surface(target_sphere, expected_vertices=40962, expected_triangles=81920)
    subject_ids = args.subjects or sorted(
        path.name for path in source.iterdir() if path.is_dir() and path.name.isdigit()
    )
    if not subject_ids or len(subject_ids) != len(set(subject_ids)):
        raise ValueError("Provide distinct numeric subject folders.")
    for subject in subject_ids:
        if not subject.isascii() or not subject.isdigit():
            raise ValueError(f"Expected a numeric subject ID: {subject}")
    inputs = []
    for subject in subject_ids:
        filename = f"{subject}.L.white_MSMAll.32k_fs_LR.surf.gii"
        candidates = [
            source / subject / filename,
            source / subject / "T1w" / "fsaverage_LR32k" / filename,
        ]
        existing = [path for path in candidates if path.is_file()]
        if len(existing) != 1:
            raise ValueError(
                f"Expected exactly one T1w left-white surface for {subject}: {candidates}"
            )
        inputs.append((subject, existing[0]))
    output.mkdir(parents=True)
    for index, (subject, surface) in enumerate(inputs, 1):
        validate_surface(surface, expected_vertices=32492)
        destination = output / subject
        destination.mkdir()
        gifti = destination / f"{subject}.L.white_MSMAll.ico6.surf.gii"
        obj = destination / f"{subject}.L.white_MSMAll.ico6.obj"
        subprocess.run(
            [
                str(args.workbench),
                "-surface-resample",
                str(surface),
                str(source_sphere),
                str(target_sphere),
                "BARYCENTRIC",
                str(gifti),
            ],
            check=True,
        )
        validate_surface(gifti, expected_vertices=40962, expected_triangles=81920)
        gifti_to_obj(gifti, obj)
        print(f"Converted {index}/{len(inputs)}: {subject}", flush=True)
    print(f"Complete: {len(inputs)} corresponding GIFTI/OBJ pairs in {output}")


if __name__ == "__main__":
    main()
