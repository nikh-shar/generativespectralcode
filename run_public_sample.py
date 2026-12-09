# Convert and decompose the bundled public GIFTI surface.

import argparse
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from preprocessing import cortical_common as common
from preprocessing.gii_to_obj import get_surface_arrays, validate_surface

PROJECT = Path(__file__).resolve().parent
SAMPLE = PROJECT / "examples" / "public_surface" / "tpl-dhcpSym_cohort-42_hemi-L_den-32k_white.surf.gii"


def write_obj(path, vertices, faces):
    # Preserve vertex order and use one-based OBJ face indices.
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        np.savetxt(stream, vertices, fmt="v %.17g %.17g %.17g")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")


def main():
    # Exercise conversion and the same eigensolver used by the cohort workflow.
    parser = argparse.ArgumentParser(description="Run conversion and decomposition on a public surface.")
    parser.add_argument("--surface", type=Path, default=SAMPLE)
    parser.add_argument("--out", type=Path, required=True, help="New output folder outside the code and inputs.")
    parser.add_argument("--modes", type=int, default=1000)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--vector-budget-gb", type=float, default=8.0)
    args = parser.parse_args()
    source, output = args.surface.resolve(), args.out.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output folder: {output}")
    for protected in (PROJECT, source.parent):
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError("Keep output separate from the code and input folders.")
    validate_surface(source)
    vertices, faces = get_surface_arrays(source)
    if not 4 <= args.modes < len(vertices):
        raise ValueError("Use at least four modes and fewer modes than vertices.")
    if args.threads < 1 or not np.isfinite(args.vector_budget_gb) or args.vector_budget_gb <= 0:
        raise ValueError("Threads and vector memory budget must be positive.")
    if faces.dtype.kind not in "iu":
        raise ValueError("Triangle indices must be integers.")
    vertices, faces = vertices.astype(np.float64), faces.astype(np.int64)
    common.triangle_geometry(vertices, faces)
    output.mkdir(parents=True)
    write_obj(output / "original.obj", vertices, faces)
    common.K = args.modes
    common.VECTOR_BUDGET_GB = args.vector_budget_gb
    print(f"Converted {len(vertices)} vertices; solving {args.modes} modes", flush=True)
    with threadpool_limits(limits=args.threads):
        eigenvalues, basis, mass = common.eigenbasis(vertices, faces)
        coefficients = basis.T @ (mass[:, None] * vertices)
        reconstructed = basis @ coefficients
    if not np.isfinite(coefficients).all() or not np.isfinite(reconstructed).all():
        raise ValueError("Nonfinite reconstructed coordinates.")
    np.savez_compressed(
        output / "reference.npz", phi=basis, eigenvalues=eigenvalues, mass=mass, faces=faces,
    )
    np.savez_compressed(output / "coefficients.npz", coefficients=coefficients, k=np.array(args.modes))
    write_obj(output / "reconstructed.obj", reconstructed, faces)
    distances = np.linalg.norm(reconstructed - vertices, axis=1)
    summary = dict(
        vertices=len(vertices), triangles=len(faces), modes=args.modes,
        rmse=float(np.sqrt(np.mean(distances**2))), max_vertex_error=float(distances.max()),
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    print(f"Complete. Sample conversion and decomposition: {output}", flush=True)


if __name__ == "__main__":
    main()
