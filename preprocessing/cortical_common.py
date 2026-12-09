# Project and reconstruct all subjects using one reference eigenbasis.

import argparse
import csv
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackNoConvergence, eigsh
from threadpoolctl import threadpool_limits

K = 2200
SOLVER_TOL = 1e-8
MAX_ITERATIONS = 5000
VECTOR_BUDGET_GB = 8.0
SUFFIX = ".L.white_MSMAll.ico6.obj"


def read_obj(data, label):
    # Vertex order carries correspondence between subjects; preserve it when reading.
    vertices, faces = [], []
    for number, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if fields[0] == "P" and not vertices:
            raise ValueError(f"{label}: MNI OBJ must first be converted to Wavefront OBJ")
        if fields[0] == "v":
            if len(fields) not in (4, 5, 7, 8):
                raise ValueError(f"{label}:{number}: invalid vertex")
            xyz = [float(value) for value in fields[1:4]]
            if len(fields) == 5:
                weight = float(fields[4])
                if not np.isfinite(weight) or weight == 0:
                    raise ValueError(f"{label}:{number}: invalid homogeneous weight")
                xyz = [value / weight for value in xyz]
            vertices.append(xyz)  # Optional RGB/RGBA colors are ignored.
        elif fields[0] == "f":
            if len(fields) != 4:
                raise ValueError(f"{label}:{number}: triangular faces required")
            indices = [int(value.split("/")[0]) for value in fields[1:]]
            if 0 in indices or any(i < -len(vertices) for i in indices):
                raise ValueError(f"{label}:{number}: invalid face index")
            faces.append([i - 1 if i > 0 else len(vertices) + i for i in indices])
    vertices, faces = np.asarray(vertices, float), np.asarray(faces, np.int64)
    if vertices.ndim != 2 or faces.ndim != 2 or len(vertices) < 3:
        raise ValueError(f"{label}: missing vertices or triangular faces")
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError(f"{label}: invalid coordinates or face indices")
    if np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0):
        raise ValueError(f"{label}: repeated vertex in a face")
    return vertices, faces


def topology_key(faces):
    # Compare connectivity even when the same faces are listed in a different order.
    ordered = np.sort(faces, axis=1)
    return ordered[np.lexsort(ordered.T[::-1])]


def triangle_geometry(vertices, faces):
    # The cross-product magnitude is twice the triangle area.
    triangles = vertices[faces]
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    double_area = np.linalg.norm(np.cross(a, b), axis=1)
    longest_sq = np.maximum.reduce(
        [np.sum(a * a, axis=1), np.sum(b * b, axis=1), np.sum((a - b) ** 2, axis=1)]
    )
    if np.any(~np.isfinite(double_area)) or np.any(double_area <= 1e-12 * longest_sq):
        raise ValueError("Degenerate or nearly degenerate triangle")
    return a, b, double_area


def cotangent_system(vertices, faces):
    a, b, double_area = triangle_geometry(vertices, faces)
    dot_ab = np.sum(a * b, axis=1)
    cot0 = dot_ab / double_area
    cot1 = (np.sum(a * a, axis=1) - dot_ab) / double_area
    cot2 = (np.sum(b * b, axis=1) - dot_ab) / double_area
    i, j, k = faces.T
    u, v = np.concatenate([j, k, i]), np.concatenate([k, i, j])
    weights = 0.5 * np.concatenate([cot0, cot1, cot2])
    n = len(vertices)
    adjacency = sparse.coo_matrix(
        (np.tile(weights, 2), (np.r_[u, v], np.r_[v, u])), shape=(n, n)
    ).tocsr()
    stiffness = (sparse.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency).tocsr()
    mass = np.bincount(faces.ravel(), weights=np.repeat(double_area / 6, 3), minlength=n)
    graph = sparse.coo_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(n, n))
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("Reference must be connected, with no isolated vertices")
    if not np.isfinite(stiffness.data).all() or not np.isfinite(mass).all() or np.any(mass <= 0):
        raise ValueError("Invalid reference stiffness or vertex mass")
    return stiffness, mass


def eigenbasis(vertices, faces):
    # Solve on the reference mesh once; every subject will use these modes.
    ncv = min(len(vertices), max(2 * K + 1, 20))
    vector_bytes = 8 * len(vertices) * (3 * K + 2 * ncv) + 24 * K * K
    if vector_bytes > VECTOR_BUDGET_GB * 1024**3:
        raise MemoryError("Estimated vectors exceed VECTOR_BUDGET_GB; K was not changed")
    stiffness, mass = cotangent_system(vertices, faces)
    # Mass scaling makes the eigenproblem symmetric.
    inverse_sqrt_mass = 1 / np.sqrt(mass)
    diagonal = sparse.diags(inverse_sqrt_mass)
    operator = (diagonal @ stiffness @ diagonal).tocsr()
    operator = ((operator + operator.T) * 0.5).tocsr()
    constant = np.sqrt(mass / mass.sum())
    if K == 1:
        return np.zeros(1), np.full((len(vertices), 1), 1 / np.sqrt(mass.sum())), mass
    scale = float(np.median(operator.diagonal()))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid normalized Laplacian")
    try:
        values, vectors = eigsh(
            operator,
            k=K,
            sigma=-max(1e-8 * scale, np.finfo(float).tiny),
            which="LM",
            ncv=ncv,
            tol=SOLVER_TOL,
            maxiter=MAX_ITERATIONS,
            v0=np.random.default_rng(12345).normal(size=len(vertices)),
        )
    except ArpackNoConvergence as exc:
        raise RuntimeError(
            f"Only {len(exc.eigenvalues)}/{K} modes converged; partial basis discarded"
        ) from exc
    order = np.argsort(values)
    values, vectors = values[order], vectors[:, order]
    if not np.isfinite(values).all() or not np.isfinite(vectors).all():
        raise ValueError("Nonfinite eigensolver result")
    if values[0] < -1e-7 * scale or abs(vectors[:, 0] @ constant) < 1 - 1e-6:
        raise ValueError("Invalid lowest eigenmode")
    vectors[:, 0] = constant
    vectors[:, 1:] -= constant[:, None] * (constant @ vectors[:, 1:])[None, :]
    vectors /= np.linalg.norm(vectors, axis=0)
    values[0] = 0
    # Either eigenvector sign is valid. Choose one consistently for the saved basis.
    signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(K)])
    vectors *= np.where(signs == 0, 1, signs)
    if not np.isfinite(vectors).all() or np.max(np.abs(vectors.T @ vectors - np.eye(K))) > 1e-6:
        raise ValueError("Eigenbasis failed orthogonality check")
    operator_norm = float(np.asarray(abs(operator).sum(axis=1)).max())
    for start in range(0, K, 32):
        block, lam = vectors[:, start : start + 32], values[start : start + 32]
        error = np.linalg.norm(operator @ block - block * lam, axis=0) / (
            operator_norm + np.abs(lam)
        )
        if not np.isfinite(error).all() or error.max() > max(1e-7, 10 * SOLVER_TOL):
            raise ValueError("Eigenbasis failed residual check")
    vectors *= inverse_sqrt_mass[:, None]
    return values, vectors, mass


def main():
    global K, SOLVER_TOL, MAX_ITERATIONS, VECTOR_BUDGET_GB
    parser = argparse.ArgumentParser(
        description="Project and reconstruct all subjects using one reference eigenbasis.",
        allow_abbrev=False,
    )
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--reference", type=Path, default=Path("100206/100206.L.white_MSMAll.ico6.obj")
    )
    parser.add_argument(
        "--reference-basis",
        type=Path,
        help="Optional saved NPZ basis; reuse it to preserve the coefficient coordinate system.",
    )
    parser.add_argument("--modes", type=int, default=2200)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--solver-tolerance", type=float, default=1e-8)
    parser.add_argument("--max-iterations", type=int, default=5000)
    parser.add_argument("--vector-budget-gb", type=float, default=8.0)
    args = parser.parse_args()
    K, SOLVER_TOL, MAX_ITERATIONS, VECTOR_BUDGET_GB = (
        args.modes,
        args.solver_tolerance,
        args.max_iterations,
        args.vector_budget_gb,
    )
    if K < 1 or args.threads < 1 or MAX_ITERATIONS < 1:
        raise ValueError("Mode, thread and iteration counts must be positive.")
    if not np.isfinite(SOLVER_TOL) or not 0 < SOLVER_TOL <= 1e-4:
        raise ValueError("Solver tolerance must be in (0, 1e-4].")
    if not np.isfinite(VECTOR_BUDGET_GB) or VECTOR_BUDGET_GB <= 0:
        raise ValueError("The vector memory budget must be finite and positive.")
    source, output = args.input_root.resolve(), args.output_root.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output folder: {output}")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Use separate input and output folders.")
    paths = sorted(source.glob(f"*/*{SUFFIX}"))
    if not paths:
        raise FileNotFoundError(f"No corresponding OBJ meshes found in {source}")
    reference_path = (source / args.reference).resolve()
    vertices, faces = read_obj(reference_path.read_bytes(), reference_path)
    if not 1 <= K < len(vertices):
        raise ValueError("Modes must be fewer than reference vertices.")
    key = topology_key(faces)
    if np.any(np.all(key[1:] == key[:-1], axis=1)):
        raise ValueError("The reference has duplicate triangles.")
    triangle_geometry(vertices, faces)
    with threadpool_limits(limits=args.threads, user_api="blas"):
        if args.reference_basis:
            with np.load(args.reference_basis, allow_pickle=False) as archive:
                basis, mass, values = (archive[name] for name in ("phi", "mass", "eigenvalues"))
                if not np.array_equal(archive["faces"], faces) or not np.array_equal(
                    archive["reference_vertices"], vertices
                ):
                    raise ValueError("The supplied basis belongs to different reference geometry.")
            if (
                basis.shape != (len(vertices), K)
                or mass.shape != (len(vertices),)
                or values.shape != (K,)
            ):
                raise ValueError("Reference basis dimensions differ.")
            if not all(np.isfinite(array).all() for array in (basis, mass, values)) or np.any(
                mass <= 0
            ):
                raise ValueError("Invalid reference basis arrays.")
            if not np.allclose(basis[:, 0], 1 / np.sqrt(mass.sum()), rtol=1e-6, atol=0):
                raise ValueError("Expected the constant mode first.")
            print("Using the supplied reference basis", flush=True)
        else:
            print(f"Computing the reference eigenbasis with {K} modes", flush=True)
            values, basis, mass = eigenbasis(vertices, faces)
        (output / "_reference").mkdir(parents=True)
        np.savez(
            output / "_reference" / f"reference_k{K}.npz",
            phi=basis,
            mass=mass,
            eigenvalues=values,
            faces=faces,
            reference_vertices=vertices,
            reference_subject=np.array(reference_path.parent.name),
        )
        # All subjects use the same reference basis and vertex masses.
        with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            fields = ("subject", "rmse", "max_vertex_error", "seconds", "input", "output")
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for index, path in enumerate(paths, 1):
                started = perf_counter()
                own_vertices, own_faces = read_obj(path.read_bytes(), path)
                if len(own_vertices) != len(mass) or not np.array_equal(
                    topology_key(own_faces), key
                ):
                    raise ValueError(f"Indexed topology differs: {path}")
                triangle_geometry(own_vertices, own_faces)
                coefficients = basis.T @ (mass[:, None] * own_vertices)
                reconstructed = basis @ coefficients
                if not np.isfinite(coefficients).all() or not np.isfinite(reconstructed).all():
                    raise ValueError(f"Nonfinite reconstruction: {path}")
                distance = np.linalg.norm(reconstructed - own_vertices, axis=1)
                rmse, maximum = float(np.sqrt(np.mean(distance**2))), float(distance.max())
                subject = path.name[: -len(SUFFIX)]
                destination = output / path.relative_to(source).parent / f"{subject}refer{SUFFIX}"
                destination.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    str(destination) + ".coefficients.npz",
                    coefficients=coefficients,
                    k=np.array(K),
                    method=np.array("common"),
                    subject=np.array(subject),
                )
                with destination.open("w", encoding="utf-8", newline="") as obj:
                    obj.write(f"# Common-reference cortical reconstruction; k={K}; method=common\n")
                    np.savetxt(obj, reconstructed, fmt="v %.17g %.17g %.17g")
                    np.savetxt(obj, faces + 1, fmt="f %d %d %d")
                writer.writerow(
                    dict(
                        subject=subject,
                        rmse=rmse,
                        max_vertex_error=maximum,
                        seconds=round(perf_counter() - started, 3),
                        input=str(path.relative_to(source)),
                        output=str(destination.relative_to(output)),
                    )
                )
                stream.flush()
                print(f"Reconstructed {index}/{len(paths)}: {subject}; RMSE={rmse:.6g}", flush=True)
    print(f"Complete: {len(paths)} common-reference reconstructions in {output}")


if __name__ == "__main__":
    main()
