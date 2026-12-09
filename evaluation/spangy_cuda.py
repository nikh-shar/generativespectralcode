# Measure native SPANGY band power using sparse CUDA solves.
# SPANGY: Germanaud et al. (2012), doi:10.1016/j.neuroimage.2012.07.053.

import math

import torch

from spangy_cudss import SparseSolver


class MeshTopology:
    def __init__(self, faces, n_vertices):
        # Reuse these assembly indices for meshes with the same closed topology.
        if faces.device.type != "cuda" or faces.dtype != torch.int64:
            raise ValueError("Expected CUDA int64 triangle indices")
        if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
            raise ValueError("Expected a triangle mesh")
        if int(faces.min()) < 0 or int(faces.max()) >= n_vertices:
            raise ValueError("Triangle index out of range")
        ends = faces.roll(-1, dims=1)
        edge_keys = torch.minimum(faces, ends) * n_vertices + torch.maximum(faces, ends)
        _, edge_ids, edge_counts = torch.unique(
            edge_keys.flatten(), return_inverse=True, return_counts=True
        )
        winding = torch.where(faces < ends, 1, -1).flatten()
        orientation = edge_counts.new_zeros(len(edge_counts)).scatter_add_(0, edge_ids, winding)
        if bool((faces == ends).any()) or bool((edge_counts != 2).any()) or bool(orientation.any()):
            raise ValueError("Expected a closed, consistently wound surface")
        self.faces, self.n = faces, n_vertices
        rows = faces[:, :, None].expand(-1, -1, 3)
        cols = faces[:, None, :].expand(-1, 3, -1)
        keys, scatter = torch.unique(
            (rows * n_vertices + cols).flatten(), sorted=True, return_inverse=True
        )
        row_ids = keys // n_vertices
        counts = row_ids.bincount(minlength=n_vertices)
        if int(counts.min()) == 0:
            raise ValueError("Every vertex must belong to at least one triangle")
        zero = counts.new_zeros(1)
        self.rows = torch.cat((zero, counts.cumsum(0))).to(torch.int32)
        self.cols = (keys % n_vertices).to(torch.int32)
        self.row_ids, self.scatter = row_ids, scatter
        self.mass_weights = torch.ones((3, 3), device=faces.device, dtype=torch.float64)
        self.mass_weights.diagonal().fill_(2)

    def matrix(self, values):
        return torch.sparse_csr_tensor(
            self.rows, self.cols, values, size=(self.n, self.n), check_invariants=False
        )

    def assemble(self, vertices):
        # Each mesh supplies its own stiffness, mass and curvature for native SPANGY.
        if (
            vertices.device != self.faces.device
            or vertices.dtype != torch.float64
            or vertices.shape != (self.n, 3)
        ):
            raise ValueError("Expected a CUDA float64 vertex array on the topology device")
        xyz = vertices[self.faces]
        edge_a = xyz.roll(-1, dims=1) - xyz
        edge_b = xyz.roll(-2, dims=1) - xyz
        normals = torch.linalg.cross(edge_a[:, 0], edge_b[:, 0])
        area2 = torch.linalg.vector_norm(normals, dim=1)
        if not bool(torch.isfinite(area2).all()) or bool((area2 <= area2.mean() * 1e-12).any()):
            raise ValueError("SPANGY requires finite, nondegenerate triangles")
        cot = (edge_a * edge_b).sum(dim=-1) / area2[:, None]
        local_stiffness = -0.5 * torch.stack(
            (cot[:, [0, 2, 1]], cot[:, [2, 0, 0]], cot[:, [1, 0, 0]]), dim=1
        )
        local_stiffness.diagonal(dim1=1, dim2=2).zero_()
        local_stiffness.diagonal(dim1=1, dim2=2).copy_(-local_stiffness.sum(dim=2))
        k = vertices.new_zeros(len(self.cols)).scatter_add_(
            0, self.scatter, local_stiffness.flatten()
        )
        local_mass = (area2[:, None, None] / 24) * self.mass_weights
        m = torch.zeros_like(k).scatter_add_(0, self.scatter, local_mass.flatten())
        lumped = vertices.new_zeros(self.n).scatter_add_(0, self.row_ids, m)
        mesh_area = area2.sum() / 2
        vertex_normals = torch.zeros_like(vertices)
        for corner in self.faces.T:
            vertex_normals.index_add_(0, corner, normals)
        length = torch.linalg.vector_norm(vertex_normals, dim=1)
        if bool((length <= 6e-12 * lumped).any()):
            raise ValueError("SPANGY curvature has an undefined vertex normal")
        curvature = ((self.matrix(k) @ (vertices - vertices.mean(0))) * vertex_normals).sum(1)
        curvature = curvature / (2 * lumped * length)
        k_abs = vertices.new_zeros(self.n).scatter_add_(0, self.row_ids, k.abs())
        # For linear triangles, M >= diag(M @ 1) / 4.
        upper_bound = float(4 * (k_abs / lumped).max())
        return k, m, lumped, curvature, float(mesh_area), upper_bound


def inverse_ritz(solver, mass, lumped, start, steps):
    # Estimate shifted-inverse eigenvalues in the trial basis and check their residuals.
    area = lumped.sum()
    v = start - lumped.dot(start) / area
    mv = (mass @ v[:, None]).squeeze(1)
    norm = torch.sqrt(v.dot(mv))
    v, mv = v / norm, mv / norm
    steps = min(steps, v.numel() - 1)
    basis = v.new_empty((steps, v.numel()))
    mass_basis = torch.empty_like(basis)
    diag = v.new_empty(steps)
    off = v.new_empty(steps)
    for i in range(steps):
        basis[i].copy_(v)
        mass_basis[i].copy_(mv)
        z = solver.solve(mv)
        z = z - lumped.dot(z) / area
        diag[i] = mv.dot(z)
        q, mq = basis[: i + 1], mass_basis[: i + 1]
        for _ in range(2):
            z = z - (mq @ z) @ q
        mz = (mass @ z[:, None]).squeeze(1)
        beta = torch.sqrt(z.dot(mz).clamp_min(0))
        off[i] = beta
        if float(beta) < 1e-13 * max(1.0, abs(float(diag[i]))):
            diag, off = diag[: i + 1], off[: i + 1]
            break
        v, mv = z / beta, mz / beta
    projected = torch.diag(diag) + torch.diag(off[:-1], 1) + torch.diag(off[:-1], -1)
    values, vectors = torch.linalg.eigh(projected)
    residual = off[-1] * vectors[-1].abs()
    return values, residual


def band_cutoffs(solver, k, m, mass, lumped, area, upper_bound, steps):
    # Locate the first positive eigenvalue and the gaps that separate spectral bands.
    generator = torch.Generator(device=k.device).manual_seed(71593)
    start = torch.randn(len(lumped), dtype=k.dtype, device=k.device, generator=generator)
    initial_shift = -8.0 / area

    def factor(shift):
        solver.factor(k - shift * m)
        solver.info()

    def count_below(shift):
        # Negative eigenvalues of K - shift*M count the modes below the shift.
        factor(shift)
        return solver.negative_eigenvalues()

    factor(initial_shift)
    eig, error = inverse_ritz(solver, mass, lumped, start, steps)
    fundamental = initial_shift + 1 / float(eig[-1])
    if fundamental <= 0 or float(error[-1] / eig[-1].square()) > 1e-6 * fundamental:
        raise RuntimeError("First nonconstant Laplace–Beltrami mode did not converge")
    if count_below(fundamental * (1 - 2e-6)) != 1 or count_below(fundamental * (1 + 2e-6)) < 2:
        raise RuntimeError("Could not verify the first nonconstant Laplace–Beltrami mode")

    cuts = []
    for band in range(1, 7):
        target = fundamental * 4**band
        if target >= upper_bound:
            cuts.append((upper_bound, None))
            continue
        # Shift slightly away from the eigenvalue to avoid a singular solve.
        shift = target * (1 + 1e-10)
        count = count_below(shift)
        if count == len(lumped):
            cuts.append((upper_bound, None))
            continue
        eig, error = inverse_ritz(solver, mass, lumped, start, steps)
        negative = torch.nonzero(eig < 0).flatten()[:6]
        positive = torch.nonzero(eig > 0).flatten()[-6:]
        indices = torch.cat((negative, positive))
        pairs = torch.stack((shift + 1 / eig[indices], error[indices] / eig[indices].square()), 1)
        modes = [(value, err) for value, err in sorted(pairs.tolist()) if value > 0]
        lo = [pair for pair in modes if pair[0] < target]
        hi = [pair for pair in modes if pair[0] >= target]
        if not lo or not hi:
            raise RuntimeError(f"Could not bracket the SPANGY B{band} edge")
        right = hi[0]
        if math.sqrt(target) - math.sqrt(lo[-1][0]) < math.sqrt(right[0]) - math.sqrt(target):
            right = lo.pop()
            # Keep repeated eigenvalues in the same band.
            while lo and right[0] - lo[-1][0] <= 1e-9 * target:
                right = lo.pop()
        if not lo:
            left = (0.0, 0.0)
        else:
            left = lo[-1]
        cut = (left[0] + right[0]) / 2
        gap = min(cut - left[0] - left[1], right[0] - right[1] - cut)
        if gap <= 0 or max(left[1], right[1]) > 0.05 * gap:
            raise RuntimeError(f"Eigenvalues near the SPANGY B{band} boundary did not converge")
        safe_gap = gap / 2
        if count_below(cut - safe_gap) != count_below(cut + safe_gap):
            raise RuntimeError(f"Could not verify the spectral gap at the SPANGY B{band} edge")
        cuts.append((cut, safe_gap))
    if any(b[0] < a[0] for a, b in zip(cuts, cuts[1:])):
        raise RuntimeError("SPANGY band boundaries were out of order")
    return fundamental, cuts


def zolotarev(epsilon, degree, device):
    # Build the rational sign approximation and estimate its error on a grid.
    # Guttel et al. (2015), doi:10.1137/140980090, Theorem 4.1.
    a, b = 1.0, epsilon
    ratios = []
    while abs(a - b) > 4e-16 * a:
        next_a = (a + b) / 2
        ratios.append((a - b) / (2 * next_a))
        a, b = next_a, math.sqrt(a * b)
    j = torch.arange(1, 2 * degree, device=device, dtype=torch.float64)
    near = torch.minimum(j, 2 * degree - j)
    angle = (2 ** len(ratios) * math.pi / (4 * degree)) * near
    for ratio in reversed(ratios):
        angle = (angle + torch.asin(ratio * torch.sin(angle))) / 2
    t = torch.tan(angle).square()
    c = torch.where(j <= degree, epsilon**2 * t, 1 / t)
    pole, zeros = c[::2], c[1::2]
    denominator = (pole[:, None] - pole[None, :]).abs()
    denominator.fill_diagonal_(1)
    residue = ((pole[:, None] - zeros[None, :]).abs().log().sum(1) - denominator.log().sum(1)).exp()
    grid = torch.linspace(math.log(epsilon), 0, 2049, device=device, dtype=pole.dtype).exp()
    response = grid * ((grid[:, None].square() + pole).reciprocal() @ residue)
    smallest, largest = response.amin(), response.amax()
    scale = 2 / (smallest + largest)
    return pole.sqrt(), scale * residue, float((largest - smallest) / (largest + smallest))


def cumulative_power(solver, k, m, rhs, total, cut, gap, tolerance):
    # Shifted sparse solves estimate the curvature power below this cutoff.
    # Map the spectrum with y = (lambda - cut) / (lambda + cut).
    for degree in (8, 12, 16, 20, 28, 40):
        offset, weights, error = zolotarev(gap / (2 * cut + gap), degree, k.device)
        if error < tolerance:
            break
    else:
        raise RuntimeError("SPANGY spectral projector could not reach its requested tolerance")
    scaled = 1 + 1j * offset
    shifts = cut * scaled.conj() / scaled
    response = torch.empty_like(shifts)
    rhs_complex = rhs.to(shifts.dtype)
    for index, shift in enumerate(shifts.unbind()):
        solver.factor(k - shift * m)
        response[index] = torch.dot(rhs_complex, solver.solve(rhs_complex))
    solver.info()
    transformed = ((total + (cut + shifts) * response) / scaled).real.contiguous()
    return 0.5 * (total - weights.dot(transformed)), error


class Spangy:
    def __init__(self, api, topology, steps=32, tolerance=3e-7):
        self.topology, self.steps, self.tolerance = topology, steps, tolerance
        self.real = SparseSolver(api, topology.rows, topology.cols)
        try:
            self.complex = SparseSolver(api, topology.rows, topology.cols, complex_values=True)
        except Exception:
            self.real.close()
            raise

    def close(self):
        self.complex.close()
        self.real.close()

    @torch.inference_mode()
    def measure(self, vertices):
        k, m, lumped, curvature, area, upper = self.topology.assemble(vertices)
        mass = self.topology.matrix(m)
        mean = lumped.dot(curvature) / lumped.sum()
        constant = mean.square() * lumped.sum()
        centered = curvature - mean
        rhs = (mass @ centered[:, None]).squeeze(1)
        energy = centered.dot(rhs)
        try:
            fundamental, edges = band_cutoffs(
                self.real, k, m, mass, lumped, area, upper, self.steps
            )
        except RuntimeError:
            if self.steps >= 128:
                raise
            fundamental, edges = band_cutoffs(
                self.real, k, m, mass, lumped, area, upper, max(64, 2 * self.steps)
            )
        self.real.info()
        cumulative = [energy.new_zeros(())]
        errors = []
        for cutoff, gap in edges:
            if gap is None:
                value, error = energy, 0.0
            else:
                value, error = cumulative_power(
                    self.complex, k, m, rhs, energy, cutoff, gap, self.tolerance
                )
            cumulative.append(value)
            errors.append(error)
        # Adjacent cumulative powers give the power in each individual band.
        power = torch.cat((constant[None], torch.diff(torch.stack(cumulative))))
        total = float(energy + constant)
        if (
            not math.isfinite(total)
            or total <= 0
            or not bool(torch.isfinite(power).all())
            or float(power.min()) < -2 * self.tolerance * total
        ):
            raise RuntimeError("Spectral integration produced invalid band power")
        powers = power.clamp_min(0).tolist()
        return {
            "surface_area": area,
            "lambda1": fundamental,
            "total_folding_power": total,
            "captured_power_fraction": sum(powers) / total,
            "projector_sign_error": max(errors),
            "bands": powers,
            "band_cutoffs": [edge[0] for edge in edges],
        }
