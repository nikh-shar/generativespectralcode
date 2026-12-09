# Triangle-area loss, reference topology and OBJ reconstruction.

import torch

import numpy as np
from torch.nn.functional import smooth_l1_loss
from settings import check, valid_modes


class TriangleAreaLoss:
    def __init__(self, phi, faces, mean, scale, device):
        self.phi = torch.as_tensor(phi, dtype=torch.float32, device=device)
        self.faces = torch.as_tensor(faces, dtype=torch.long, device=device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.scale = torch.as_tensor(scale, dtype=torch.float32, device=device)

    def __call__(self, prediction, target, face_ids):
        face = self.faces[face_ids]
        # Reconstruct only the sampled edges by taking differences of basis rows.
        edges = torch.cat(
            (
                self.phi[face[:, 1]] - self.phi[face[:, 0]],
                self.phi[face[:, 2]] - self.phi[face[:, 0]],
            )
        )

        def crosses(x):
            # Area must be measured after returning to physical coordinates.
            raw = x * self.scale + self.mean
            projected = edges @ raw.transpose(0, 1).reshape(raw.shape[1], -1)
            a, b = projected.reshape(len(edges), len(x), 3).transpose(0, 1).chunk(2, dim=1)
            return torch.linalg.cross(a, b, dim=-1)

        with torch.no_grad():
            truth = crosses(target)
            target_size = truth.norm(dim=-1)
            eps = (target_size.mean(1, keepdim=True) * 1e-8).clamp_min(1e-15)
            valid = target_size > eps
            if not bool(valid.any(dim=1).all()):
                raise ValueError("No usable sampled target triangles for a subject.")
        predicted = crosses(prediction)
        size = predicted.norm(dim=-1)
        # Cross products give twice the area; the factor cancels in log differences.
        error = smooth_l1_loss(
            torch.log(size + eps), torch.log(target_size + eps), reduction="none", beta=0.25
        )
        return ((error * valid).sum(1) / valid.sum(1)).mean()


def write_obj(path, vertices, faces):
    # OBJ face indices start at one.
    with path.open("w", encoding="utf-8", newline="") as handle:
        for vertex in vertices:
            handle.write("v %.9g %.9g %.9g\n" % tuple(vertex))
        for face in faces + 1:
            handle.write("f %d %d %d\n" % tuple(face))


def validate_faces(faces, n_vertices):
    # A closed, consistently wound surface uses each edge twice in opposite directions.
    check(len(faces) > 0, "Expected a nonempty triangle mesh.")
    check(int(faces.min()) >= 0 and int(faces.max()) < n_vertices, "Triangle index out of range.")
    ends = faces.roll(-1, dims=1)
    edge_keys = torch.minimum(faces, ends) * n_vertices + torch.maximum(faces, ends)
    _, edge_ids, edge_counts = torch.unique(
        edge_keys.flatten(), return_inverse=True, return_counts=True
    )
    winding = torch.where(faces < ends, 1, -1).flatten()
    orientation = edge_counts.new_zeros(len(edge_counts)).scatter_add_(0, edge_ids, winding)
    check(
        not bool((faces == ends).any())
        and not bool((edge_counts != 2).any())
        and not bool(orientation.any()),
        "Expected a closed, consistently wound surface.",
    )
    check(
        len(torch.unique(faces)) == n_vertices, "Every vertex must belong to at least one triangle."
    )


class MeshReference:
    def __init__(self, reference_file, device):
        with np.load(reference_file, allow_pickle=False) as archive:
            check(
                {"phi", "mass", "faces"} <= set(archive.files),
                "reference.npz must contain phi, mass and faces.",
            )
            phi, mass, faces = archive["phi"], archive["mass"], archive["faces"]
        check(
            phi.ndim == 2
            and valid_modes(phi.shape[1])
            and phi.dtype.kind == "f"
            and np.isfinite(phi).all(),
            "Expected a finite reference eigenbasis with at least four modes.",
        )
        check(
            mass.shape == (len(phi),) and np.isfinite(mass).all() and (mass > 0).all(),
            "Invalid reference mass.",
        )
        check(
            faces.ndim == 2 and faces.shape[1] == 3 and faces.dtype.kind in "iu",
            "Invalid reference triangle array.",
        )
        self.phi = torch.as_tensor(phi, dtype=torch.float64, device=device)
        self.faces = torch.as_tensor(faces, dtype=torch.int64, device=device)
        validate_faces(self.faces, len(phi))

    def vertices(self, coefficients):
        raw = torch.as_tensor(coefficients, device=self.phi.device, dtype=self.phi.dtype)
        return self.phi @ raw
