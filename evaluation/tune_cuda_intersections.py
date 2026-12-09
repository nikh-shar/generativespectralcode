# Find triangle intersections on CUDA and count unique flagged faces.

import torch


def dot(a, b):
    return (a * b).sum(dim=-1)


def segment_triangle(origin, end, triangle, length_epsilon, interior=False):
    # The caller chooses whether contact at an edge counts as an intersection.
    edge1 = triangle[..., 1, :] - triangle[..., 0, :]
    edge2 = triangle[..., 2, :] - triangle[..., 0, :]
    ray = end - origin
    p = torch.linalg.cross(ray, edge2)
    d = dot(edge1, p)
    cutoff = length_epsilon * torch.linalg.vector_norm(torch.linalg.cross(edge1, edge2), dim=-1)
    usable = d.abs() > cutoff
    inv = torch.where(usable, d, 1).reciprocal()
    rel = origin - triangle[..., 0, :]
    u = dot(rel, p) * inv
    q = torch.linalg.cross(rel, edge1)
    v = dot(ray, q) * inv
    t = dot(edge2, q) * inv
    if interior:
        included = (u > 1e-7) & (v > 1e-7) & (u + v < 1)
    else:
        included = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    return usable & included & (t >= -1e-9) & (t <= 1 + 1e-9)


def coplanar_overlap(a, b, normals, eps):
    # Coplanar triangles need a separate overlap test using separating axes.
    edge = torch.cat((a.roll(-1, dims=1) - a, b.roll(-1, dims=1) - b), dim=1)
    axes = torch.linalg.cross(edge, normals[:, None, :])
    scale = torch.linalg.vector_norm(axes, dim=-1)
    ap = (a - a[:, :1]) @ axes.transpose(1, 2)
    bp = (b - a[:, :1]) @ axes.transpose(1, 2)
    proven_disjoint = (ap.amax(dim=1) + eps * scale < bp.amin(dim=1)) | (
        bp.amax(dim=1) + eps * scale < ap.amin(dim=1)
    )
    return ~proven_disjoint.any(dim=1)


def intersect_pairs(xyz, faces, first, second, eps):
    # Shared vertices and edges need special handling to avoid flagging normal adjacency.
    a, b = xyz[first], xyz[second]
    shared = faces[first, :, None] == faces[second, None, :]
    n_shared = shared.sum(dim=(1, 2))
    result = n_shared == 3
    free = n_shared == 0
    free_a, free_b = a[free], b[free]
    normal_a = torch.linalg.cross(free_a[:, 1] - free_a[:, 0], free_a[:, 2] - free_a[:, 0])
    normal_b = torch.linalg.cross(free_b[:, 1] - free_b[:, 0], free_b[:, 2] - free_b[:, 0])
    ac = dot(free_a - free_b[:, :1], normal_b[:, None])
    bc = dot(free_b - free_a[:, :1], normal_a[:, None])
    eb = eps * torch.linalg.vector_norm(normal_b, dim=1)
    ea = eps * torch.linalg.vector_norm(normal_a, dim=1)
    straddle = (
        (ac.amin(dim=1) <= eb)
        & (ac.amax(dim=1) >= -eb)
        & (bc.amin(dim=1) <= ea)
        & (bc.amax(dim=1) >= -ea)
    )
    a0, b0 = free_a[straddle], free_b[straddle]
    hit = segment_triangle(a0, a0.roll(-1, dims=1), b0[:, None], eps).any(dim=1) | segment_triangle(
        b0, b0.roll(-1, dims=1), a0[:, None], eps
    ).any(dim=1)
    planar = (ac[straddle].abs().amax(dim=1) <= eb[straddle]) & (
        bc[straddle].abs().amax(dim=1) <= ea[straddle]
    )
    hit[planar] |= coplanar_overlap(a0[planar], b0[planar], normal_a[straddle][planar], eps)
    straddle[straddle.clone()] = hit
    result[free] = straddle

    one = n_shared == 1
    a0, b0 = a[one], b[one]
    shared = shared[one]
    ra = shared.any(dim=2).long().argmax(dim=1)
    rb = shared.any(dim=1).long().argmax(dim=1)
    ii = torch.arange(len(ra), device=a.device)
    shared_point = a0[ii, ra]
    # Ordinary contact at the shared vertex or triangle boundary is allowed.
    test_a = segment_triangle(
        (a0[ii, (ra + 1) % 3] + shared_point) / 2,
        (a0[ii, (ra + 2) % 3] + shared_point) / 2,
        b0,
        eps,
        True,
    )
    test_b = segment_triangle(
        (b0[ii, (rb + 1) % 3] + shared_point) / 2,
        (b0[ii, (rb + 2) % 3] + shared_point) / 2,
        a0,
        eps,
        True,
    )
    result[one] = test_a | test_b
    return result


def spread_rows(counts):
    # Expand counts into owner rows and local offsets; [2,1] gives [0,0,1] and [0,1,0].
    offsets = counts.cumsum(0) - counts
    rows = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    positions = torch.arange(len(rows), device=counts.device) - offsets[rows]
    return rows, positions


@torch.inference_mode()
def crossing_pairs(vertices, faces):
    # A spatial grid limits the number of triangle pairs that need intersection tests.
    if vertices.device.type != "cuda" or faces.device != vertices.device:
        raise ValueError("Intersection measurements require CUDA tensors")
    xyz = vertices[faces].double()
    low, high = xyz.amin(1), xyz.amax(1)
    minimum, maximum = low.amin(0), high.amax(0)
    length = (maximum - minimum).amax()
    eps = float(length) * 1e-10
    cell_size = length / 44
    if cell_size <= 0:
        raise ValueError("Mesh has an empty bounding box")
    origin = minimum - 2 * eps
    starts = ((low - origin - eps) / cell_size).floor().long()
    stops = ((high - origin + eps) / cell_size).floor().long()
    step = stops.amax(0) + 1
    weights = torch.stack((step[1] * step[2], step[2], step.new_ones(())))
    dim = stops - starts + 1
    owner, local = spread_rows(dim.prod(dim=1))
    side = dim[owner, 2]
    stride = dim[owner, 1] * side
    offset = torch.stack((local // stride, (local % stride) // side, local % side), 1)
    cell_keys = dot(starts[owner] + offset, weights)
    sorted_keys, order = cell_keys.sort()
    owners = owner[order]
    _, counts = sorted_keys.unique_consecutive(return_counts=True)
    ends = torch.repeat_interleave(counts.cumsum(0), counts)
    pairs = []
    for first in range(0, len(owners), 32768):
        end = min(first + 32768, len(owners))
        index = torch.arange(first, end, device=vertices.device)
        left, right = spread_rows(ends[index] - index - 1)
        pair_start = left + first
        a, b = owners[pair_start], owners[pair_start + right + 1]
        a_first = dot(torch.maximum(starts[a], starts[b]), weights) == sorted_keys[pair_start]
        overlap = (torch.maximum(low[a], low[b]) <= torch.minimum(high[a], high[b]) + eps).all(
            dim=1
        )
        keep = a_first & overlap
        a, b = a[keep], b[keep]
        verified = intersect_pairs(xyz, faces, a, b, eps)
        pairs.append(torch.stack((a[verified], b[verified]), dim=1))
    return torch.cat(pairs, dim=0)


@torch.inference_mode()
def flagged(vertices, faces):
    # Count each flagged face once, even if it intersects several other faces.
    pairs = crossing_pairs(vertices, faces)
    selected = torch.zeros(len(faces), device=vertices.device, dtype=torch.bool)
    selected[pairs.flatten()] = True
    return selected
