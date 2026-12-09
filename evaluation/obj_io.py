# Read exported OBJ coordinates and check the expected face layout.

import numpy as np


def read_exported_obj(path, reference_faces, n_vertices):
    # Exports must retain the reference face order as well as valid coordinates.
    vertices, faces = [], []
    with path.open(encoding="ascii") as handle:
        for line in handle:
            fields = line.split()
            if not fields or fields[0] not in ("v", "f"):
                continue
            if len(fields) != 4:
                raise ValueError(f"Expected XYZ vertices and triangular faces in {path}")
            if fields[0] == "v":
                vertices.append(tuple(map(float, fields[1:])))
            else:
                faces.append(tuple(int(index) - 1 for index in fields[1:]))
    xyz = np.asarray(vertices, dtype=np.float64)
    if xyz.shape != (n_vertices, 3) or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid vertex coordinates in {path}")
    if not np.array_equal(faces, reference_faces):
        raise ValueError(f"Faces differ from the export's reference triangulation in {path}")
    return xyz
