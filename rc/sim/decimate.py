"""Cheap render-mesh decimation (vertex clustering) so 4 cameras x 300 steps fit the time budget.

Only used to replace the Menagerie mesh assets inside the compiled MockCell spec; files on disk are
untouched. Collision hulls of the 2F-85 are recomputed from the decimated vertices (same convex hull to
within the cell size).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in line.split()[1:]]
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0] - 1, idx[k] - 1, idx[k + 1] - 1])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def load_stl(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    if raw[:5].lower() == b"solid" and b"facet" in raw[:400]:
        pts = [list(map(float, ln.split()[1:4])) for ln in raw.decode(errors="ignore").splitlines()
               if ln.strip().startswith("vertex")]
        tri = np.asarray(pts, dtype=np.float64).reshape(-1, 3, 3)
    else:
        n = int(np.frombuffer(raw[80:84], dtype=np.uint32)[0])
        rec = np.frombuffer(raw[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
        tri = rec["v"].astype(np.float64)
    v = tri.reshape(-1, 3)
    uniq, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    return uniq, inv.reshape(-1, 3)


def cluster(verts: np.ndarray, faces: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    key = np.floor(verts / cell).astype(np.int64)
    _, rep, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    nv = int(inv.max()) + 1
    sums = np.zeros((nv, 3))
    np.add.at(sums, inv, verts)
    counts = np.bincount(inv, minlength=nv)[:, None]
    new_v = sums / counts
    f = inv[faces]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[ok]
    f = np.unique(np.sort(f, axis=1), axis=0, return_index=True)[1]
    f = inv[faces][ok][np.sort(f)]
    used = np.unique(f)
    remap = -np.ones(nv, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return new_v[used], remap[f]


def decimate_spec_meshes(spec, mesh_dirs: dict[str, Path], cell_m: float = 0.003, min_faces: int = 1500) -> int:
    """Swap large render meshes in `spec` for clustered copies. Meshes that also back a collision geom keep
    their original data; their visual geoms get a decimated "<name>_vis" copy, so physics is unchanged.
    Returns the number of faces removed from rendering."""
    users: dict[str, list] = {}
    for g in spec.geoms:
        if g.meshname:
            users.setdefault(g.meshname, []).append(g)
    removed = 0
    for mesh in list(spec.meshes):
        if not mesh.file or mesh.name not in users:
            continue
        prefix = "gripper/" if mesh.name.startswith("gripper/") else ""
        path = mesh_dirs[prefix] / Path(mesh.file).name
        if not path.exists():
            continue
        if path.suffix.lower() == ".obj":
            v, f = load_obj(path)
        elif path.suffix.lower() == ".stl":
            v, f = load_stl(path)
        else:
            continue
        if len(f) < min_faces:
            continue
        scale = np.asarray(mesh.scale, dtype=float)
        nv, nf = cluster(v, f, cell_m / (float(scale[0]) or 1.0))
        if len(nf) < 50:
            continue
        geoms = users[mesh.name]
        collides = any(g.contype or g.conaffinity for g in geoms)
        if collides:
            vis = spec.add_mesh(name=mesh.name + "_vis", scale=scale.tolist(),
                                uservert=nv.astype(np.float32).reshape(-1).tolist(),
                                userface=nf.astype(np.int32).reshape(-1).tolist())
            for g in geoms:
                if not (g.contype or g.conaffinity):
                    g.meshname = vis.name
        else:
            mesh.file = ""
            mesh.uservert = nv.astype(np.float32).reshape(-1).tolist()
            mesh.userface = nf.astype(np.int32).reshape(-1).tolist()
        removed += len(f) - len(nf)
    return removed
