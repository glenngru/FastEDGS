"""Minimal PLY writers (no extra dependencies)."""
from __future__ import annotations

import numpy as np

SH_C0 = 0.28209479177387814


def rgb_to_sh(rgb):
    return (rgb - 0.5) / SH_C0


def _write_ply(path, fields, arrays):
    n = len(arrays[0])
    dtype = np.dtype([(name, dt) for name, dt in fields])
    data = np.empty(n, dtype=dtype)
    for (name, _), arr in zip(fields, arrays):
        data[name] = arr
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property {_ply_type(dt)} {name}" for name, dt in fields]
    header += ["end_header\n"]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(data.tobytes())


def _ply_type(dt):
    return {"f4": "float", "u1": "uchar"}[np.dtype(dt).str[1:]]


def save_gaussians_ply(path, g):
    """Write a standard 3DGS PLY (SH degree 0). `g` is the dict returned by `gaussians()`."""
    xyz = g["xyz"].cpu().numpy().astype(np.float32)
    n = len(xyz)
    dc = g["features_dc"].cpu().numpy().reshape(n, 3).astype(np.float32)
    op = g["opacity"].cpu().numpy().reshape(n).astype(np.float32)
    sc = g["scaling"].cpu().numpy().reshape(n, 3).astype(np.float32)
    rot = g["rotation"].cpu().numpy().reshape(n, 4).astype(np.float32)
    zeros = np.zeros(n, np.float32)
    fields = [(k, "<f4") for k in ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
                                   "opacity", "scale_0", "scale_1", "scale_2",
                                   "rot_0", "rot_1", "rot_2", "rot_3"]]
    arrays = [xyz[:, 0], xyz[:, 1], xyz[:, 2], zeros, zeros, zeros, dc[:, 0], dc[:, 1], dc[:, 2],
              op, sc[:, 0], sc[:, 1], sc[:, 2], rot[:, 0], rot[:, 1], rot[:, 2], rot[:, 3]]
    _write_ply(path, fields, arrays)


def save_points_ply(path, p):
    xyz = p["xyz"].cpu().numpy().astype(np.float32)
    rgb = (p["rgb"].cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    _write_ply(path, fields, [xyz[:, 0], xyz[:, 1], xyz[:, 2], rgb[:, 0], rgb[:, 1], rgb[:, 2]])
