"""Camera geometry and batched two-view triangulation.

Conventions (identical to 3D Gaussian Splatting / EDGS):
  * keypoints are NDC-like coordinates in [-1, 1] (x right, y down), pixel centres at -1 + (2i+1)/W
  * `clip = M @ [X, 1]` with M = P_clip @ w2c (column-vector convention, OpenCV camera: x right, y down, z forward)
"""
from __future__ import annotations

import torch

EPS = 1e-4  # same epsilon EDGS adds to the perspective divisor


def clip_matrices(w2c: torch.Tensor, K: torch.Tensor, W: int, H: int, znear: float, zfar: float) -> torch.Tensor:
    """M = P @ w2c for every view; equals `full_proj_transform.T` of a 3DGS camera. Returns [N,4,4] float32."""
    w2c = w2c.double()
    K = K.double()
    N = w2c.shape[0]
    P = torch.zeros(N, 4, 4, dtype=torch.float64, device=w2c.device)
    P[:, 0, 0] = 2 * K[:, 0, 0] / W
    P[:, 0, 2] = 2 * K[:, 0, 2] / W - 1
    P[:, 1, 1] = 2 * K[:, 1, 1] / H
    P[:, 1, 2] = 2 * K[:, 1, 2] / H - 1
    P[:, 2, 2] = zfar / (zfar - znear)
    P[:, 2, 3] = -(zfar * znear) / (zfar - znear)
    P[:, 3, 2] = 1.0
    return (P @ w2c).float()


def _solve3(A, r):
    """Solve batched symmetric 3x3 systems A x = r by cofactors (no exceptions on singular input)."""
    a, b, c = A[:, 0, 0], A[:, 0, 1], A[:, 0, 2]
    d, e, f = A[:, 1, 0], A[:, 1, 1], A[:, 1, 2]
    g, h, i = A[:, 2, 0], A[:, 2, 1], A[:, 2, 2]
    c00, c01, c02 = e * i - f * h, -(d * i - f * g), d * h - e * g
    c10, c11, c12 = -(b * i - c * h), a * i - c * g, -(a * h - b * g)
    c20, c21, c22 = b * f - c * e, -(a * f - c * d), a * e - b * d
    det = a * c00 + b * c01 + c * c02
    r0, r1, r2 = r[:, 0], r[:, 1], r[:, 2]
    x0 = (c00 * r0 + c10 * r1 + c20 * r2) / det
    x1 = (c01 * r0 + c11 * r1 + c21 * r2) / det
    x2 = (c02 * r0 + c12 * r1 + c22 * r2) / det
    return torch.stack([x0, x1, x2], dim=1)


def triangulate_pair(Ma, Mb, ka, kb, den_row: int = 2):
    """Linear (DLT) triangulation of M correspondences between two views.

    Ma, Mb : [4,4] clip matrices (float32)      ka, kb : [M,2] keypoints in [-1,1]
    den_row: 2 -> EDGS' system (clip-z row as divisor), 3 -> exact (clip-w row).
    Solves the 4x3 least-squares problem of EDGS through its 3x3 normal equations in float64.
    Returns X [M,3] float32 and the per-view L1 reprojection errors e1, e2 [M] (float32, computed
    exactly like EDGS: divisor = clip-w + 1e-4).
    """
    rows = []
    for Mx, k in ((Ma, ka), (Mb, kb)):
        rows.append(Mx[0][None] - k[:, 0:1] * Mx[den_row][None])
        rows.append(Mx[1][None] - k[:, 1:2] * Mx[den_row][None])
    A = torch.stack(rows, dim=1).double()          # [M,4,4]
    Ar, b = A[..., :3], -A[..., 3]
    At = Ar.transpose(1, 2)
    X = _solve3(At @ Ar, (At @ b.unsqueeze(-1)).squeeze(-1)).float()
    Xh = torch.cat([X, torch.ones_like(X[:, :1])], dim=1)

    def err(Mx, k):
        clip = Xh @ Mx.T
        p = clip[:, :2] / (EPS + clip[:, 3:4])
        return (p - k).abs().sum(1)

    return X, err(Ma, ka), err(Mb, kb)
