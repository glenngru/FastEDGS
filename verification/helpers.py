"""Helpers for the verification suite: synthetic scene with exact correspondences, a fake RoMa that returns the
ground-truth warps, a random-weight real RoMa (for plumbing tests without downloads) and 3DGS-like mock cameras."""
from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fastedgs.matcher import import_romatch  # noqa: E402

import_romatch()


# ----------------------------------------------------------------------------- 3DGS-like camera
def gs_projection(znear, zfar, fovx, fovy):
    """Verbatim 3DGS getProjectionMatrix (column-vector convention, returned *before* the transpose)."""
    tx, ty = math.tan(fovx / 2), math.tan(fovy / 2)
    top, bottom, right, left = ty * znear, -ty * znear, tx * znear, -tx * znear
    P = torch.zeros(4, 4)
    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


class MockCamera:
    """Exposes the attributes of a 3DGS `Camera` that EDGS (and FastEDGS' camera path) use."""

    def __init__(self, image_u8, w2c, fx, fy, mask=None, name="cam", znear=0.01, zfar=100.0):
        _, H, W = image_u8.shape
        self.image_name, self.image_width, self.image_height = name, W, H
        self.original_image = image_u8.float() / 255.0                          # 3DGS: PIL -> /255
        self.FoVx, self.FoVy = 2 * math.atan(W / (2 * fx)), 2 * math.atan(H / (2 * fy))
        self.world_view_transform = w2c.float().T.contiguous()
        proj = gs_projection(znear, zfar, self.FoVx, self.FoVy).T
        self.full_proj_transform = self.world_view_transform.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
        self.camera_center = torch.inverse(self.world_view_transform)[3, :3]
        self.object_mask = None if mask is None else mask.float()

    def to(self, device):
        """Like 3DGS, keep the geometry tensors on the compute device (the image stays where it is)."""
        for k in ("world_view_transform", "full_proj_transform", "camera_center", "object_mask"):
            v = getattr(self, k)
            if v is not None:
                setattr(self, k, v.to(device))
        return self


# ----------------------------------------------------------------------------- synthetic scene
class SphereScene:
    """A textured unit sphere seen by `n` cameras on a ring (OpenCV convention). Provides exact matches."""

    def __init__(self, n=8, H=96, W=128, f=120.0, radius=4.0, seed=0):
        self.n, self.H, self.W, self.f = n, H, W, f
        self.c0 = torch.tensor([0.1, -0.05, 0.0], dtype=torch.float64)
        self.r = 1.0
        rng = np.random.RandomState(seed)
        c2w = []
        for i in range(n):
            az, el = 2 * math.pi * i / n + 0.1, math.radians(15 + 20 * (i % 2)) + 0.02 * rng.randn()
            pos = radius * torch.tensor([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)], dtype=torch.float64)
            fwd = -pos / pos.norm()
            up = torch.tensor([0, 1.0, 0], dtype=torch.float64)
            down = -(up - (up @ fwd) * fwd)
            down = down / down.norm()
            right = torch.linalg.cross(down, fwd)
            T = torch.eye(4, dtype=torch.float64)
            T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = right, down, fwd, pos
            c2w.append(T)
        self.c2w = torch.stack(c2w)
        self.w2c = torch.linalg.inv(self.c2w)
        self.K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]], dtype=torch.float64).expand(n, 3, 3).clone()
        self.images, self.masks = self._render()

    def rays(self, i, xn, yn):
        """World rays of view i through normalised coordinates (xn, yn) (any shape)."""
        u, v = (xn + 1) * self.W / 2, (yn + 1) * self.H / 2
        d = torch.stack([(u - self.W / 2) / self.f, (v - self.H / 2) / self.f, torch.ones_like(u)], -1).double()
        R, o = self.c2w[i, :3, :3], self.c2w[i, :3, 3]
        return o, d @ R.T

    def hit(self, o, d):
        oc = o - self.c0
        b = (d * oc).sum(-1)
        disc = b * b - (d * d).sum(-1) * ((oc * oc).sum() - self.r ** 2)
        ok = disc > 0
        t = (-b - torch.sqrt(disc.clamp_min(0))) / (d * d).sum(-1)
        ok &= t > 0
        return ok, o + t[..., None] * d

    def _render(self):
        ys, xs = torch.meshgrid(torch.arange(self.H), torch.arange(self.W), indexing="ij")
        xn, yn = (xs + 0.5) * 2 / self.W - 1, (ys + 0.5) * 2 / self.H - 1
        imgs, masks = [], []
        for i in range(self.n):
            o, d = self.rays(i, xn.double(), yn.double())
            ok, P = self.hit(o, d)
            tex = 0.5 + 0.5 * torch.sin(torch.stack([7 * P[..., 0] + 3 * P[..., 1], 9 * P[..., 1] + 2 * P[..., 2],
                                                     8 * P[..., 2] - 4 * P[..., 0]], -1) + 1.0)
            img = torch.where(ok[..., None], tex, torch.full_like(tex, 0.12))
            imgs.append((img.permute(2, 0, 1).float() * 255).round().clamp(0, 255).to(torch.uint8))
            masks.append(ok)
        return torch.stack(imgs), torch.stack(masks)

    def warp(self, a, b, xn, yn, noise=0.0, seed=0):
        """Ground-truth a->b flow (normalised) and visibility for cells (xn, yn)."""
        o, d = self.rays(a, xn.double(), yn.double())
        ok, P = self.hit(o, d)
        Pc = P @ self.w2c[b, :3, :3].T + self.w2c[b, :3, 3]
        ub = self.f * Pc[..., 0] / Pc[..., 2] + self.W / 2
        vb = self.f * Pc[..., 1] / Pc[..., 2] + self.H / 2
        fx, fy = 2 * ub / self.W - 1, 2 * vb / self.H - 1
        normal = (P - self.c0) / self.r
        to_cam = self.c2w[b, :3, 3] - P
        vis = ok & ((normal * to_cam).sum(-1) > 0) & (Pc[..., 2] > 0) & (fx.abs() < 1) & (fy.abs() < 1)
        flow = torch.stack([fx, fy]).float()
        if noise:
            g = torch.Generator().manual_seed(seed)
            flow = flow + noise * torch.randn(flow.shape, generator=g)
        return flow, vis

    def mock_cameras(self, with_masks=False):
        return [MockCamera(self.images[i], self.w2c[i], self.f, self.f, self.masks[i] if with_masks else None, f"{i:03d}")
                for i in range(self.n)]


class FakeRoma(torch.nn.Module):
    """Stands in for RoMa: returns ground-truth correspondences of a `SphereScene`.
    Pair identity is recovered from the (resized + normalised) input images, exactly what the real model receives."""

    def __init__(self, scene: SphereScene, hs=56, ws=56, noise=0.0, logit=6.0):
        super().__init__()
        from romatch.utils.utils import get_tuple_transform_ops
        from PIL import Image
        self.scene, self.h_resized, self.w_resized, self.noise, self.logit = scene, hs, ws, noise, logit
        self.sample_thresh, self.attenuate_cert, self.upsample_preds, self.symmetric = 0.05, False, False, False
        tf = get_tuple_transform_ops(resize=(hs, ws), normalize=True)
        self.registry = torch.stack([tf((Image.fromarray(scene.images[i].permute(1, 2, 0).numpy()),))[0] for i in range(scene.n)])
        self.xn = (-1 + (2 * torch.arange(ws) + 1) / ws)[None].expand(hs, ws)
        self.yn = (-1 + (2 * torch.arange(hs) + 1) / hs)[:, None].expand(hs, ws)
        self.calls = []

    def _ids(self, x):
        d = ((self.registry[None] - x.cpu()[:, None]) ** 2).flatten(2).sum(-1)
        assert float(d.min(1).values.max()) < 1e-2, "FakeRoma could not identify an input image"
        return d.argmin(1).tolist()

    def _pairs(self, batch):
        if "unique_images" in batch:
            ids = self._ids(batch["unique_images"])
            idx = batch["im_AB_idx"].tolist()
            P = len(idx) // 2
            return [(ids[i], ids[j]) for i, j in zip(idx[:P], idx[P:])]
        return list(zip(self._ids(batch["im_A"]), self._ids(batch["im_B"])))

    def _out(self, pairs):
        c, f = [], []
        for a, b in pairs:
            flow, vis = self.scene.warp(a, b, self.xn, self.yn, self.noise, seed=1000 * a + b)
            c.append(torch.where(vis, self.logit, -self.logit)[None])
            f.append(flow)
        dev = torch.device("cpu")
        return {1: {"certainty": torch.stack(c).float(), "flow": torch.stack(f)},
                16: {"certainty": torch.zeros(len(pairs), 1, 4, 4)}}

    def extract_backbone_features(self, batch):  # "unique_images" -> advertises batch-API support to FastEDGS
        raise NotImplementedError

    def forward(self, batch, batched=True, upsample=False, scale_factor=1):
        pairs = self._pairs(batch)
        self.calls.append(("fwd", len(pairs)))
        return self._out(pairs)

    def forward_symmetric(self, batch, batched=True, upsample=False, scale_factor=1):
        pairs = self._pairs(batch)
        self.calls.append(("sym", len(pairs)))
        return self._out(pairs + [(b, a) for a, b in pairs])

    def to_pixel_coordinates(self, coords, H_A, W_A, H_B=None, W_B=None):  # same as RegressionMatcher
        kA, kB = coords[..., :2], coords[..., 2:]
        f = lambda c, H, W: torch.stack((W / 2 * (c[..., 0] + 1), H / 2 * (c[..., 1] + 1)), axis=-1)
        return f(kA, H_A, W_A), f(kB, H_B, W_B)


def random_real_roma(res=56):
    """A *real* RegressionMatcher with random weights (no downloads) for testing the batching/caching plumbing."""
    import_romatch()
    from romatch.models.model_zoo import roma_outdoor
    orig = torch.nn.Module.load_state_dict
    torch.nn.Module.load_state_dict = lambda self, *a, **k: None
    try:
        torch.manual_seed(0)
        m = roma_outdoor(device="cpu", weights={}, dinov2_weights={}, coarse_res=res, upsample_res=res,
                         use_custom_corr=False, upsample_preds=False)
    finally:
        torch.nn.Module.load_state_dict = orig
    m.upsample_preds, m.symmetric = False, False
    return m.eval()
