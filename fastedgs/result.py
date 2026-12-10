"""Result container returned by FastEDGS."""
from __future__ import annotations

import torch

from .io import rgb_to_sh, save_gaussians_ply, save_points_ply


class FastEDGSResult:
    """Holds the final points (all tensors on CPU, exactly `points` entries) and exports them in several formats.

    full() keys (N = number of points):
      xyz [N,3]               triangulated world position
      rgb1, rgb2 [N,3]        colour in [0,1] at the match in view 1 / view 2
      scale [N]               gaussian scale (isotropic): |xyz - camera_center(view1)| * scaling_factor * scale_multiplier
      reproj_error1/2 [N]     L1 reprojection error (NDC units) of the point in view 1 / view 2
      reproj_error [N]        max of both = EDGS' selection / filter criterion (always <= proj_err_tolerance)
      confidence [N]          RoMa certainty (sigmoid, after masking) of the selected view-1 -> view-2 match
      sampling_score [N]      weight that drove the multinomial sampling (max certainty over neighbours, 1 above RoMa's sample_thresh)
      view1_id, view2_id [N]  reference view and the neighbour view that gave the best triangulation
      view1_xy, view2_xy [N,2] pixel coordinates (x, y) of the match in both views (pixel-edge convention, 0..W / 0..H)
    """

    def __init__(self, data: dict, cfg, meta: dict):
        self._d = {k: v.cpu() if torch.is_tensor(v) else v for k, v in data.items()}
        self.cfg = cfg
        self.meta = meta

    def __len__(self):
        return len(self._d["xyz"])

    def full(self) -> dict:
        return dict(self._d)

    def points(self) -> dict:
        return {"xyz": self._d["xyz"], "rgb": self._d["rgb1"]}

    def gaussians(self) -> dict:
        """3DGS-ready parameters (SH degree 0). `opacity`/`scaling` are pre-activation (logit / log) like in 3DGS."""
        d, n = self._d, len(self)
        scale = d["scale"].clamp_min(1e-20)
        return {
            "xyz": d["xyz"],
            "rgb": d["rgb1"],
            "features_dc": rgb_to_sh(d["rgb1"]).unsqueeze(1),                        # [N,1,3]
            "opacity": torch.zeros(n, 1),                                           # logit 0 = opacity 0.5 (as EDGS)
            "scaling": torch.log(scale).unsqueeze(1).repeat(1, 3),                   # log-scale [N,3]
            "scale": scale.unsqueeze(1).repeat(1, 3),                                # activated scale [N,3]
            "rotation": torch.tensor([1.0, 0, 0, 0]).repeat(n, 1),                   # identity quaternion (w,x,y,z)
        }

    def save_gaussians(self, ply_path):
        save_gaussians_ply(ply_path, self.gaussians())

    def save_points(self, ply_path):
        save_points_ply(ply_path, self.points())

    def save_full(self, pt_path):
        torch.save({**self._d, "meta": self.meta}, pt_path)
