"""Configuration for FastEDGS."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple, Union


@dataclass
class FastEDGSConfig:
    """All knobs of FastEDGS. Defaults reproduce the EDGS defaults."""

    # ---- EDGS parameters (same meaning / defaults as in EDGS) -------------------------
    points: int = 100_000            # EXACT number of final points (valid points only, after the EDGS error filter)
    num_refs: Optional[int] = None   # reference views: None = every view; an int selects that many by K-means (EDGS: 96)
    nns_per_ref: int = 2             # neighbour views per reference view
    proj_err_tolerance: float = 0.01 # max (L1, NDC units) reprojection error of a valid point
    scaling_factor: float = 0.001    # gaussian scale = distance(point, ref camera) * scaling_factor
    scale_multiplier: float = 0.5    # extra factor on the scale (0.5 reproduces `my_export_edgs.py`)
    roma_model: str = "outdoors"     # "outdoors" | "indoors"
    znear: float = 0.01              # only used by the legacy EDGS triangulation (see below)
    zfar: float = 100.0

    # ---- behaviour switches ------------------------------------------------------------
    # "edgs"  : bit-for-bit the linear system EDGS builds (denominator = clip-space z row of the
    #           3DGS full_proj matrix; slightly biased towards the camera, ~znear). Default so that
    #           results stay equivalent to EDGS.
    # "exact" : standard DLT with the clip-space w row (true perspective division).
    triangulation: str = "edgs"
    oversample: float = 1.1          # per-reference quota = points / n_refs * oversample valid points before the final random
                                     # subsampling to exactly `points`; more rounds are drawn automatically if needed
    max_rounds: int = 8              # extra passes over the references if the quota was not reached
    seed: int = 0                    # makes K-means + sampling reproducible

    # ---- speed / hardware --------------------------------------------------------------
    device: str = "cuda"             # main device
    devices: Optional[List[str]] = None   # optional extra GPUs, e.g. ["cuda:0", "cuda:1"] (RoMa data-parallel)
    pair_batch_size: int = 16         # image pairs per RoMa forward pass
    cache_device: Optional[str] = None    # where RoMa warps are cached (default: `device`; "cpu" saves VRAM)
    coarse_res: Optional[Union[int, Tuple[int, int]]] = None  # None -> RoMa default (560)
    use_custom_corr: Union[bool, str] = "auto"  # "auto": use fused local_corr if installed, else pure torch

    # ---- image loading (only used when FastEDGS loads images itself) --------------------
    max_width: Optional[int] = 1600  # like 3DGS' default `resolution=-1` downscale; None disables
    verbose: bool = True

    def to_dict(self):
        return asdict(self)
