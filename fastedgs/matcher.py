"""Batched RoMa inference with symmetric-warp caching.

EDGS runs RoMa once per (reference, neighbour) pair, re-encodes both images every time and only keeps the
A->B direction. Here
  * the set of required ordered pairs is planned first; pairs needed in *both* directions (very common, because
    reference views are neighbours of each other) are run once through `forward_symmetric`
    (one encoder pass, two decoder directions) and both warps are cached,
  * several pairs are processed per forward pass and every unique image of a batch is encoded only once
    (RoMa's `unique_images` batch API),
  * images are resized/normalised once per view, not once per pair,
  * batches can be spread over several GPUs.
The finest-scale RoMa output is post-processed exactly like EDGS' `compute_warp_and_confidence`.
"""
from __future__ import annotations

import copy
import inspect
import os
import sys
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def import_romatch():
    try:
        import romatch
    except ImportError:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for cand in (os.path.join(here, "submodules", "RoMa"), os.path.join(here, "RoMa")):
            if os.path.isdir(os.path.join(cand, "romatch")):
                sys.path.insert(0, cand)
                break
        import romatch
    return romatch


def build_roma(name: str, device, coarse_res=None, use_custom_corr="auto"):
    romatch = import_romatch()
    if use_custom_corr == "auto":
        try:
            import local_corr  # noqa: F401
            use_custom_corr = True
        except ImportError:
            use_custom_corr = False
            warnings.warn("`local_corr` (fused-local-corr) not found: RoMa uses its slower pure-PyTorch fallback.")
    ctor = romatch.roma_indoor if name in ("indoor", "indoors") else romatch.roma_outdoor
    params = inspect.signature(ctor).parameters
    kw = {"device": device}
    if coarse_res is not None and "coarse_res" in params:
        kw["coarse_res"] = coarse_res
    if "use_custom_corr" in params:
        kw["use_custom_corr"] = use_custom_corr
    model = ctor(**kw)
    model.upsample_preds = False  # EDGS works on the coarse (finest non-upsampled) RoMa output
    model.symmetric = False
    return model.eval()


class RomaPairMatcher:
    """Computes (certainty, flow) maps for ordered view pairs. Maps are at RoMa's native resolution."""

    def __init__(self, model, images_u8: torch.Tensor, devices: List[str], cache_device: str,
                 batch_size: int = 4, verbose: bool = False):
        self.images = images_u8                       # uint8 [N,3,H,W] (cpu)
        self.devices = [torch.device(d) for d in devices]
        self.cache_device = torch.device(cache_device)
        self.batch_size = max(1, batch_size)
        self.verbose = verbose
        self.hs, self.ws = model.h_resized, model.w_resized
        self.sample_thresh = model.sample_thresh
        self.models = [model]
        for d in self.devices[1:]:                    # replicas for multi-GPU data parallelism
            self.models.append(copy.deepcopy(model).to(d))
        self._small: Dict[int, torch.Tensor] = {}
        self._lock = threading.Lock()
        sig = inspect.signature(model.forward).parameters
        self._has_scale = "scale_factor" in sig
        try:
            self._has_unique = "unique_images" in inspect.getsource(model.extract_backbone_features)
        except (OSError, TypeError, AttributeError):
            self._has_unique = False
        self.stats = {"encoder_images": 0, "decoder_passes": 0}

    # ---------------------------------------------------------------- preprocessing (once per view)
    def _small_u8(self, i: int) -> torch.Tensor:
        with self._lock:
            t = self._small.get(i)
        if t is None:
            from romatch.utils.utils import TupleResize
            pil = Image.fromarray(self.images[i].permute(1, 2, 0).numpy())
            r = np.array(TupleResize((self.hs, self.ws))((pil,))[0], dtype=np.uint8)  # same bicubic resize as RoMa
            t = torch.from_numpy(r)
            with self._lock:
                self._small[i] = t
        return t

    def _normalised(self, i: int, device) -> torch.Tensor:
        x = self._small_u8(i).to(device).permute(2, 0, 1).float() / 255.0
        mean = torch.tensor(_MEAN, device=device).view(3, 1, 1)
        std = torch.tensor(_STD, device=device).view(3, 1, 1)
        return (x - mean) / std

    # ---------------------------------------------------------------- inference
    @torch.inference_mode()
    def _run_batch(self, k: int, pairs: List[Tuple[int, int]], symmetric: bool):
        model, dev = self.models[k], self.devices[k]
        uniq = sorted({v for p in pairs for v in p})
        pos = {v: j for j, v in enumerate(uniq)}
        x = torch.stack([self._normalised(v, dev) for v in uniq])
        ia = torch.tensor([pos[a] for a, _ in pairs], device=dev)
        ib = torch.tensor([pos[b] for _, b in pairs], device=dev)
        if self._has_unique:
            batch = {"unique_images": x, "im_AB_idx": torch.cat([ia, ib])}
            self.stats["encoder_images"] += len(uniq)
        else:
            batch = {"im_A": x[ia], "im_B": x[ib]}
            self.stats["encoder_images"] += 2 * len(pairs)
        kw = {"scale_factor": float(np.sqrt(self.hs * self.ws / 560.0 ** 2))} if self._has_scale else {}
        corresps = model.forward_symmetric(batch, **kw) if symmetric else model.forward(batch, **kw)
        self.stats["decoder_passes"] += (2 if symmetric else 1) * len(pairs)
        cert = corresps[1]["certainty"]
        flow = corresps[1]["flow"].float()
        if getattr(model, "attenuate_cert", False):
            low = F.interpolate(corresps[16]["certainty"], size=cert.shape[-2:], align_corners=False, mode="bilinear")
            cert = cert - 0.5 * low * (low < 0)
        cert = cert.float().sigmoid()[:, 0]           # [B,h,w]
        cd = self.cache_device
        out = {}
        P = len(pairs)
        for j, (a, b) in enumerate(pairs):
            out[(a, b)] = (cert[j].to(cd), flow[j].to(cd))
            if symmetric:                              # second half of the batch holds B->A
                out[(b, a)] = (cert[P + j].to(cd), flow[P + j].to(cd))
        return out

    def compute(self, ordered_pairs) -> Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]:
        """ordered_pairs: iterable of (a, b) meaning warp A->B is required."""
        need = set(ordered_pairs)
        both = sorted({(min(a, b), max(a, b)) for a, b in need if (b, a) in need and a != b})
        done = {p for ab in both for p in (ab, ab[::-1])}
        single = sorted(need - done)
        jobs = [(c, True) for c in _chunks(both, self.batch_size)] + [(c, False) for c in _chunks(single, self.batch_size)]
        self.n_planned = {"ordered_pairs": len(need), "symmetric_runs": len(both), "single_runs": len(single)}
        results = {}
        if len(self.models) == 1:
            for c, sym in jobs:
                results.update(self._run_batch(0, c, sym))
        else:
            with ThreadPoolExecutor(len(self.models)) as ex:
                futs = [ex.submit(self._run_batch, i % len(self.models), c, sym) for i, (c, sym) in enumerate(jobs)]
                for f in futs:
                    results.update(f.result())
        return results


def _chunks(lst, n):
    return [lst[i:i + n] for i in range(0, len(lst), n)]
