"""FastEDGS: fast, dependency-light re-implementation of the EDGS initialisation (CompVis/EDGS)."""
from __future__ import annotations

import os
import time
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import cameras as cam
from .config import FastEDGSConfig
from .geometry import clip_matrices, triangulate_pair
from .matcher import RomaPairMatcher, build_roma
from .result import FastEDGSResult


# --------------------------------------------------------------------------- view selection (same as EDGS)
def select_references(w2c: torch.Tensor, num_refs, nns_per_ref: int, seed: int):
    """Reference views + neighbour table [N,k].  num_refs=None (or >= N): every view is a reference.  Otherwise
    K-means over the flattened world-view matrices (as EDGS), reproducible through `seed`."""
    from scipy.cluster.vq import kmeans, vq
    from scipy.spatial.distance import cdist

    N = w2c.shape[0]
    flat = w2c.float().transpose(1, 2).reshape(N, -1)         # == 3DGS `world_view_transform.flatten()`
    if num_refs is None or num_refs >= N:
        refs = list(range(N))
    else:
        obs = flat.numpy()
        centers, _ = kmeans(obs, int(num_refs), seed=np.random.RandomState(seed))
        assign, _ = vq(obs, centers)
        refs = []
        for k in range(len(centers)):
            members = np.where(assign == k)[0]
            if len(members):
                refs.append(int(members[np.argmin(cdist([centers[k]], obs[members])[0])]))
        refs = sorted(set(refs))
    k = max(1, min(nns_per_ref, N - 1))
    d = torch.cdist(flat, flat)
    d.fill_diagonal_(float("inf"))
    nn = torch.topk(d, k, largest=False, dim=1).indices.numpy()
    return refs, nn


# --------------------------------------------------------------------------- per-reference stage
def prepare_reference(ctx, r, nns, cert_low, flow_low):
    """Up-sample the RoMa maps of reference `r` to image size, apply masks, build the sampling weights."""
    dev, H, W = ctx.device, ctx.H, ctx.W
    cert = F.interpolate(cert_low[:, None].to(dev), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    flow = F.interpolate(flow_low.to(dev), size=(H, W), mode="bilinear", align_corners=False)
    if ctx.masks is not None:
        cert = cert * ctx.masks[r].to(dev)                                          # source mask
        mB = ctx.masks[list(nns)].to(dev).float()[:, None]
        hit = F.grid_sample(mB, flow.permute(0, 2, 3, 1), mode="nearest", padding_mode="zeros", align_corners=False)[:, 0]
        cert = cert * (hit > 0.5)                                                   # target must land on the object
    weight = cert.max(0).values
    weight[weight > ctx.sample_thresh] = 1
    w = weight.reshape(-1)
    return SimpleNamespace(cert=cert, flow=flow, w=w, w0=w.clone())


def evaluate_samples(ctx, st, r, nns, good):
    """Triangulate the sampled pixels `good` (flat ids) against every neighbour and keep the best one per point.
    Returns ALL evaluated points (including those above the error tolerance) with a `valid` flag."""
    dev, H, W = ctx.device, ctx.H, ctx.W
    k = len(good)
    rows, cols = good // W, good % W
    kA = ctx.grid_full[:, rows, cols].T                                            # [k,2] (x,y) in [-1,1]
    kB = st.flow[:, :, rows, cols].permute(0, 2, 1)                                # [n,k,2]
    Xs, E1, E2 = [], [], []
    for j, nb in enumerate(nns):
        X, e1, e2 = triangulate_pair(ctx.M[r], ctx.M[int(nb)], kA, kB[j], ctx.den_row)
        Xs.append(X), E1.append(e1), E2.append(e2)
    E1, E2 = torch.stack(E1), torch.stack(E2)
    errs = torch.nan_to_num(torch.maximum(E1, E2), nan=float("inf"))
    best = errs.argmin(0)
    ar = torch.arange(k, device=dev)
    X = torch.stack(Xs)[best, ar]
    nns_t = torch.as_tensor(np.asarray(nns), device=dev)
    nb_best = nns_t[best]

    def pix(kp):   # EDGS: colour at round(continuous pixel position), clipped
        return (((H / 2) * (kp[:, 1] + 1)).round().long().clamp(0, H - 1),
                ((W / 2) * (kp[:, 0] + 1)).round().long().clamp(0, W - 1))

    kB_best = kB[best, ar]
    wh = torch.tensor([W, H], device=dev, dtype=torch.float32) / 2
    err = errs[best, ar]
    r1, c1 = pix(kA)
    r2, c2 = pix(kB_best)
    imgB = ctx.images[[int(n) for n in nns]].to(dev)                               # [n,3,H,W] uint8
    return {
        "xyz": X,
        "rgb1": ctx.images[r].to(dev)[:, r1, c1].T.float() / 255.0,
        "rgb2": imgB[best, :, r2, c2].float() / 255.0,
        "scale": torch.linalg.norm(ctx.centers[r] - X, dim=1) * ctx.scaling_factor,
        "reproj_error1": E1[best, ar], "reproj_error2": E2[best, ar], "reproj_error": err,
        "confidence": st.cert[best, rows, cols], "sampling_score": st.w0[good],
        "view1_id": torch.full((k,), int(r), device=dev), "view2_id": nb_best,
        "view1_xy": (kA + 1) * wh, "view2_xy": (kB_best + 1) * wh,
        "valid": torch.isfinite(err) & (err <= ctx.tol),
    }


def process_reference(ctx, r, nns, cert_low, flow_low, M, generator=None, samples=None):
    """EDGS-style single draw of M pixels (or the injected `samples`); returns every evaluated point + `valid` flag.
    Used by the tests / benchmark to compare with EDGS point by point."""
    st = prepare_reference(ctx, r, nns, cert_low, flow_low)
    if samples is None:
        k = min(M, int((st.w > 0).sum()))
        if k == 0:
            return None
        good = torch.multinomial(st.w, k, replacement=False, generator=generator)
    else:
        good = samples.to(ctx.device)
    return evaluate_samples(ctx, st, r, nns, good)


def collect_valid(ctx, r, nns, cert_low, flow_low, quota, generator, drawn=None):
    """Draw pixels of reference `r` (without replacement, EDGS weights) until `quota` valid points are found or the
    candidates run out.  Only valid points are returned.  `drawn`: flat ids already used in earlier passes."""
    st = prepare_reference(ctx, r, nns, cert_low, flow_low)
    if drawn is not None and len(drawn):
        st.w[drawn.to(ctx.device)] = 0
    parts, n_valid, n_drawn, new_ids = [], 0, 0, []
    while n_valid < quota:
        nnz = int((st.w > 0).sum())
        if nnz == 0:
            break
        y = max(n_valid / n_drawn, 0.05) if n_drawn else 1.0     # observed yield of this reference
        k = min(nnz, max(64, int(np.ceil((quota - n_valid) / y * 1.1))))
        good = torch.multinomial(st.w, k, replacement=False, generator=generator)
        st.w[good] = 0
        new_ids.append(good)
        out = evaluate_samples(ctx, st, r, nns, good)
        keep = out.pop("valid")
        parts.append({kk: v[keep] for kk, v in out.items()})
        n_valid += int(keep.sum())
        n_drawn += k
    ids = torch.cat(new_ids) if new_ids else torch.zeros(0, dtype=torch.long, device=ctx.device)
    return (parts and {kk: torch.cat([p[kk] for p in parts]) for kk in parts[0]}), ids, n_drawn


# --------------------------------------------------------------------------- public class
class FastEDGS:
    """
    edgs = FastEDGS(cfg)
    out  = edgs(intr, extr, imgs, masks=None, points=100_000, extr_dir="c2w", intr_conv="norm")
    out  = edgs(colmap_dir="scene", points=100_000, masks_folder="")        # "" -> search a `masks` folder
    out  = edgs(cameras=list_of_3dgs_cameras, points=100_000)
    out.gaussians() / out.points() / out.full() / out.save_gaussians(p) / out.save_points(p) / out.save_full(p)
    """

    def __init__(self, cfg: Optional[FastEDGSConfig] = None, roma_model=None, **overrides):
        self.cfg = cfg or FastEDGSConfig()
        for k, v in overrides.items():
            if not hasattr(self.cfg, k):
                raise TypeError(f"unknown config option {k}")
            setattr(self.cfg, k, v)
        self._model = roma_model
        self.last: Optional[FastEDGSResult] = None

    # ------------------------------------------------------------------ input handling
    def _resolve_views(self, intr, extr, imgs, masks, extr_dir, intr_conv, cam_convention,
                       colmap_dir, cameras, masks_folder, images_dir) -> cam.Views:
        cfg = self.cfg
        if colmap_dir is not None:
            views = cam.load_colmap(colmap_dir, images_dir, cfg.max_width,
                                    mask_dir=masks_folder if masks is None else None, verbose=cfg.verbose)
        elif cameras is not None:
            if masks_folder == "" and masks is None and not all(getattr(c, "object_mask", None) is not None for c in cameras):
                raise ValueError("masks_folder='' needs a colmap_dir; for camera objects pass an explicit folder")
            views = cam.views_from_gs_cameras(cameras, mask_dir=masks_folder or None if masks is None else None)
        else:
            if intr is None or extr is None or imgs is None:
                raise ValueError("pass (intr, extr, imgs), or colmap_dir=..., or cameras=...")
            names = [os.path.basename(str(p)) for p in imgs] if isinstance(imgs, (list, tuple)) and \
                all(isinstance(p, (str, os.PathLike)) for p in imgs) else None
            images = cam.to_uint8_chw(imgs)
            N, _, H, W = images.shape
            views = cam.Views(images=images, w2c=cam.parse_extrinsics(extr, extr_dir, cam_convention),
                              K=cam.parse_intrinsics(intr, N, H, W, intr_conv), names=names)
            if views.w2c.shape[0] != N:
                raise ValueError(f"{views.w2c.shape[0]} extrinsics for {N} images")
            if masks is None and masks_folder is not None:
                if names is None:
                    raise ValueError("masks_folder needs image file names; pass `imgs` as a list of paths")
                views.masks = cam.load_masks_from_dir(views, masks_folder, sorted({os.path.dirname(str(p)) for p in imgs}))
        if masks is not None:
            if isinstance(masks, (str, os.PathLike)):
                masks = cam.load_masks_from_dir(views, str(masks), [])
            else:
                masks = cam.stack_masks(masks, views.n, views.hw)
            views.masks = masks
        return views

    def _get_model(self):
        if self._model is None:
            devices = self.cfg.devices or [self.cfg.device]
            self._model = build_roma(self.cfg.roma_model, devices[0], self.cfg.coarse_res, self.cfg.use_custom_corr)
        return self._model

    # ------------------------------------------------------------------ main entry
    def __call__(self, intr=None, extr=None, imgs=None, masks=None, *, points: Optional[int] = None,
                 extr_dir: str = "w2c", intr_conv: str = "abs", cam_convention: str = "opencv",
                 colmap_dir=None, cameras=None, masks_folder=None, mask_dir=None, images_dir=None) -> FastEDGSResult:
        masks_folder = masks_folder if masks_folder is not None else mask_dir
        t0 = time.perf_counter()
        views = self._resolve_views(intr, extr, imgs, masks, extr_dir, intr_conv, cam_convention,
                                    colmap_dir, cameras, masks_folder, images_dir)
        res = self.run(views, points or self.cfg.points)
        res.meta["timings"]["load_inputs"] = time.perf_counter() - t0 - res.meta["timings"]["total"]
        self.last = res
        return res

    @torch.inference_mode()
    def run(self, views: cam.Views, points: int, return_context: bool = False):
        cfg = self.cfg
        T = {}
        t_start = time.perf_counter()
        devices = cfg.devices or [cfg.device]
        dev = torch.device(devices[0])
        N, (H, W) = views.n, views.hw
        if N < 2:
            raise ValueError("need at least two views")

        t = time.perf_counter()
        refs, nn = select_references(views.w2c, cfg.num_refs, cfg.nns_per_ref, cfg.seed)
        ordered = {(r, int(n)) for r in refs for n in nn[r]}
        T["select_views"] = time.perf_counter() - t

        t = time.perf_counter()
        model = self._get_model()
        matcher = RomaPairMatcher(model, views.images, devices, cfg.cache_device or devices[0],
                                  cfg.pair_batch_size, cfg.verbose)
        warps = matcher.compute(ordered)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        T["roma"] = time.perf_counter() - t

        t = time.perf_counter()
        h, w = next(iter(warps.values()))[0].shape
        gx = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=dev)[None].expand(h, w)
        gy = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=dev)[:, None].expand(h, w)
        grid_full = F.interpolate(torch.stack([gx, gy])[None], size=(H, W), mode="bilinear", align_corners=False)[0]
        if views.clip is not None:        # 3DGS cameras: use their own matrices untouched
            M, centers = views.clip.to(dev), views.centers.to(dev)
        else:
            M = clip_matrices(views.w2c, views.K, W, H, cfg.znear, cfg.zfar).to(dev)
            centers = torch.linalg.inv(views.w2c.double()).float()[:, :3, 3].to(dev)
        ctx = SimpleNamespace(
            device=dev, H=H, W=W, masks=views.masks, images=views.images, grid_full=grid_full, M=M, centers=centers,
            sample_thresh=matcher.sample_thresh, tol=cfg.proj_err_tolerance,
            scaling_factor=cfg.scaling_factor * cfg.scale_multiplier,
            den_row={"edgs": 2, "exact": 3}[cfg.triangulation])
        gen = torch.Generator(device=dev)
        gen.manual_seed(cfg.seed)

        def maps(r):
            nns = nn[r]
            return (nns, torch.stack([warps[(r, int(n))][0] for n in nns]), torch.stack([warps[(r, int(n))][1] for n in nns]))

        # Draw only until each reference delivered its share of *valid* points (the points EDGS would return),
        # top up in further rounds if needed, then subsample uniformly to exactly `points`.
        quota = int(np.ceil(points * cfg.oversample / len(refs)))
        valid_parts, drawn, n_drawn, rounds = {}, {r: None for r in refs}, 0, 0
        total_valid, active = 0, list(refs)
        while True:
            rounds += 1
            for r in active:
                nns, cert, flow = maps(r)
                got, ids, nd = collect_valid(ctx, r, nns, cert, flow, quota, gen, drawn[r])
                n_drawn += nd
                drawn[r] = ids if drawn[r] is None else torch.cat([drawn[r], ids])
                if got:
                    valid_parts.setdefault(r, []).append(got)
            total_valid = sum(len(p["xyz"]) for ps in valid_parts.values() for p in ps)
            if total_valid >= points or rounds >= cfg.max_rounds:
                break
            # refs without unused candidates simply return nothing in the next round
            active = list(refs)
            quota = int(np.ceil((points - total_valid) * cfg.oversample / len(active))) + 1
        if total_valid < points:
            raise AssertionError(
                f"only {total_valid} valid points (error <= {cfg.proj_err_tolerance}) could be found for points={points}, "
                f"even after sampling every usable pixel of all {len(refs)} reference views. Lower `points`, "
                f"raise `proj_err_tolerance`, or check cameras/masks.")
        data = {k: torch.cat([p[k] for r in refs for p in valid_parts.get(r, [])]) for k in next(iter(valid_parts.values()))[0]}
        if total_valid > points:
            keep = torch.randperm(total_valid, device=dev, generator=gen)[:points].sort().values
            data = {k: v[keep] for k, v in data.items()}
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        T["triangulate"] = time.perf_counter() - t
        T["total"] = time.perf_counter() - t_start
        meta = {"timings": T, "refs": refs, "neighbours": {r: nn[r].tolist() for r in refs},
                "matcher": {**matcher.n_planned, **matcher.stats}, "n_views": N, "image_hw": (H, W),
                "n_candidates_evaluated": n_drawn, "n_valid_before_subsampling": total_valid, "rounds": rounds,
                "config": cfg.to_dict()}
        if cfg.verbose:
            mp = meta["matcher"]
            print(f"[FastEDGS] {len(data['xyz'])} points | RoMa: {mp['ordered_pairs']} ordered pairs -> "
                  f"{mp['symmetric_runs']} symmetric + {mp['single_runs']} single runs | "
                  + " ".join(f"{k}={v:.2f}s" for k, v in T.items()))
        res = FastEDGSResult(data, cfg, meta)
        return (res, ctx, matcher, warps, refs, nn) if return_context else res
