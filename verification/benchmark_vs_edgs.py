"""Equivalence + speed comparison of FastEDGS against the original EDGS algorithm on a real scene (GPU).

    python verification/benchmark_vs_edgs.py --colmap_dir /path/to/scene [--masks_folder ""] \
        --points 100000 --nns_per_ref 2 --device cuda:0 --repeats 2

Needs: torch + RoMa (submodules/RoMa) + weights (downloaded automatically by RoMa). It does NOT need 3DGS: the original
EDGS functions are used through `reference_edgs.py` (verbatim copy) with lightweight 3DGS-like camera objects.

What is reported
  1. identical reference views / neighbours (same seed)
  2. RoMa maps: batched+symmetric+cached  vs  EDGS' one-pair-at-a-time `compute_warp_and_confidence`
  3. per-point outputs when both implementations triangulate the *same* sampled pixels (xyz, error, scale, validity)
  4. end-to-end statistics of independent runs (the sampling itself is random in both)
  5. wall-clock time (GPU-synchronised, warm-up excluded) and the number of RoMa decoder passes
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import helpers  # noqa: E402
import reference_edgs as ref  # noqa: E402
from fastedgs import FastEDGS, FastEDGSConfig  # noqa: E402
from fastedgs import cameras as cam  # noqa: E402
from fastedgs.core import process_reference  # noqa: E402
from fastedgs.matcher import build_roma  # noqa: E402


def sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)


def to_mock_cameras(views, device):
    cams = []
    for i in range(views.n):
        c = helpers.MockCamera(views.images[i], views.w2c[i], float(views.K[i, 0, 0]), float(views.K[i, 1, 1]),
                               None if views.masks is None else views.masks[i], views.names[i] if views.names else str(i))
        cams.append(c.to(device))
    return cams


def timed(fn, dev):
    sync(dev)
    t = time.perf_counter()
    out = fn()
    sync(dev)
    return out, time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--colmap_dir", required=True)
    ap.add_argument("--masks_folder", default=None, help='"" = search a masks folder next to the images')
    ap.add_argument("--points", type=int, default=100_000)
    ap.add_argument("--num_refs", type=int, default=None, help="default: every view is a reference")
    ap.add_argument("--nns_per_ref", type=int, default=2)
    ap.add_argument("--roma_model", default="outdoors")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--devices", nargs="*", default=None, help="extra GPUs for FastEDGS, e.g. cuda:0 cuda:1")
    ap.add_argument("--pair_batch_size", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_check_pairs", type=int, default=6)
    ap.add_argument("--out", default="benchmark_result.json")
    a = ap.parse_args()
    dev = a.device

    cfg = FastEDGSConfig(points=a.points, num_refs=a.num_refs, nns_per_ref=a.nns_per_ref, device=dev, devices=a.devices,
                         roma_model=a.roma_model, seed=a.seed, pair_batch_size=a.pair_batch_size, verbose=False)
    views = cam.load_colmap(a.colmap_dir, max_width=cfg.max_width, mask_dir=a.masks_folder)
    print(f"{views.n} views, {views.hw[1]}x{views.hw[0]}px, masks: {views.masks is not None}")
    cams = to_mock_cameras(views, dev)
    model = build_roma(a.roma_model, dev)
    n_refs = views.n if a.num_refs is None else min(a.num_refs, views.n)
    selected = list(range(views.n)) if a.num_refs is None else None
    rc = SimpleNamespace(matches_per_ref=int(np.ceil(a.points / n_refs)), num_refs=n_refs, nns_per_ref=a.nns_per_ref,
                         scaling_factor=cfg.scaling_factor, proj_err_tolerance=cfg.proj_err_tolerance)
    fast = FastEDGS(cfg, roma_model=model)

    # warm-up (CUDA context, cudnn autotune, DINOv2 -> fp16 ...), like EDGS' dummy first pass
    print("warm-up ...")
    ref.reference_init(cams[:2] * 2, SimpleNamespace(**{**rc.__dict__, "matches_per_ref": 100, "num_refs": 2, "nns_per_ref": 1}),
                       model, device=dev, with_masks=views.masks is not None, seed=a.seed)
    fast.run(views, 100)

    # ----------------------------------------------------------------------------- timing
    # EDGS returns `matches_per_ref * n_refs` candidates of which only the valid ones (error <= tolerance) are usable.
    # FastEDGS is asked for exactly that many valid points, so both produce the same number of usable points.
    t_ref, t_fast, fast_res = [], [], None
    for i in range(a.repeats):
        R, dt = timed(lambda: ref.reference_init(cams, rc, model, device=dev, with_masks=views.masks is not None,
                                                 seed=a.seed, selected=selected), dev)
        t_ref.append(dt)
        n_valid = int(sum(int((r["error"] <= cfg.proj_err_tolerance).sum()) for r in R))
        fast_res, dt = timed(lambda: fast.run(views, n_valid, return_context=True), dev)
        t_fast.append(dt)
        print(f"run {i}: EDGS {t_ref[-1]:.1f}s ({n_valid} valid of {sum(len(r['xyz']) for r in R)}) | FastEDGS {t_fast[-1]:.1f}s")
    res, ctx, matcher, warps, refs, nn = fast_res
    report = {"views": views.n, "valid_points": n_valid, "t_edgs_s": t_ref, "t_fast_s": t_fast,
              "speedup": float(np.median(t_ref) / np.median(t_fast)), "fast_timings": res.meta["timings"], "matcher": res.meta["matcher"]}

    # ----------------------------------------------------------------------------- 1. selection
    report["same_refs"] = refs == [r["ref"] for r in R]
    report["same_neighbours"] = all(nn[r["ref"]].tolist() == np.asarray(r["nns"]).tolist() for r in R)

    # ----------------------------------------------------------------------------- 2. RoMa maps
    pair_stats = []
    for (p, q) in sorted(warps)[:a.n_check_pairs]:
        c0, w0, _ = ref.compute_warp_and_confidence(cams[p], cams[q], model, device=dev)
        c1, f1 = warps[(p, q)]
        pair_stats.append({"pair": [int(p), int(q)], "max_cert_diff": float((c0 - c1.to(dev)).abs().max()),
                           "max_flow_diff_px@560": float((w0[..., 2:].permute(2, 0, 1) - f1.to(dev)).abs().max() * 280)})
    report["roma_pairs"] = pair_stats

    # ----------------------------------------------------------------------------- 3. identical samples
    dx, de, dsc, flips, n_pts, dist_scale = [], [], [], 0, 0, None
    for r in R:
        nns = r["nns"]
        cert = torch.stack([warps[(r["ref"], int(n))][0] for n in nns])
        flow = torch.stack([warps[(r["ref"], int(n))][1] for n in nns])
        o = process_reference(ctx, r["ref"], nns, cert, flow, len(r["good_samples"]), samples=r["good_samples"])
        dx.append((o["xyz"] - r["xyz"].to(dev)).norm(dim=1).cpu())
        de.append((o["reproj_error"] - r["error"].to(dev)).abs().cpu())
        dsc.append(((o["scale"] - r["scale"].to(dev)).abs() / r["scale"].to(dev)).cpu())
        flips += int(((o["reproj_error"] > cfg.proj_err_tolerance).cpu() != r["bad"].cpu()).sum())
        n_pts += len(r["xyz"])
        dist_scale = float(r["xyz"].norm(dim=1).median()) if dist_scale is None else dist_scale
    dx, de, dsc = torch.cat(dx), torch.cat(de), torch.cat(dsc)
    report["same_samples"] = {"median_|dxyz|/scene": float(dx.median() / dist_scale), "p99_|dxyz|/scene": float(dx.quantile(0.99) / dist_scale),
                              "median_|derr|": float(de.median()), "max_rel_dscale": float(dsc.max()),
                              "validity_flips_frac": flips / n_pts}

    # ----------------------------------------------------------------------------- 4. statistics
    f = res.full()
    r_err = torch.cat([r["error"] for r in R]).float()
    r_xyz = torch.cat([r["xyz"] for r in R]).cpu()
    report["stats"] = {"valid_frac_edgs": float((r_err <= cfg.proj_err_tolerance).float().mean()),
                       "valid_frac_fast": res.meta["n_valid_before_subsampling"] / max(res.meta["n_candidates_evaluated"], 1),
                       "median_err_edgs": float(r_err[r_err <= cfg.proj_err_tolerance].median()), "median_err_fast": float(f["reproj_error"].median()),
                       "median_radius_edgs": float(r_xyz[r_err <= cfg.proj_err_tolerance].norm(dim=1).median()), "median_radius_fast": float(f["xyz"].norm(dim=1).median())}
    print(json.dumps(report, indent=2))
    json.dump(report, open(a.out, "w"), indent=2)
    print(f"\nSpeedup (median of {a.repeats} runs): {report['speedup']:.2f}x   -> {a.out}")


if __name__ == "__main__":
    main()
