"""CPU-only tests (no GPU, no RoMa weights, no 3DGS needed):  pytest verification/test_equivalence.py -q

They check that FastEDGS reproduces the original EDGS algorithm (`reference_edgs.py` = verbatim EDGS code):
  1. the clip matrices equal 3DGS' `full_proj_transform`
  2. triangulation + reprojection error == EDGS' `triangulate_points` (lstsq)
  3. identical reference-view / neighbour selection (same seed)
  4. given the same sampled pixels and the same RoMa warps, every per-point output (xyz, error, colour, scale, validity)
     equals the original
  5. batched / symmetric / unique-image RoMa inference == EDGS' per-pair `compute_warp_and_confidence`
     (with a real RoMa network with random weights)
  6. all input formats (conventions, COLMAP folder, 3DGS camera objects, mask folders) give the same points
  7. outputs / PLY export, masks, multi-device plumbing
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import helpers  # noqa: E402
import reference_edgs as ref  # noqa: E402
from fastedgs import FastEDGS, FastEDGSConfig  # noqa: E402
from fastedgs import cameras as cam  # noqa: E402
from fastedgs.geometry import clip_matrices, triangulate_pair  # noqa: E402
from fastedgs.core import process_reference  # noqa: E402
from fastedgs.matcher import RomaPairMatcher  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return helpers.SphereScene(n=8)


@pytest.fixture(scope="module")
def fake(scene):
    return helpers.FakeRoma(scene, 56, 56, noise=0.001)


def cfg_fast(**kw):
    base = dict(points=2000, num_refs=4, nns_per_ref=2, device="cpu", seed=1, verbose=False)
    base.update(kw)
    return FastEDGSConfig(**base)


# ------------------------------------------------------------------------------------------------ 1
def test_clip_matrix_equals_3dgs_full_proj(scene):
    cams = scene.mock_cameras()
    M = clip_matrices(scene.w2c.float(), scene.K.float(), scene.W, scene.H, 0.01, 100.0)
    for i, c in enumerate(cams):
        assert torch.allclose(M[i], c.full_proj_transform.T, atol=2e-5, rtol=1e-5), i


# ------------------------------------------------------------------------------------------------ 2
def test_triangulation_matches_edgs_lstsq(scene):
    cams = scene.mock_cameras()
    g = torch.Generator().manual_seed(0)
    X = torch.randn(500, 3, generator=g) * 0.3
    a, b = 0, 3
    M = clip_matrices(scene.w2c.float(), scene.K.float(), scene.W, scene.H, 0.01, 100.0)
    k = []
    for i in (a, b):
        h = torch.cat([X, torch.ones(500, 1)], 1) @ M[i].T
        k.append(h[:, :2] / h[:, 3:4] + 0.002 * torch.randn(500, 2, generator=g))   # noisy keypoints
    Xo, e1o, e2o = ref.triangulate_points(torch.stack([cams[a].full_proj_transform] * 500), torch.stack([cams[b].full_proj_transform] * 500),
                                          k[0][:, 0], k[0][:, 1], k[1][:, 0], k[1][:, 1], device="cpu")
    Xn, e1, e2 = triangulate_pair(M[a], M[b], k[0], k[1], den_row=2)
    assert (Xn - Xo[:, :3]).abs().max() < 2e-4
    assert np.abs(e1.numpy() - e1o).max() < 2e-4 and np.abs(e2.numpy() - e2o).max() < 2e-4


# ------------------------------------------------------------------------------------------------ 3 + 4
@pytest.mark.parametrize("with_masks", [False, True])
def test_selection_and_per_point_outputs_equal_edgs(scene, fake, with_masks):
    cams = scene.mock_cameras(with_masks=with_masks)
    rc = SimpleNamespace(matches_per_ref=500, num_refs=4, nns_per_ref=2, scaling_factor=0.001, proj_err_tolerance=0.01)
    R = ref.reference_init(cams, rc, fake, device="cpu", with_masks=with_masks, seed=1)

    views = cam.views_from_gs_cameras(cams)
    edgs = FastEDGS(cfg_fast(), roma_model=fake)
    _, ctx, _, warps, refs, nn = edgs.run(views, 2000, return_context=True)
    assert refs == [r["ref"] for r in R]
    assert all(nn[r["ref"]].tolist() == r["nns"].tolist() for r in R)

    n_color_diff = n_total = 0
    for r in R:
        cert = torch.stack([warps[(r["ref"], int(n))][0] for n in r["nns"]])
        flow = torch.stack([warps[(r["ref"], int(n))][1] for n in r["nns"]])
        o = process_reference(ctx, r["ref"], r["nns"], cert, flow, 500, samples=r["good_samples"])
        assert (o["xyz"] - r["xyz"]).abs().max() < 1e-4
        assert (o["reproj_error"] - r["error"]).abs().max() < 1e-4
        assert (o["scale"] - r["scale"]).abs().max() < 1e-6
        assert ((~(o["reproj_error"] <= 0.01)) == r["bad"]).all()
        # EDGS picks the colour at round(r+0.5): float noise decides between pixel r and r+1 -> allow the 2x2 block
        H, W = scene.H, scene.W
        g = r["good_samples"]
        img = ctx.images[r["ref"]]
        ok = torch.zeros(len(g), dtype=torch.bool)
        for dr in (0, 1):
            for dc in (0, 1):
                c = img[:, ((g // W) + dr).clamp(max=H - 1), ((g % W) + dc).clamp(max=W - 1)].T.float() / 255
                ok |= (c - r["rgb"]).abs().max(1).values == 0
        assert ok.all()
        n_color_diff += int(((o["rgb1"] - r["rgb"]).abs().max(1).values > 0).sum())
        n_total += len(g)
    print(f"colour differs (half-pixel rounding) for {n_color_diff / n_total:.1%} of the points")


# ------------------------------------------------------------------------------------------------ exact geometry
def test_exact_triangulation_recovers_the_sphere():
    sc = helpers.SphereScene(n=8)
    fk = helpers.FakeRoma(sc, 56, 56, noise=0.0)
    res = {}
    for mode in ("exact", "edgs"):
        r = FastEDGS(cfg_fast(triangulation=mode), roma_model=fk).run(cam.views_from_gs_cameras(sc.mock_cameras(True)), 2000)
        d = (r.full()["xyz"].double() - sc.c0).norm(dim=1)
        res[mode] = ((d - 1).abs().median().item(), r.full()["reproj_error"].median().item())
    print("distance-to-sphere / reproj error:", res)
    # (the residual of the exact mode comes from bilinear up-sampling of the coarse warp, which EDGS does as well)
    assert res["exact"][0] < 2e-3 and res["exact"][1] < 1e-3
    assert res["edgs"][0] > 2 * res["exact"][0]                      # EDGS' z-row system is clearly biased


def test_exact_dlt_is_exact_and_edgs_system_is_biased(scene):
    M = clip_matrices(scene.w2c.float(), scene.K.float(), scene.W, scene.H, 0.01, 100.0)
    X = torch.randn(300, 3, generator=torch.Generator().manual_seed(1)) * 0.4
    k = [(torch.cat([X, torch.ones(300, 1)], 1) @ M[i].T) for i in (0, 3)]
    k = [h[:, :2] / h[:, 3:4] for h in k]
    Xe, e1, e2 = triangulate_pair(M[0], M[3], k[0], k[1], den_row=3)
    Xz, z1, z2 = triangulate_pair(M[0], M[3], k[0], k[1], den_row=2)
    assert (Xe - X).abs().max() < 1e-4 and e1.max() < 1e-4
    assert (Xz - X).abs().median() > 10 * (Xe - X).abs().median()


# ------------------------------------------------------------------------------------------------ 5
def test_batched_symmetric_cached_roma_equals_per_pair_edgs():
    sc = helpers.SphereScene(n=6)
    model = helpers.random_real_roma(56)
    cams = sc.mock_cameras()
    pairs = {(0, 1), (1, 0), (2, 3), (4, 1), (3, 5), (5, 3)}          # 2 mutual pairs + 2 single-direction pairs
    m = RomaPairMatcher(model, sc.images, ["cpu"], "cpu", batch_size=4)
    out = m.compute(pairs)
    assert m.n_planned == {"ordered_pairs": 6, "symmetric_runs": 2, "single_runs": 2}
    assert m.stats["encoder_images"] < 2 * len(pairs)                 # unique-image encoding saves encoder passes
    for (a, b) in pairs:                                              # reference: EDGS, one pair at a time
        cert, warp, _ = ref.compute_warp_and_confidence(cams[a], cams[b], model, device="cpu")
        assert (out[(a, b)][0] - cert).abs().max() < 2e-4, (a, b)
        assert (out[(a, b)][1].permute(1, 2, 0) - warp[..., 2:]).abs().max() < 2e-4, (a, b)


# ------------------------------------------------------------------------------------------------ plan / caching
def test_pair_planning_reuses_symmetric_runs(scene, fake):
    fk = helpers.FakeRoma(scene, 56, 56)
    res = FastEDGS(cfg_fast(num_refs=8), roma_model=fk).run(cam.views_from_gs_cameras(scene.mock_cameras()), 1600)
    mp = res.meta["matcher"]
    assert mp["ordered_pairs"] == 16 and mp["symmetric_runs"] > 0
    assert mp["decoder_passes"] == mp["ordered_pairs"]               # every needed direction computed exactly once
    # EDGS would run 16 forward passes with 32 encoder images; here encoder work shrinks as well
    assert mp["encoder_images"] < 32


# ------------------------------------------------------------------------------------------------ 6
def _frac_same(a, b, tol=1e-3):
    """Fraction of identical points among the reference views both runs picked.  Float32 rounding of the inputs
    (e.g. a c2w <-> w2c round trip) may flip a near-tie in the K-means representative choice (the ring scene is
    nearly symmetric, EDGS behaves the same); points of references picked by both runs must be identical."""
    common = sorted(set(a["view1_id"].tolist()) & set(b["view1_id"].tolist()))
    if len(common) < 2:
        return 0.0
    same = []
    for r in common:
        xa, xb = a["xyz"][a["view1_id"] == r], b["xyz"][b["view1_id"] == r]
        same.append(float(((xa - xb).norm(dim=1) < tol).float().mean()) if xa.shape == xb.shape else 0.0)
    return float(np.mean(same))


def _write_colmap_scene(sc, root, with_masks=True):
    from PIL import Image
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    os.makedirs(os.path.join(root, "sparse", "0"), exist_ok=True)
    if with_masks:
        os.makedirs(os.path.join(root, "masks"), exist_ok=True)
    with open(os.path.join(root, "sparse/0/cameras.txt"), "w") as f:
        f.write(f"1 PINHOLE {sc.W} {sc.H} {sc.f} {sc.f} {sc.W / 2} {sc.H / 2}\n")
    lines = []
    for i in range(sc.n):
        name = f"{i:03d}.png"
        Image.fromarray(sc.images[i].permute(1, 2, 0).numpy()).save(os.path.join(root, "images", name))
        if with_masks:
            Image.fromarray((sc.masks[i].numpy() * 255).astype(np.uint8)).save(os.path.join(root, "masks", name))
        R = sc.w2c[i, :3, :3].numpy()
        from scipy.spatial.transform import Rotation
        q = Rotation.from_matrix(R).as_quat()                          # x y z w
        t = sc.w2c[i, :3, 3].numpy()
        lines.append(f"{i + 1} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} 1 {name}\n\n")
    open(os.path.join(root, "sparse/0/images.txt"), "w").writelines(lines)


def test_all_input_formats_give_identical_points(scene, tmp_path):
    fk = helpers.FakeRoma(scene, 56, 56, noise=0.001)
    run = lambda **kw: FastEDGS(cfg_fast(num_refs=None), roma_model=fk)(points=2000, **kw).full()
    imgs, masks = scene.images, scene.masks
    ref_out = run(intr=scene.K.float(), extr=scene.w2c.float(), imgs=imgs, masks=masks)
    variants = {
        "c2w": dict(intr=scene.K.float(), extr=scene.c2w.float(), imgs=imgs, masks=masks, extr_dir="c2w"),
        "3x4": dict(intr=scene.K.float(), extr=scene.w2c[:, :3].float(), imgs=imgs, masks=masks),
        "fxfycxcy": dict(intr=[[scene.f, scene.f, scene.W / 2, scene.H / 2]] * scene.n, extr=scene.w2c.float(), imgs=imgs, masks=masks),
        "shared 3x3": dict(intr=scene.K[0].float(), extr=scene.w2c.float(), imgs=imgs, masks=masks),
        "norm": dict(intr=[[scene.f / scene.W, scene.f / scene.H, 0.5, 0.5]] * scene.n, extr=scene.w2c.float(), imgs=imgs, masks=masks, intr_conv="norm"),
        "float hwc imgs": dict(intr=scene.K.float(), extr=scene.w2c.float(), imgs=imgs.permute(0, 2, 3, 1).float() / 255, masks=masks),
        "3dgs cameras": dict(cameras=scene.mock_cameras(with_masks=True)),
    }
    for name, kw in variants.items():
        same = _frac_same(run(**kw), ref_out); print(name, f"{same:.2%} of the points identical"); assert same > 0.99, name
    # COLMAP folder + automatic mask folder search
    root = str(tmp_path / "scene")
    _write_colmap_scene(scene, root)
    assert _frac_same(run(colmap_dir=root, masks_folder=""), ref_out) > 0.99, "colmap"
    assert _frac_same(run(colmap_dir=root, masks_folder=os.path.join(root, "masks")), ref_out) > 0.99, "colmap explicit"
    # list of image paths + mask folder
    paths = [os.path.join(root, "images", f"{i:03d}.png") for i in range(scene.n)]
    assert _frac_same(run(intr=scene.K.float(), extr=scene.w2c.float(), imgs=paths, masks_folder=os.path.join(root, "masks")), ref_out) > 0.99
    # 3DGS cameras + mask folder
    assert _frac_same(run(cameras=scene.mock_cameras(), masks_folder=os.path.join(root, "masks")), ref_out) > 0.99


# ------------------------------------------------------------------------------------------------ 7
def test_masks_remove_background_points_and_assert_when_too_few(scene):
    fk = helpers.FakeRoma(scene, 56, 56)
    kw = dict(intr=scene.K.float(), extr=scene.w2c.float(), imgs=scene.images)
    r = FastEDGS(cfg_fast(num_refs=None, points=6000), roma_model=fk)(masks=scene.masks, **kw).full()
    xy, v1 = r["view1_xy"].long(), r["view1_id"]
    assert scene.masks[v1, xy[:, 1].clamp(0, scene.H - 1), xy[:, 0].clamp(0, scene.W - 1)].all()
    assert len(r["xyz"]) == 6000
    with pytest.raises(AssertionError):                       # more points than the views can deliver
        FastEDGS(cfg_fast(num_refs=None, points=10 ** 6), roma_model=fk)(masks=scene.masks, **kw)


def test_mask_lookup_by_substring(tmp_path):
    for f in ["001_mask.png", "alpha_001.png", "1.png", "10.png", "x_cam01-mask.jpg"]:
        (tmp_path / f).write_bytes(b"")
    got = {n: os.path.basename(cam.mask_path_for(str(tmp_path), n)) for n in ["001.jpg", "1.jpg", "10.jpg", "cam01.png"]}
    assert got == {"001.jpg": "001_mask.png", "1.jpg": "1.png", "10.jpg": "10.png", "cam01.png": "x_cam01-mask.jpg"}


def test_gs_cameras_are_used_exactly_as_3dgs(scene):
    cams = [helpers.MockCamera(scene.images[i], scene.w2c[i], scene.f, scene.f, None, str(i), znear=0.3, zfar=40.0) for i in range(scene.n)]
    v = cam.views_from_gs_cameras(cams)
    for i, c in enumerate(cams):
        assert torch.equal(v.clip[i], c.full_proj_transform.T) and torch.equal(v.centers[i], c.camera_center)
    assert torch.equal(v.w2c[0].T.reshape(-1), cams[0].world_view_transform.reshape(-1))
    res = FastEDGS(cfg_fast(num_refs=None, triangulation="exact"), roma_model=helpers.FakeRoma(scene, 56, 56))(cameras=cams, points=500)
    assert len(res) == 500


def test_default_uses_every_view_as_reference(scene):
    assert FastEDGSConfig().num_refs is None
    res = FastEDGS(FastEDGSConfig(device="cpu", verbose=False), roma_model=helpers.FakeRoma(scene, 56, 56))(
        intr=scene.K.float(), extr=scene.w2c.float(), imgs=scene.images, points=800)
    assert res.meta["refs"] == list(range(scene.n)) and len(res) == 800


def test_outputs_and_export(scene, tmp_path):
    fk = helpers.FakeRoma(scene, 56, 56, noise=0.001)
    res = FastEDGS(cfg_fast(), roma_model=fk)(intr=scene.K.float(), extr=scene.w2c.float(), imgs=scene.images,
                                              masks=scene.masks, points=1000)
    full, gs, pts = res.full(), res.gaussians(), res.points()
    n = len(res)
    assert n == 1000                                                  # exactly the configured number
    keys = dict(xyz=(n, 3), rgb1=(n, 3), rgb2=(n, 3), scale=(n,), reproj_error1=(n,), reproj_error2=(n,), reproj_error=(n,),
                confidence=(n,), sampling_score=(n,), view1_id=(n,), view2_id=(n,), view1_xy=(n, 2), view2_xy=(n, 2))
    assert set(full) == set(keys)
    for k, shp in keys.items():
        assert tuple(full[k].shape) == shp, k
    assert (full["reproj_error"] <= 0.01).all()                       # only valid points are ever stored
    assert torch.equal(full["reproj_error"], torch.maximum(full["reproj_error1"], full["reproj_error2"]))
    assert (full["view1_id"] != full["view2_id"]).all()
    for key in ("xyz", "rgb"):
        assert len(pts[key]) == n and len(gs[key]) == n
    assert gs["features_dc"].shape == (n, 1, 3) and gs["scaling"].shape == (n, 3) and gs["rotation"].shape == (n, 4)
    # colour of view 2 comes from view 2's image at its matched pixel (+-1 px rounding rule)
    H, W = scene.H, scene.W
    xy, v2 = full["view2_xy"], full["view2_id"]
    ok = torch.zeros(n, dtype=torch.bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr = (xy[:, 1].round().long() + dr).clamp(0, H - 1)
            cc = (xy[:, 0].round().long() + dc).clamp(0, W - 1)
            ok |= (scene.images[v2, :, rr, cc].float() / 255 - full["rgb2"]).abs().max(1).values == 0
    assert ok.all()
    res.save_gaussians(tmp_path / "g.ply"); res.save_points(tmp_path / "p.ply"); res.save_full(tmp_path / "f.pt")
    from plyfile import PlyData
    g = PlyData.read(tmp_path / "g.ply")["vertex"]
    assert len(g) == n and {"f_dc_0", "opacity", "scale_2", "rot_3"} <= set(g.data.dtype.names)
    assert np.allclose(g["x"], gs["xyz"][:, 0].numpy())
    assert len(PlyData.read(tmp_path / "p.ply")["vertex"]) == n
    assert torch.load(tmp_path / "f.pt")["xyz"].shape == (n, 3)


def test_two_devices_plumbing(scene):
    fk = helpers.FakeRoma(scene, 56, 56, noise=0.001)
    kw = dict(intr=scene.K.float(), extr=scene.w2c.float(), imgs=scene.images, points=1000)
    a = FastEDGS(cfg_fast(num_refs=8), roma_model=fk)(**kw).full()["xyz"]
    b = FastEDGS(cfg_fast(num_refs=8, devices=["cpu", "cpu"], pair_batch_size=2), roma_model=fk)(**kw).full()["xyz"]
    assert torch.allclose(a, b, atol=1e-5)


def test_statistics_match_edgs_end_to_end(scene):
    """Independent sampling (different RNG streams) -> compare the distributions of the *valid* points."""
    fk = helpers.FakeRoma(scene, 56, 56, noise=0.002)
    cams = scene.mock_cameras(with_masks=True)
    rc = SimpleNamespace(matches_per_ref=1500, num_refs=4, nns_per_ref=2, scaling_factor=0.001, proj_err_tolerance=0.01)
    R = ref.reference_init(cams, rc, fk, seed=3)
    keep = torch.cat([r["error"] for r in R]) <= 0.01
    r_err = torch.cat([r["error"] for r in R])[keep]
    r_xyz = torch.cat([r["xyz"] for r in R])[keep]
    f = FastEDGS(cfg_fast(points=int(keep.sum()), seed=3), roma_model=fk).run(cam.views_from_gs_cameras(cams), int(keep.sum())).full()
    assert len(f["xyz"]) == int(keep.sum())
    assert abs(float(r_err.median()) - float(f["reproj_error"].median())) < 3e-4
    d = lambda x: (x - scene.c0.float()).norm(dim=1).median()
    assert abs(float(d(r_xyz)) - float(d(f["xyz"]))) < 2e-3
