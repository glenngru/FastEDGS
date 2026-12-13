# FastEDGS

A small, 3DGS-free, **2x faster** re-implementation of the **initialisation step of [EDGS](https://github.com/CompVis/EDGS)**
("Eliminating Densification for Efficient Convergence of 3DGS"): dense RoMa correspondences between neighbouring views
are triangulated into a dense, coloured point cloud / set of Gaussians that replaces the SfM initialisation.

It is meant to be dropped into any project as a git submodule. It needs **no 3D Gaussian Splatting code and no CUDA
extensions** (only RoMa; the optional `fused-local-corr` just makes RoMa faster).

> **Credit.** The algorithm (reference-view selection, RoMa sampling, triangulation, error filtering, Gaussian scale) is
> EDGS by Kotovenko, Grebenkova and Ommer (CompVis). Please cite and star
> [CompVis/EDGS](https://github.com/CompVis/EDGS) (arXiv 2504.13204). FastEDGS only changes *how* it is computed.
> License: see `LICENSE.md` (EDGS is non-commercial / academic).

### Installation

```bash
git clone https://github.com/glenngru/FastEDGS.git --recursive

cd FastEDGS

pip install -r requirements.txt -r submodules/RoMa/requirements.txt      # RoMa deps

pip install . submodules/RoMa

# Optional: faster RoMa CUDA correlation kernel (compiled against installed PyTorch)
./scripts/build_local_corr.sh
```

> **Note:** `./scripts/build_local_corr.sh` requires `nvcc` on the `PATH` (or `CUDA_HOME` set to your CUDA toolkit directory). If `nvcc` is unavailable, RoMa automatically falls back to its pure-PyTorch correlation implementation.

## Usage

```python
from fastedgs import FastEDGS, FastEDGSConfig

edgs = FastEDGS(FastEDGSConfig(device="cuda"))     # or FastEDGS(device="cuda:1", nns_per_ref=3): keyword overrides work too

# 1) raw tensors / arrays
out = edgs(intr, extr, imgs, masks=masks, points=100_000, extr_dir="c2w", intr_conv="norm")
# 2) COLMAP folder (sparse/0 + images/); masks_folder="" searches a `masks/` folder next to the images
out = edgs(colmap_dir="scene", points=100_000, masks_folder="")
# 3) list of 3DGS Camera objects, treated exactly like 3DGS treats them (see below)
out = edgs(cameras=scene.getTrainCameras(), points=100_000, masks_folder="path/to/masks")   # masks optional

out.gaussians()      # dict: xyz, rgb, features_dc, opacity (logit 0), scaling (log), scale, rotation   (3DGS-ready, SH degree 0)
out.points()         # dict: xyz, rgb
out.full()           # dict with all per-point data (table below)
out.save_gaussians("init.ply")    # standard 3DGS PLY
out.save_points("points.ply")     # coloured point cloud
out.save_full("full.pt")          # torch.save of full() (+ meta: timings, chosen views, pair statistics)
```

### `points` and the output
`points` is the **exact number of final points**. Only points that pass EDGS' error filter (`reproj_error <= proj_err_tolerance`)
are ever stored; rejected or overwritten candidates are discarded, so every `out.*()` has exactly `points` entries.
Internally each reference view draws pixels (EDGS' certainty-weighted sampling without replacement) until it has delivered
`points / n_refs * oversample` valid points; if the total is still short, further rounds are drawn; finally the valid points are subsampled
uniformly to exactly `points`. If the views cannot deliver that many valid points, an `AssertionError` explains it.

### Input formats

| argument | accepted |
|---|---|
| `imgs` | `[N,3,H,W]` or `[N,H,W,3]` tensor/array (uint8, or float in [0,1]), or a list of paths / PIL images. All the same size. |
| `extr` | `[N,4,4]` or `[N,3,4]` (a single `[4,4]`/`[3,4]` for one view). `extr_dir="w2c"` (default) or `"c2w"`. OpenCV camera axes (x right, y down, z forward); `cam_convention="opengl"` flips y/z. |
| `intr` | `[N,3,3]`, shared `[3,3]`, `[N,4,4]`, `[N,4]` or `[4]` = `(fx, fy, cx, cy)`. `intr_conv="abs"` (pixels) or `"norm"` (fx, cx divided by W; fy, cy by H). |
| `masks` | `[N,H,W]` / `[N,1,H,W]` tensor, list of arrays/paths (alpha channel is used if present), or a folder. Foreground = value > 0.5. |
| `masks_folder` (alias `mask_dir`) | `None`: no masks. `""`: use a `masks/` folder next to the images (for COLMAP: `<images>/masks`, `<colmap_dir>/masks`, …). A path: that folder. |
| `colmap_dir` | `sparse/0` (or `sparse`, or the folder itself) with `cameras.bin/.txt`, `images.bin/.txt`; images in `images/` (or `images_dir=`). Images wider than `max_width` are downscaled like 3DGS does. |
| `cameras` | 3DGS-style camera objects |

**Mask lookup** is by *substring of the image name*, so `name.png`, `name_mask.png`, `alpha_name.png`, `mask-name.jpg` all work. Preference: exact name, then the name delimited by
non-alphanumerics, then a plain substring (that never touches a neighbouring digit, so `1` does not match `10`); ties go to the shortest file name.

**3DGS cameras** are used as 3DGS uses them: the image is `original_image` (×255, truncated to uint8 like EDGS), the projection is the camera's own `full_proj_transform`
(its znear/zfar, FoV and centred principal point), the camera centre is `camera_center`, view selection uses `world_view_transform`, masks come from `object_mask` (EDGS variant) or `masks_folder`.
Nothing is rebuilt from intrinsics, so there is no mismatch with what 3DGS renders. (For the other inputs, the true `cx, cy` are used.)

### `out.full()` — per final point

| key | meaning |
|---|---|
| `xyz` | position |
| `rgb1`, `rgb2` | colour at the match in view 1 / view 2 |
| `scale` | isotropic Gaussian scale = distance to view-1 camera × `scaling_factor` × `scale_multiplier` |
| `reproj_error1`, `reproj_error2` | L1 reprojection error (NDC units) of the point in view 1 / view 2 |
| `reproj_error` | max of the two = EDGS' selection / filter criterion |
| `confidence` | RoMa certainty (sigmoid, after masking) of the selected match |
| `sampling_score` | weight that drove the sampling (max certainty over neighbours, set to 1 above RoMa's `sample_thresh`) |
| `view1_id`, `view2_id` | reference view and the neighbour view that gave the best triangulation |
| `view1_xy`, `view2_xy` | pixel coordinates (x, y) of the match in both views |

### Configuration (`FastEDGSConfig`)

| option | default | meaning |
|---|---|---|
| `points` | 100000 | exact number of final points (can also be passed per call) |
| `num_refs` | `None` | reference views. `None` = **every view**. An int picks that many by seeded K-means over the camera poses  |
| `nns_per_ref` | 2 | neighbour views per reference (nearest camera poses); each point is triangulated against all and keeps the best |
| `proj_err_tolerance` | 0.01 | max reprojection error (L1, NDC) for a point to be valid |
| `scaling_factor` | 0.001 | Gaussian scale = distance to the reference camera × this |
| `scale_multiplier` | 0.5 | extra scale factor for depth based scaling |
| `roma_model` | `"outdoors"` | `"outdoors"` or `"indoors"` RoMa weights |
| `coarse_res` | `None` | RoMa coarse resolution (`None` = RoMa default, 560) |
| `triangulation` | `"edgs"` | `"edgs"` = EDGS' linear system (see notes); `"exact"` = standard DLT |
| `znear`, `zfar` | 0.01, 100 | only used for the legacy `"edgs"` system when cameras are given as intrinsics/extrinsics (3DGS cameras bring their own) |
| `oversample` | 1.1 | per-reference quota = `points / n_refs * oversample` valid points before the final subsampling (higher = more candidates to pick from, a bit slower) |
| `max_rounds` | 8 | extra sampling rounds if the quota was not reached |
| `seed` | 0 | makes view selection and sampling reproducible |
| `device` | `"cuda"` | main device |
| `devices` | `None` | e.g. `["cuda:0","cuda:1"]`: RoMa batches are spread over these GPUs (first one is the main device) |
| `pair_batch_size` | 16 | image pairs per RoMa forward pass (raise while VRAM allows) |
| `cache_device` | `None` | where RoMa warps are cached (default: main device; `"cpu"` saves VRAM) |
| `use_custom_corr` | `"auto"` | use `fused-local-corr` if installed, else RoMa's pure-torch fallback |
| `max_width` | 1600 | images loaded from disk (COLMAP) are downscaled to this width like 3DGS; `None` disables |
| `verbose` | True | print a one-line summary |

## What changed compared to EDGS (results unchanged unless noted)

Speed-ups
1. **Symmetric warp caching.** All required (reference → neighbour) pairs are planned first. Pairs needed in both directions
   (typical, since reference views are neighbours of each other) run once through RoMa's `forward_symmetric` and both warps are cached.
2. **Batched inference with unique-image encoding.** Several pairs per forward pass (`pair_batch_size`); every image of a batch is encoded by DINOv2/VGG once
   (RoMa's `unique_images` batch API; falls back to plain batching for older RoMa).
3. Images are resized/normalised **once per view**, not once per pair.
4. **Vectorised triangulation**: no `torch.stack([P]*M)`, no per-point `lstsq`, no CPU round-trips; the 4×3 least-squares problem is
   solved through its 3×3 normal equations (closed form, float64) for all points at once. Colours and masks are gathered on the GPU.
5. Optional **multi-GPU** RoMa inference (`devices=["cuda:0","cuda:1"]`).

Behaviour kept on purpose (so the output stays equivalent): K-means view selection on the flattened world-view matrices (seeded), nearest neighbours by
the same distance, RoMa post-processing (attenuation, sigmoid, bilinear up-sampling of warps to image size), certainty clamp at `sample_thresh`, multinomial sampling without
replacement, masks on source *and* target, best-neighbour choice by min-max reprojection error, scale rule, colour lookup.

Intentional differences
* **`points` is the exact final count of valid points** (EDGS returns `matches_per_ref × refs` candidates and hides the bad ones). Sampling goes on until enough valid points exist, then subsamples uniformly.
* All views are references by default.
* **Sampling never draws zero-weight pixels.** With masks EDGS can draw background pixels when the mask has fewer than `matches_per_ref` foreground pixels.
* Seeded (`cfg.seed`) → reproducible runs. K-means selection is identical to EDGS' for the same seed.
* For intrinsics/COLMAP input the true `cx, cy` are used (3DGS assumes the image centre; 3DGS camera objects are used exactly as they are).
* `scale_multiplier` (default = `0.5`)
* Float rounding: the normal-equation solve in float64 differs from float32 `lstsq` at the 1e-6 level.

Things in EDGS worth knowing about (kept by default)
* **Triangulation uses the clip-space *z* row as divisor** (`P[:, :, 2]` of the 3DGS `full_proj_transform`) while the reprojection error uses the *w* row. This biases points slightly
  (≈ `znear`, see `verification/test_equivalence.py::test_exact_triangulation_recovers_the_sphere`). `triangulation="exact"` switches to the standard DLT; default `"edgs"` keeps EDGS' behaviour.
* The colour is read at `round(continuous pixel position)`, which for pixel centres is `round(i + 0.5)`: float noise decides between pixel `i` and `i+1`
  (≈ 8% of the colours differ from EDGS' only by this ±1 pixel noise; it is reproduced, not fixed).

## Verification (`verification/`)

```bash
pytest verification/test_equivalence.py -q -s          # CPU only, ~20 s, no weights/GPU needed
python verification/benchmark_vs_edgs.py --colmap_dir path/to/your/scene --masks_folder "" --device cuda:0   # needs GPU + RoMa weights
```
* `reference_edgs.py`: the original EDGS functions (verbatim copy of `corr_init.py`) + a per-reference loop that returns tensors, so no 3DGS is required.
* `helpers.py`: synthetic sphere scene with exact correspondences, a fake RoMa returning ground-truth warps, a random-weight *real* RoMa (tests the batching plumbing without downloads), 3DGS-like mock cameras.
* `test_equivalence.py` checks: clip matrices == 3DGS `full_proj_transform`; triangulation/error == EDGS `lstsq`; identical reference/neighbour selection; identical per-point output
  (xyz, error, scale, validity; colour up to the ±1px rule) when both use the same samples and warps, with and without masks; exact point count and the assertion when too few valid points exist; substring mask lookup; 3DGS cameras used as-is; every-view default; batched+symmetric+unique-image RoMa == EDGS per-pair RoMa; every input format; masks; PLY export; multi-device plumbing.
* `benchmark_vs_edgs.py` runs both implementations on a real scene and reports equivalence metrics and the speed-up.
