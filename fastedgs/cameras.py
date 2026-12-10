"""Input parsing: intrinsics / extrinsics / images / masks / COLMAP / 3DGS camera objects."""
from __future__ import annotations

import os
import struct
import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch

IMG_EXT = (".png", ".jpg", ".jpeg", ".JPG", ".JPEG", ".PNG", ".bmp", ".webp", ".tif", ".tiff")


@dataclass
class Views:
    images: torch.Tensor                    # uint8 [N,3,H,W] (cpu)
    w2c: torch.Tensor                       # float32 [N,4,4]  (OpenCV camera: x right, y down, z forward)
    K: torch.Tensor                         # float32 [N,3,3]  pixel units (pixel edge convention: centre of image = W/2)
    masks: Optional[torch.Tensor] = None    # bool [N,H,W] or None
    names: Optional[List[str]] = None
    clip: Optional[torch.Tensor] = None     # float32 [N,4,4] = full_proj_transform^T; set for 3DGS camera objects (used as is)
    centers: Optional[torch.Tensor] = None  # float32 [N,3] camera centres; set for 3DGS camera objects (used as is)

    @property
    def n(self):
        return self.images.shape[0]

    @property
    def hw(self):
        return tuple(self.images.shape[-2:])


# ----------------------------------------------------------------------------- numeric inputs
def _to_tensor(x, dtype=torch.float64):
    if isinstance(x, (list, tuple)):
        x = np.asarray([np.asarray(v) for v in x])
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    return x.detach().cpu().to(dtype)


def parse_extrinsics(extr, extr_dir="w2c", convention="opencv", n=None) -> torch.Tensor:
    """extr: [N,4,4] | [N,3,4] | [4,4] | [3,4] (one pose). Returns w2c [N,4,4] float32 (OpenCV)."""
    if extr_dir not in ("w2c", "c2w"):
        raise ValueError("extr_dir must be 'w2c' or 'c2w'")
    E = _to_tensor(extr)
    if E.dim() == 2:
        E = E[None]
    if E.shape[-2:] == (3, 4):
        bottom = torch.tensor([0, 0, 0, 1.0], dtype=E.dtype).expand(E.shape[0], 1, 4)
        E = torch.cat([E, bottom], dim=1)
    if E.shape[-2:] != (4, 4):
        raise ValueError(f"extrinsics must be [N,4,4] or [N,3,4], got {tuple(E.shape)}")
    if extr_dir == "w2c":
        E = torch.linalg.inv(E)               # -> c2w
    if convention == "opengl":                # OpenGL camera (y up, z backward) -> OpenCV
        E = E.clone()
        E[:, :3, 1:3] *= -1
    elif convention != "opencv":
        raise ValueError("convention must be 'opencv' or 'opengl'")
    return torch.linalg.inv(E).float()


def parse_intrinsics(intr, n: int, H: int, W: int, intr_conv="abs") -> torch.Tensor:
    """intr: [N,3,3] | [3,3] | [N,4,4] | [N,4] (fx,fy,cx,cy) | [4]; `norm` = fx,cx / W and fy,cy / H."""
    if intr_conv not in ("abs", "norm"):
        raise ValueError("intr_conv must be 'abs' or 'norm'")
    I = _to_tensor(intr)
    if I.dim() == 1:                          # one [fx, fy, cx, cy]
        I = I[None]
    if I.dim() == 2:
        homog = I.shape == (4, 4) and bool((I[3, :3] == 0).all()) and float(I[3, 3]) == 1.0
        if I.shape == (3, 3) or homog:        # a single matrix
            K = I[None, :3, :3].clone()
        elif I.shape[-1] == 4:                # list of [fx, fy, cx, cy]
            K = torch.zeros(I.shape[0], 3, 3, dtype=torch.float64)
            K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2], K[:, 2, 2] = I[:, 0], I[:, 1], I[:, 2], I[:, 3], 1.0
        else:
            raise ValueError(f"cannot interpret intrinsics of shape {tuple(I.shape)}")
    else:
        K = I[:, :3, :3].clone()
    if K.shape[0] == 1 and n > 1:
        K = K.expand(n, 3, 3).clone()
    if K.shape[0] != n:
        raise ValueError(f"got {K.shape[0]} intrinsics for {n} views")
    if intr_conv == "norm":
        K[:, 0, :] *= W
        K[:, 1, :] *= H
    return K.float()


# ----------------------------------------------------------------------------- images / masks
def _load_image(src):
    from PIL import Image
    if isinstance(src, (str, os.PathLike)):
        return np.array(Image.open(src).convert("RGB"))
    if isinstance(src, Image.Image):
        return np.array(src.convert("RGB"))
    return np.asarray(src)


def to_uint8_chw(imgs) -> torch.Tensor:
    """Accepts [N,3,H,W] / [N,H,W,3] tensors or arrays (float in [0,1] or uint8), or a list of paths/PIL/arrays.
    Float images are converted like EDGS does: clip(x*255, 0, 255) truncated to uint8."""
    if isinstance(imgs, (list, tuple)):
        arrs = [_load_image(i) if not torch.is_tensor(i) else i.cpu().numpy() for i in imgs]
        arrs = [a.transpose(1, 2, 0) if (a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3) else a for a in arrs]
        imgs = np.stack(arrs)
    if isinstance(imgs, np.ndarray):
        imgs = torch.from_numpy(imgs)
    imgs = imgs.detach().cpu()
    if imgs.dim() == 3:
        imgs = imgs[None]
    if imgs.shape[-1] == 3 and imgs.shape[1] != 3:
        imgs = imgs.permute(0, 3, 1, 2)
    if imgs.dtype != torch.uint8:
        imgs = (imgs.float() * 255).clamp(0, 255).to(torch.uint8)
    return imgs.contiguous()


def to_mask_tensor(m) -> torch.Tensor:
    """Anything mask-like -> float [H,W] in [0,1] (alpha / grayscale)."""
    if isinstance(m, (str, os.PathLike)):
        from PIL import Image
        im = Image.open(m)
        im = im.getchannel("A") if im.mode in ("RGBA", "LA") else im.convert("L")
        arr = np.array(im, dtype=np.float32) / 255.0
        return torch.from_numpy(arr)
    if isinstance(m, np.ndarray):
        m = torch.from_numpy(m)
    m = m.detach().cpu().float()
    if m.dim() == 4:
        m = m[0, 0]
    elif m.dim() == 3:
        if m.shape[0] == 1:
            m = m[0]
        else:                                 # H,W,C -> alpha channel if RGBA else first channel
            m = m[..., -1] if m.shape[-1] == 4 else m[..., 0]
    if m.max() > 1.5:
        m = m / 255.0
    return m


def stack_masks(masks, n: int, hw) -> torch.Tensor:
    """-> bool [N,H,W]; masks of other size are resized with nearest neighbour (as EDGS does)."""
    import torch.nn.functional as F
    if torch.is_tensor(masks) or isinstance(masks, np.ndarray):
        ms = [to_mask_tensor(m) for m in (torch.as_tensor(masks) if isinstance(masks, np.ndarray) else masks)]
    else:
        ms = [to_mask_tensor(m) if m is not None else torch.ones(hw) for m in masks]
    if len(ms) != n:
        raise ValueError(f"got {len(ms)} masks for {n} views")
    out = []
    for m in ms:
        if tuple(m.shape) != tuple(hw):
            m = F.interpolate(m[None, None], size=hw, mode="nearest")[0, 0]
        out.append(m > 0.5)
    return torch.stack(out)


def find_mask_dir(image_dirs: List[str]) -> Optional[str]:
    """Search for a `masks` folder next to / inside the directories that contain the images."""
    for d in image_dirs:
        for cand in (os.path.join(d, "masks"), os.path.join(os.path.dirname(d.rstrip("/")), "masks")):
            if os.path.isdir(cand):
                return cand
    return None


_MASK_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
_listing_cache = {}


def mask_path_for(mask_dir: str, image_name: str) -> str:
    """Find the mask of an image by *substring* of the image name (robust against `name`, `name_mask`,
    `alpha_name`, `mask-name.png`, ...). Ranking: exact stem > stem delimited by non-alphanumerics > plain substring
    (which may not touch a digit when the stem starts/ends with one, so `1` never matches `10`); ties -> shortest name."""
    import re
    stem = os.path.splitext(os.path.basename(image_name))[0]
    if mask_dir not in _listing_cache:
        _listing_cache[mask_dir] = [f for f in sorted(os.listdir(mask_dir)) if os.path.splitext(f)[1].lower() in _MASK_EXT]
    lead = r"(?<!\d)" if stem[:1].isdigit() else ""
    trail = r"(?!\d)" if stem[-1:].isdigit() else ""
    strict = re.compile(r"(?<![A-Za-z0-9])" + re.escape(stem) + r"(?![A-Za-z0-9])")
    loose = re.compile(lead + re.escape(stem) + trail)
    best = None
    for f in _listing_cache[mask_dir]:
        fs = os.path.splitext(f)[0]
        rank = 0 if fs == stem else 1 if strict.search(fs) else 2 if loose.search(fs) else None
        if rank is not None and (best is None or (rank, len(fs)) < best[0]):
            best = ((rank, len(fs)), f)
    if best is None:
        raise FileNotFoundError(f"no mask containing '{stem}' in {mask_dir}")
    return os.path.join(mask_dir, best[1])


# ----------------------------------------------------------------------------- COLMAP
_CAM_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5),
               4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5),
               8: ("SIMPLE_RADIAL_FISHEYE", 4), 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


def _qvec2rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def _read_cameras(sparse):
    cams = {}
    b, t = os.path.join(sparse, "cameras.bin"), os.path.join(sparse, "cameras.txt")
    if os.path.exists(b):
        with open(b, "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
                name, npar = _CAM_MODELS[mid]
                cams[cid] = (name, w, h, np.array(struct.unpack(f"<{npar}d", f.read(8 * npar))))
    else:
        for line in open(t):
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), np.array(p[4:], dtype=np.float64))
    return cams


def _read_images(sparse):
    out = []
    b, t = os.path.join(sparse, "images.bin"), os.path.join(sparse, "images.txt")
    if os.path.exists(b):
        with open(b, "rb") as f:
            for _ in range(struct.unpack("<Q", f.read(8))[0]):
                d = struct.unpack("<idddddddi", f.read(64))
                name = b""
                while True:
                    c = f.read(1)
                    if c == b"\x00":
                        break
                    name += c
                n2d = struct.unpack("<Q", f.read(8))[0]
                f.read(24 * n2d)
                out.append((name.decode(), np.array(d[1:5]), np.array(d[5:8]), d[8]))
    else:
        lines = [l for l in open(t) if not l.startswith("#")]   # keep empty POINTS2D lines: 2 lines per image
        for l in lines[0::2]:
            if not l.strip():
                continue
            p = l.split()
            out.append((p[9], np.array(p[1:5], dtype=float), np.array(p[5:8], dtype=float), int(p[8])))
    return out


def _intrinsics_from_colmap(model, par):
    if model == "SIMPLE_PINHOLE":
        return par[0], par[0], par[1], par[2]
    if model == "PINHOLE":
        return par[0], par[1], par[2], par[3]
    if model in ("SIMPLE_RADIAL", "RADIAL"):
        return par[0], par[0], par[1], par[2]
    if model in ("OPENCV", "FULL_OPENCV"):
        return par[0], par[1], par[2], par[3]
    raise ValueError(f"unsupported COLMAP camera model {model}")


def load_colmap(colmap_dir, images_dir=None, max_width=1600, mask_dir=None, verbose=True) -> Views:
    from PIL import Image
    sparse = next((c for c in (os.path.join(colmap_dir, "sparse", "0"), os.path.join(colmap_dir, "sparse"), colmap_dir)
                   if os.path.exists(os.path.join(c, "cameras.bin")) or os.path.exists(os.path.join(c, "cameras.txt"))), None)
    if sparse is None:
        raise FileNotFoundError(f"no COLMAP cameras.bin/.txt found under {colmap_dir}")
    images_dir = images_dir or os.path.join(colmap_dir, "images")
    cams, imgs = _read_cameras(sparse), sorted(_read_images(sparse), key=lambda x: x[0])  # 3DGS sorts by name
    arrs, Ks, w2cs, names = [], [], [], []
    for name, q, t, cid in imgs:
        model, w0, h0, par = cams[cid]
        if model not in ("PINHOLE", "SIMPLE_PINHOLE"):
            warnings.warn(f"COLMAP camera model {model}: lens distortion is ignored")
        fx, fy, cx, cy = _intrinsics_from_colmap(model, par)
        im = Image.open(os.path.join(images_dir, name)).convert("RGB")
        W, H = im.size
        if max_width and W > max_width:
            s = W / max_width
            W, H = int(W / s), int(H / s)       # = 3DGS' `resolution=-1` rule
            im = im.resize((W, H))              # PIL default (bicubic) like 3DGS
        arrs.append(np.array(im))
        Ks.append(np.array([[fx * W / w0, 0, cx * W / w0], [0, fy * H / h0, cy * H / h0], [0, 0, 1]]))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _qvec2rot(q), t
        w2cs.append(T)
        names.append(name)
    views = Views(images=to_uint8_chw(np.stack(arrs)), w2c=torch.from_numpy(np.stack(w2cs)).float(),
                  K=torch.from_numpy(np.stack(Ks)).float(), names=names)
    if mask_dir is not None:
        views.masks = load_masks_from_dir(views, mask_dir, [images_dir, colmap_dir])
    return views


def load_masks_from_dir(views: Views, mask_dir, search_dirs) -> torch.Tensor:
    if mask_dir in ("", "auto", True):
        mask_dir = find_mask_dir(list(search_dirs))
        if mask_dir is None:
            raise FileNotFoundError(f"mask_dir='' but no 'masks' folder found next to {list(search_dirs)}")
    return stack_masks([mask_path_for(mask_dir, n) for n in views.names], views.n, views.hw)


# ----------------------------------------------------------------------------- 3DGS camera objects
def views_from_gs_cameras(cameras, mask_dir=None) -> Views:
    """Duck-typed 3DGS `Camera` objects, treated exactly like 3DGS treats them: the image is `original_image`
    (x255, truncated to uint8 like EDGS), the projection is `full_proj_transform` (znear/zfar/FoV and the centred
    principal point of 3DGS included), the camera centre is `camera_center`, view selection uses
    `world_view_transform`. Masks: `object_mask` (EDGS variant) or a mask folder."""
    imgs, w2c, K, names, masks, clip, centers = [], [], [], [], [], [], []
    for c in cameras:
        img = c.original_image
        imgs.append(img.detach().cpu())
        H, W = img.shape[-2:]
        w2c.append(c.world_view_transform.detach().cpu().double().T)
        fx = W / (2 * np.tan(float(c.FoVx) / 2))
        fy = H / (2 * np.tan(float(c.FoVy) / 2))
        K.append(torch.tensor([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]], dtype=torch.float64))
        clip.append(c.full_proj_transform.detach().cpu().float().T)       # exactly what 3DGS projects with
        centers.append(c.camera_center.detach().cpu().float())
        names.append(getattr(c, "image_name", str(len(names))))
        m = getattr(c, "object_mask", None)
        masks.append(m)
    views = Views(images=to_uint8_chw(torch.stack(imgs)), w2c=torch.stack(w2c).float(), K=torch.stack(K).float(), names=names,
                  clip=torch.stack(clip), centers=torch.stack(centers))
    if mask_dir:
        views.masks = stack_masks([mask_path_for(mask_dir, n) for n in names], views.n, views.hw)
    elif all(m is not None for m in masks):
        views.masks = stack_masks([m.reshape(m.shape[-2:]) for m in masks], views.n, views.hw)
    return views
