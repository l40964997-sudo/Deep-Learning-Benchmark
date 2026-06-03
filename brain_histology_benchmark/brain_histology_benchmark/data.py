"""
data.py
=======
Turn real histology pixels into a MULTI-TARGET regression dataset and split it
without leakage.

For every square patch we regress a vector of real, image-derived signatures
(see config.TARGET_NAMES). This mirrors the spatial-transcriptomics task of
predicting a gene-expression vector at each spot, but uses morphology / stain
quantities that can be computed offline from the pixels themselves.

Pipeline
--------
1. Load real RGB histology image(s).
   * default : skimage.data.immunohistochemistry() -- a real H&E/DAB-stained
               human tissue section bundled with scikit-image (no download).
   * custom  : every image in cfg.data_dir (drop in brain-histology tiles).
2. Per whole image, compute the three colour-deconvolution channels
   (Hematoxylin / Eosin / DAB) and detect nuclei (LoG blobs on the H channel).
3. Split WITHOUT leakage:
   * slide-level : whole images are assigned to train/val/test (the real ST
                   protocol; used when >=3 images are available).
   * region-level: one image is tiled into `block_size` cells, whole cells are
                   assigned to splits, and crops are sampled inside a single
                   cell, so no pixels are shared across splits.
4. Sample random patches inside each split and compute their signature vector.
   Geometric augmentation (flips / 90-deg rotations) is applied to the TRAIN
   split only; it preserves every target exactly (counts, sizes, and per-channel
   mean intensities are all invariant to flips and right-angle rotations), so no
   brightness jitter is used here -- that would corrupt the intensity targets.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
from skimage import data, color, feature, io, util
import torch
from torch.utils.data import Dataset, DataLoader

from config import Config, TARGET_NAMES

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# 1. Load real histology images
# --------------------------------------------------------------------------- #
def load_images(cfg: Config) -> list[np.ndarray]:
    """Return a list of float RGB images in [0, 1]."""
    if cfg.data_dir:
        paths = sorted(
            p for p in Path(cfg.data_dir).iterdir()
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        )
        if not paths:
            raise FileNotFoundError(f"No images found in {cfg.data_dir}")
        imgs = []
        for p in paths:
            im = util.img_as_float(io.imread(p))
            if im.ndim == 2:
                im = np.stack([im] * 3, axis=-1)
            imgs.append(im[..., :3])
        return imgs
    return [util.img_as_float(data.immunohistochemistry())[..., :3]]


# --------------------------------------------------------------------------- #
# 2. Colour deconvolution + nuclei detection
# --------------------------------------------------------------------------- #
def hed_channels(img: np.ndarray) -> np.ndarray:
    """Return an (H, W, 3) array of Hematoxylin / Eosin / DAB, each in [0, 1]."""
    hed = color.rgb2hed(img)
    out = np.empty_like(hed, dtype=np.float32)
    for c in range(3):
        ch = hed[..., c]
        out[..., c] = (ch - ch.min()) / (ch.max() - ch.min() + 1e-8)
    return out


def detect_nuclei(hema: np.ndarray, cfg: Config) -> np.ndarray:
    """Detect nuclei on the (already [0,1]) hematoxylin channel.

    Returns an (N, 3) array of [row, col, radius].
    """
    blobs = feature.blob_log(
        hema,
        min_sigma=cfg.blob_min_sigma,
        max_sigma=cfg.blob_max_sigma,
        num_sigma=cfg.blob_num_sigma,
        threshold=cfg.blob_threshold,
    )
    if blobs.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    blobs[:, 2] *= np.sqrt(2)                       # sigma -> radius
    return blobs.astype(np.float32)


def _patch_targets(
    rgb_crop: np.ndarray, hed_crop: np.ndarray,
    ys: np.ndarray, xs: np.ndarray, rs: np.ndarray,
    r0: int, c0: int, p: int,
) -> np.ndarray:
    """Compute the signature vector for one patch (order = TARGET_NAMES)."""
    inside = (ys >= r0) & (ys < r0 + p) & (xs >= c0) & (xs < c0 + p)
    n = int(np.count_nonzero(inside))
    radii = rs[inside]
    mean_r = float(radii.mean()) if n else 0.0
    area_frac = float(min(1.0, np.pi * np.sum(radii ** 2) / (p * p))) if n else 0.0
    gray = rgb_crop.mean(axis=2)
    return np.array([
        float(n),                        # nuclei_count
        float(hed_crop[..., 0].mean()),  # hematoxylin_density
        float(hed_crop[..., 2].mean()),  # dab_density (IHC marker)
        mean_r,                          # mean_nucleus_radius
        area_frac,                       # nuclei_area_fraction
        float(gray.std()),               # structure_contrast
    ], dtype=np.float32)


# --------------------------------------------------------------------------- #
# 3. Leak-free splitting
# --------------------------------------------------------------------------- #
def _make_cells(H: int, W: int, bs: int) -> list[tuple[int, int, int, int]]:
    cells = []
    for r0 in range(0, H - bs + 1, bs):
        for c0 in range(0, W - bs + 1, bs):
            cells.append((r0, r0 + bs, c0, c0 + bs))
    return cells


def _assign(n: int, cfg: Config, rng: np.random.Generator) -> list[str]:
    """Randomly label n units 'train'/'val'/'test', guaranteeing >=1 each."""
    order = rng.permutation(n)
    n_tr = max(1, int(round(n * cfg.train_frac)))
    n_va = max(1, int(round(n * cfg.val_frac)))
    n_va = min(n_va, max(1, n - n_tr - 1))
    labels = [""] * n
    for rank, idx in enumerate(order):
        labels[idx] = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")
    return labels


def _choose_mode(n_images: int, cfg: Config) -> str:
    if cfg.split_mode != "auto":
        return cfg.split_mode
    return "slide" if n_images >= 3 else "region"


# 4. Build the dataset

def build_dataset(cfg: Config) -> dict:
    """Build train/val/test arrays + a manifest from the real histology image(s)."""
    rng = np.random.default_rng(cfg.seed)
    images = load_images(cfg)
    hed = [hed_channels(im) for im in images]
    nuclei = [detect_nuclei(h[..., 0], cfg) for h in hed]
    mode = _choose_mode(len(images), cfg)
    p, K = cfg.patch_size, len(TARGET_NAMES)

    splits = ("train", "val", "test")
    n_want = {"train": cfg.n_train, "val": cfg.n_val, "test": cfg.n_test}
    bucket = {s: {"X": [], "Y": []} for s in splits}
    manifest: list[dict] = []
    qc_cells = None

    if mode == "slide":
        img_split = _assign(len(images), cfg, rng)
        per_img = {s: [i for i in range(len(images)) if img_split[i] == s] for s in splits}
        for s in splits:
            members = per_img[s] or [rng.integers(0, len(images))]  # safety
            for k in range(n_want[s]):
                img_i = int(members[k % len(members)])
                im, h, cen = images[img_i], hed[img_i], nuclei[img_i]
                H, W = im.shape[:2]
                r0 = int(rng.integers(0, H - p + 1)); c0 = int(rng.integers(0, W - p + 1))
                _add(bucket[s], manifest, im, h, cen, r0, c0, p, s, img_i, -1, cfg)
    else:  # region-level on the first image
        im, h, cen = images[0], hed[0], nuclei[0]
        H, W = im.shape[:2]
        bs = min(cfg.block_size, H, W)
        if bs < p + 16:
            raise ValueError("block_size must exceed patch_size by >= 16 px.")
        cells = _make_cells(H, W, bs)
        cell_split = _assign(len(cells), cfg, rng)
        qc_cells = list(zip(cells, cell_split))
        by_split = {s: [i for i in range(len(cells)) if cell_split[i] == s] for s in splits}
        for s in splits:
            ids = by_split[s]
            for _ in range(n_want[s]):
                cid = int(ids[rng.integers(0, len(ids))])
                cr0, cr1, cc0, cc1 = cells[cid]
                r0 = int(rng.integers(cr0, cr1 - p + 1)); c0 = int(rng.integers(cc0, cc1 - p + 1))
                _add(bucket[s], manifest, im, h, cen, r0, c0, p, s, 0, cid, cfg)

    result: dict = {"target_names": list(TARGET_NAMES), "split_mode": mode,
                    "n_images": len(images), "manifest": manifest}
    for s in splits:
        result[f"{s}_X"] = np.stack(bucket[s]["X"]).astype(np.float32)
        result[f"{s}_Y"] = np.stack(bucket[s]["Y"]).astype(np.float32)
    result["qc_image"] = images[0]
    result["qc_hed"] = hed[0]
    result["qc_centroids"] = nuclei[0]
    result["qc_cells"] = qc_cells
    return result


def _add(buf, manifest, im, h, cen, r0, c0, p, split, img_i, cell_id, cfg):
    ys = cen[:, 0] if len(cen) else np.empty(0)
    xs = cen[:, 1] if len(cen) else np.empty(0)
    rs = cen[:, 2] if len(cen) else np.empty(0)
    crop = im[r0:r0 + p, c0:c0 + p, :]
    hed_crop = h[r0:r0 + p, c0:c0 + p, :]
    y = _patch_targets(crop, hed_crop, ys, xs, rs, r0, c0, p)
    buf["X"].append(crop.copy())
    buf["Y"].append(y)
    row = {"patch_id": len(manifest), "image": img_i, "split": split,
           "cell_id": cell_id, "row": r0, "col": c0}
    for name, val in zip(TARGET_NAMES, y):
        row[name] = float(val)
    manifest.append(row)


def write_manifest(cfg: Config, ds: dict) -> None:
    import csv
    rows = ds["manifest"]
    cols = ["patch_id", "image", "split", "cell_id", "row", "col", *TARGET_NAMES]
    with open(cfg.manifest_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# PyTorch Dataset
# --------------------------------------------------------------------------- #
class PatchDataset(Dataset):
    """Patches -> tensors. Inputs are per-channel normalised; each target is
    z-scored with TRAIN statistics. Train split uses geometric augmentation only
    (flips / 90-deg rotations), which leaves every target exactly unchanged."""

    def __init__(self, X, Y, chan_mean, chan_std, y_mean, y_std, augment, seed=0):
        self.X = X
        self.Y = Y
        self.chan_mean = chan_mean.astype(np.float32)
        self.chan_std = chan_std.astype(np.float32)
        self.y_mean = y_mean.astype(np.float32)
        self.y_std = y_std.astype(np.float32)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.X)

    def _aug(self, img):
        if self.rng.random() < 0.5:
            img = img[:, ::-1, :]
        if self.rng.random() < 0.5:
            img = img[::-1, :, :]
        k = int(self.rng.integers(0, 4))
        if k:
            img = np.rot90(img, k=k, axes=(0, 1))
        return np.ascontiguousarray(img)

    def __getitem__(self, idx):
        img = self.X[idx]
        if self.augment:
            img = self._aug(img)
        img = (img - self.chan_mean) / self.chan_std
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float()
        y = (self.Y[idx] - self.y_mean) / self.y_std
        return x, torch.from_numpy(y).float()


def make_loaders(cfg: Config):
    ds = build_dataset(cfg)
    chan_mean = ds["train_X"].reshape(-1, 3).mean(axis=0)
    chan_std = ds["train_X"].reshape(-1, 3).std(axis=0) + 1e-6
    y_mean = ds["train_Y"].mean(axis=0)
    y_std = ds["train_Y"].std(axis=0) + 1e-6

    train_ds = PatchDataset(ds["train_X"], ds["train_Y"], chan_mean, chan_std,
                            y_mean, y_std, augment=True, seed=cfg.seed)
    val_ds = PatchDataset(ds["val_X"], ds["val_Y"], chan_mean, chan_std,
                          y_mean, y_std, augment=False)
    test_ds = PatchDataset(ds["test_X"], ds["test_Y"], chan_mean, chan_std,
                           y_mean, y_std, augment=False)

    g = torch.Generator().manual_seed(cfg.seed)
    loaders = (
        DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                   num_workers=cfg.num_workers, generator=g),
        DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                   num_workers=cfg.num_workers),
        DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                   num_workers=cfg.num_workers),
    )
    stats = dict(chan_mean=chan_mean, chan_std=chan_std, y_mean=y_mean, y_std=y_std)
    return loaders, stats, ds


if __name__ == "__main__":
    cfg = Config()
    d = build_dataset(cfg)
    print(f"split_mode={d['split_mode']}  images={d['n_images']}")
    for s in ("train", "val", "test"):
        Y = d[f"{s}_Y"]
        print(f"{s:5s} n={len(Y):4d}  target means: " +
              "  ".join(f"{n}={Y[:, i].mean():.2f}" for i, n in enumerate(d["target_names"])))
    print("total nuclei in image 0:", len(d["qc_centroids"]))
