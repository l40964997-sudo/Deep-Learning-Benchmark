"""
config.py
=========
Single source of truth for the benchmark: paths, the per-patch target vector,
the set of models to compare, the leak-free splitting policy, and all
training hyper-parameters.

The whole experiment is described by one dataclass so it can be printed,
logged, and serialised to JSON.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
import json

import torch


ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"


# The per-patch regression target is a VECTOR of real, image-derived signatures.
# In the real Holtman-lab task this vector is log1p gene expression of the top
# highly-variable genes measured by spatial transcriptomics at each spot; here
# (offline, with no ST data downloadable) we substitute a vector of genuine
# morphology / stain signatures computed from the pixels. The pipeline, the
# leak-free split, the Pearson metric and the benchmark are identical -- only
# the source of the target vector differs (see README).
TARGET_NAMES: tuple[str, ...] = (
    "nuclei_count",          # number of detected nuclei in the patch
    "hematoxylin_density",   # mean hematoxylin (nuclear / DNA stain) intensity
    "dab_density",           # mean DAB intensity -- the IHC marker, the closest
                             # analog here to a measured protein/gene expression level
    "mean_nucleus_radius",   # mean detected-nucleus radius (morphology / size)
    "nuclei_area_fraction",  # fraction of patch area covered by nuclei
    "structure_contrast",    # grayscale std -- local texture / cellular heterogeneity
)


@dataclass
class Config:
    # ---- reproducibility ---------------------------------------------------
    seed: int = 42

    # ---- data --------------------------------------------------------------
    # data_dir=None  -> use the real histology image bundled with scikit-image
    #                   (skimage.data.immunohistochemistry); fully offline.
    # data_dir="..." -> a folder of your own RGB histology tiles
    #                   (e.g. brain-histology crops, or HEST patches).
    data_dir: str | None = None
    patch_size: int = 64
    n_train: int = 2000          # patches sampled from the TRAIN region(s)
    n_val: int = 400
    n_test: int = 400

    # Leak-free splitting.
    #   "auto"  : slide-level if >=3 images are supplied, else region-level.
    #   "slide" : assign whole images (slides) to train/val/test  -- the real
    #             spatial-transcriptomics protocol.
    #   "region": one image is partitioned into a grid of `block_size` cells and
    #             whole cells are assigned to splits; crops are sampled inside a
    #             single cell, so no pixels are shared across splits while the
    #             signature distributions stay matched. Used as a within-slide
    #             stand-in when only one image is available.
    split_mode: str = "auto"
    block_size: int = 96         # cell size for the region-level split (> patch+16)
    train_frac: float = 0.625    # fraction of cells/slides for training
    val_frac: float = 0.1875     # fraction of cells/slides for validation

    # nuclei detection (Laplacian-of-Gaussian blobs on the hematoxylin channel)
    blob_min_sigma: float = 2.0
    blob_max_sigma: float = 6.0
    blob_num_sigma: int = 5
    blob_threshold: float = 0.06

    # ---- models to benchmark ----------------------------------------------
    # Any subset of MODEL_REGISTRY keys in models.py. The default set is three
    # compact CNNs that train fast on CPU and are all run on the real pixels.
    # "resnet18" is also available (--models small_cnn wide_cnn deep_cnn resnet18)
    # but trains from scratch here because pretrained weights need network
    # access that is unavailable offline -- see README.
    models: tuple[str, ...] = ("small_cnn", "wide_cnn", "deep_cnn")
    dropout: float = 0.2

    # ---- optimisation ------------------------------------------------------
    epochs: int = 46
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_patience: int = 4
    early_stop_patience: int = 8

    # ---- system ------------------------------------------------------------
    num_workers: int = 0
    device: str = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")

    # ---- derived paths -----------------------------------------------------
    @property
    def outputs(self) -> Path:
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        return OUTPUTS

    @property
    def figures(self) -> Path:
        FIGURES.mkdir(parents=True, exist_ok=True)
        return FIGURES

    @property
    def model_path(self) -> Path:
        return self.outputs / "best_model.pt"

    @property
    def benchmark_path(self) -> Path:
        return self.outputs / "benchmark.json"

    @property
    def manifest_path(self) -> Path:
        return self.outputs / "manifest.csv"

    @property
    def n_targets(self) -> int:
        return len(TARGET_NAMES)

    def to_json(self) -> str:
        d = asdict(self)
        d["targets"] = list(TARGET_NAMES)
        return json.dumps(d, indent=2, default=str)
