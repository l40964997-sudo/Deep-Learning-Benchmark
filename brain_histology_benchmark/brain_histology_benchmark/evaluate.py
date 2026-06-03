"""
evaluate.py
===========
Metrics and figures for the benchmark.

Headline metric: per-target **Pearson correlation** between predicted and true
signature values on the held-out test set, averaged over targets. Pearson is
used (rather than only MSE) because it cannot be gamed by predicting the mean:
a constant predictor has zero correlation by definition, which is exactly why a
mean baseline scores ~0 here.

Figures written to cfg.figures:
    benchmark_pearson.png   - mean test Pearson per model (the benchmark)
    per_target_pearson.png  - Pearson per target, per model
    pred_vs_true_best.png   - predicted vs true per target, for the best model
    training_curves.png     - validation loss per model
    label_qc.png            - provenance of the targets + the leak-free split
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

from config import Config, TARGET_NAMES

SPLIT_COLORS = {"train": "#2c7fb8", "val": "#f4a259", "test": "#d7263d"}
MODEL_COLORS = ["#2c7fb8", "#7b3294", "#d7263d", "#1a9850", "#f4a259", "#666666"]


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def per_target_pearson(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
    return np.array([_pearson(Y_true[:, k], Y_pred[:, k]) for k in range(Y_true.shape[1])])


def summarise_model(Y_true: np.ndarray, Y_pred: np.ndarray, history: dict) -> dict:
    pt = per_target_pearson(Y_true, Y_pred)
    return {
        "mean_pearson": float(pt.mean()),
        "per_target_pearson": {n: float(v) for n, v in zip(TARGET_NAMES, pt)},
        "n_params": history["n_params"],
        "seconds": history["seconds"],
        "best_val_loss_standardised_mse": history["best_val_loss"],
    }


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def plot_benchmark(cfg: Config, results: dict, best: str) -> None:
    names = list(results.keys())
    scores = [results[n]["mean_pearson"] for n in names]
    colors = [MODEL_COLORS[i % len(MODEL_COLORS)] for i in range(len(names))]
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    bars = ax.bar(names, scores, color=colors, width=0.6)
    for b, s in zip(bars, scores):
        ax.text(b.get_x() + b.get_width() / 2, s + 0.01, f"{s:.3f}",
                ha="center", va="bottom", fontsize=10)
    ax.axhline(0.0, color="#999999", lw=1, ls="--", label="mean baseline (0.00)")
    ax.set_ylabel("mean test Pearson r (higher = better)")
    ax.set_title("Architecture benchmark: signature prediction from real histology")
    ax.set_ylim(min(0, min(scores)) - 0.03, max(scores) + 0.12)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.margins(x=0.05)
    fig.savefig(cfg.figures / "benchmark_pearson.png", dpi=130)
    plt.close(fig)


def plot_per_target(cfg: Config, results: dict) -> None:
    names = list(results.keys())
    targets = list(TARGET_NAMES)
    x = np.arange(len(targets))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for i, n in enumerate(names):
        vals = [results[n]["per_target_pearson"][t] for t in targets]
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w,
               label=n, color=MODEL_COLORS[i % len(MODEL_COLORS)])
    ax.axhline(0.0, color="#999999", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(targets, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("test Pearson r")
    ax.set_title("Per-target performance by architecture")
    ax.legend(frameon=False, fontsize=9, ncol=len(names))
    fig.savefig(cfg.figures / "per_target_pearson.png", dpi=130)
    plt.close(fig)


def plot_pred_vs_true(cfg: Config, Y_true: np.ndarray, Y_pred: np.ndarray, best: str) -> None:
    K = Y_true.shape[1]
    cols = 3
    rows = int(np.ceil(K / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows),
                             constrained_layout=True)
    for k, ax in enumerate(axes.ravel()):
        if k >= K:
            ax.axis("off")
            continue
        yt, yp = Y_true[:, k], Y_pred[:, k]
        lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
        ax.scatter(yt, yp, s=10, alpha=0.4, color="#2c7fb8", edgecolor="none")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title(f"{TARGET_NAMES[k]}\nr = {_pearson(yt, yp):.3f}", fontsize=10)
        ax.set_xlabel("true"); ax.set_ylabel("pred")
    fig.suptitle(f"Predicted vs true per target — best model: {best}", fontsize=13)
    fig.savefig(cfg.figures / "pred_vs_true_best.png", dpi=130)
    plt.close(fig)


def plot_training_curves(cfg: Config, histories: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for i, (n, h) in enumerate(histories.items()):
        ax.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"],
                label=n, color=MODEL_COLORS[i % len(MODEL_COLORS)])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss (standardised MSE)")
    ax.set_title("Validation loss by architecture")
    ax.legend(frameon=False, fontsize=9)
    fig.savefig(cfg.figures / "training_curves.png", dpi=130)
    plt.close(fig)


def plot_label_qc(cfg: Config, ds: dict) -> None:
    img, hed, cen, cells = ds["qc_image"], ds["qc_hed"], ds["qc_centroids"], ds["qc_cells"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 10.5), constrained_layout=True)

    axes[0, 0].imshow(img)
    for y, x, r in cen:
        axes[0, 0].add_patch(Circle((x, y), r + 1, fill=False, color="lime", lw=0.5))
    axes[0, 0].set_title(f"Real histology + detected nuclei (n={len(cen)})")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(hed[..., 0], cmap="magma")
    axes[0, 1].set_title("Hematoxylin channel (nuclear stain)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(hed[..., 2], cmap="magma")
    axes[1, 0].set_title("DAB channel (IHC marker)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(img)
    if cells is not None:
        seen = set()
        for (r0, r1, c0, c1), split in cells:
            axes[1, 1].add_patch(Rectangle((c0, r0), c1 - c0, r1 - r0, fill=True,
                                 alpha=0.32, color=SPLIT_COLORS[split],
                                 label=split if split not in seen else None))
            seen.add(split)
        axes[1, 1].legend(loc="upper right", framealpha=0.9, fontsize=9)
        axes[1, 1].set_title("Leak-free region split (disjoint cells)")
    else:
        axes[1, 1].set_title(f"Slide-level split across {ds['n_images']} images")
    axes[1, 1].axis("off")

    fig.savefig(cfg.figures / "label_qc.png", dpi=130)
    plt.close(fig)
