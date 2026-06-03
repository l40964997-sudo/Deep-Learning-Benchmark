"""
assemble.py
===========
Combine the per-model caches written by run_one.py into the final benchmark
artefacts -- without retraining anything:

    outputs/benchmark.json   - every model's scores + the mean baseline + winner
    outputs/best_model.pt    - the winning model's weights + stats + config
    outputs/figures/*.png    - all benchmark figures
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from config import Config, TARGET_NAMES
from models import build_model
import evaluate as ev


def main():
    cfg = Config()
    cache = cfg.outputs / "cache"
    shared = np.load(cache / "shared.npz", allow_pickle=True)

    model_names = list(cfg.models)
    results, histories = {}, {}
    best_arrays = {}

    for name in model_names:
        d = np.load(cache / f"{name}.npz")
        pearson = d["pearson"]
        results[name] = {
            "mean_pearson": float(pearson.mean()),
            "per_target_pearson": {n: float(v) for n, v in zip(TARGET_NAMES, pearson)},
            "n_params": int(d["n_params"]),
            "seconds": float(d["seconds"]),
            "best_val_loss_standardised_mse": float(d["best_val"]),
        }
        histories[name] = {"val_loss": list(d["val_loss"])}
        best_arrays[name] = (d["Y_true"], d["Y_pred"])

    best = max(results, key=lambda n: results[n]["mean_pearson"])

    baseline = {"mean_pearson": 0.0,
                "per_target_pearson": {n: 0.0 for n in TARGET_NAMES},
                "note": "constant (per-target mean) predictor; Pearson is 0 by definition"}

    payload = {
        "split_mode": str(shared["split_mode"]),
        "n_images": int(shared["n_images"]),
        "n_train": int(shared["n_train"]),
        "n_val": int(shared["n_val"]),
        "n_test": int(shared["n_test"]),
        "targets": list(TARGET_NAMES),
        "models": results,
        "baseline": baseline,
        "best_model": best,
    }
    with open(cfg.benchmark_path, "w") as f:
        json.dump(payload, f, indent=2)

    # rebuild the winning model and save a clean checkpoint
    model = build_model(best, cfg.n_targets, cfg.dropout)
    model.load_state_dict(torch.load(cache / f"{best}.pt", map_location="cpu"))
    torch.save({
        "model_name": best,
        "state_dict": model.state_dict(),
        "stats": {"y_mean": shared["y_mean"].tolist(), "y_std": shared["y_std"].tolist(),
                  "chan_mean": shared["chan_mean"].tolist(), "chan_std": shared["chan_std"].tolist()},
        "target_names": list(TARGET_NAMES),
        "config": cfg.to_json(),
    }, cfg.model_path)

    # reconstruct the QC dict for figures
    qc_cells = None
    qcf = cache / "qc_cells.json"
    if qcf.exists():
        raw = json.load(open(qcf))
        qc_cells = [((b[0], b[1], b[2], b[3]), s) for b, s in raw]
    ds = {
        "qc_image": shared["qc_image"], "qc_hed": shared["qc_hed"],
        "qc_centroids": shared["qc_centroids"], "qc_cells": qc_cells,
        "n_images": int(shared["n_images"]), "split_mode": str(shared["split_mode"]),
    }

    Yt, Yp = best_arrays[best]
    ev.plot_benchmark(cfg, results, best)
    ev.plot_per_target(cfg, results)
    ev.plot_pred_vs_true(cfg, Yt, Yp, best)
    ev.plot_training_curves(cfg, histories)
    ev.plot_label_qc(cfg, ds)

    # console summary
    print("=" * 66)
    print("BENCHMARK  (mean test Pearson r over all targets)")
    print("=" * 66)
    rows = sorted(results.items(), key=lambda kv: kv[1]["mean_pearson"], reverse=True)
    print(f"  {'model':12s}{'mean Pearson':>14s}{'params':>12s}{'train s':>10s}")
    for name, m in rows:
        print(f"  {name:12s}{m['mean_pearson']:14.3f}{m['n_params']:12,}{m['seconds']:10.0f}")
    print(f"  {'baseline':12s}{0.0:14.3f}{'-':>12s}{'-':>10s}")
    print(f"\n  Best model: {best}")
    print("=" * 66)


if __name__ == "__main__":
    main()
