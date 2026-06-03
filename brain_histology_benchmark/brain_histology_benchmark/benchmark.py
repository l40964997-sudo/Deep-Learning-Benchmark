"""
benchmark.py
============
Run the full architecture benchmark on one real-pixel dataset:

    for each model in cfg.models:
        train -> predict on test -> per-target Pearson

then rank the models, save the best checkpoint, and write all artefacts:
    outputs/benchmark.json   - every model's scores + the mean baseline
    outputs/manifest.csv     - one row per patch (split, location, targets)
    outputs/best_model.pt    - weights + stats + config of the winner
    outputs/figures/*.png    - the benchmark figures
"""
from __future__ import annotations

import json

import numpy as np
import torch

from config import Config, TARGET_NAMES
from train import train_model, predict
from data import write_manifest
import evaluate as ev


def run_benchmark(cfg: Config, loaders, stats, ds: dict) -> dict:
    _, _, test_loader = loaders
    results, histories = {}, {}

    for name in cfg.models:
        hist = train_model(cfg, name, loaders, stats, verbose=True)
        Y_true, Y_pred = predict(hist["model"], test_loader,
                                 stats["y_mean"], stats["y_std"], cfg.device)
        results[name] = ev.summarise_model(Y_true, Y_pred, hist)
        histories[name] = hist

    # rank by mean test Pearson
    best = max(results, key=lambda n: results[n]["mean_pearson"])

    # mean baseline: predict each target's training mean -> zero correlation
    baseline = {"mean_pearson": 0.0,
                "per_target_pearson": {n: 0.0 for n in TARGET_NAMES},
                "note": "constant (per-target mean) predictor; Pearson is 0 by definition"}

    payload = {
        "split_mode": ds["split_mode"],
        "n_images": ds["n_images"],
        "n_train": int(len(ds["train_Y"])),
        "n_val": int(len(ds["val_Y"])),
        "n_test": int(len(ds["test_Y"])),
        "targets": list(TARGET_NAMES),
        "models": results,
        "baseline": baseline,
        "best_model": best,
    }
    with open(cfg.benchmark_path, "w") as f:
        json.dump(payload, f, indent=2)

    # save the winning model with everything needed to reload it
    best_model = histories[best]["model"]
    torch.save({
        "model_name": best,
        "state_dict": best_model.state_dict(),
        "stats": {k: np.asarray(v).tolist() for k, v in stats.items()},
        "target_names": list(TARGET_NAMES),
        "config": cfg.to_json(),
    }, cfg.model_path)

    write_manifest(cfg, ds)

    # figures
    Y_true, Y_pred = predict(best_model, test_loader,
                             stats["y_mean"], stats["y_std"], cfg.device)
    ev.plot_benchmark(cfg, results, best)
    ev.plot_per_target(cfg, results)
    ev.plot_pred_vs_true(cfg, Y_true, Y_pred, best)
    ev.plot_training_curves(cfg, histories)
    ev.plot_label_qc(cfg, ds)

    return payload
