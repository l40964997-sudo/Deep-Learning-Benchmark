"""
run_one.py
==========
Train ONE model and cache everything needed to assemble the benchmark later:
its test predictions, per-target Pearson, parameter count, timing, and the
fitted weights. This lets the benchmark be built incrementally (one model per
process) so each call stays within its time budget.

Usage:  python run_one.py <model_name> [epochs]
Writes:  outputs/cache/<model_name>.npz   (Y_true, Y_pred, meta)
         outputs/cache/<model_name>.pt    (state_dict)
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)

from config import Config, TARGET_NAMES
from data import make_loaders, write_manifest
from train import train_model, predict
import evaluate as ev


def main():
    name = sys.argv[1]
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 22

    cfg = Config()
    cfg.epochs = epochs
    cache = cfg.outputs / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    loaders, stats, ds = make_loaders(cfg)

    # Persist the shared dataset artefacts once (manifest + QC arrays + stats),
    # so the assembler can rebuild figures without retraining.
    if not (cache / "shared.npz").exists():
        write_manifest(cfg, ds)
        np.savez_compressed(
            cache / "shared.npz",
            qc_image=ds["qc_image"], qc_hed=ds["qc_hed"],
            qc_centroids=ds["qc_centroids"],
            split_mode=np.array(ds["split_mode"]),
            n_images=np.array(ds["n_images"]),
            n_train=np.array(len(ds["train_Y"])),
            n_val=np.array(len(ds["val_Y"])),
            n_test=np.array(len(ds["test_Y"])),
            y_mean=stats["y_mean"], y_std=stats["y_std"],
            chan_mean=stats["chan_mean"], chan_std=stats["chan_std"],
        )
        # qc_cells is a list of ((r0,r1,c0,c1), split) -> save as JSON
        if ds["qc_cells"] is not None:
            with open(cache / "qc_cells.json", "w") as f:
                json.dump([[list(b), s] for b, s in ds["qc_cells"]], f)

    hist = train_model(cfg, name, loaders, stats, verbose=True)
    Y_true, Y_pred = predict(hist["model"], loaders[2],
                             stats["y_mean"], stats["y_std"], cfg.device)
    pearson = ev.per_target_pearson(Y_true, Y_pred)

    np.savez_compressed(
        cache / f"{name}.npz",
        Y_true=Y_true, Y_pred=Y_pred, pearson=pearson,
        n_params=np.array(hist["n_params"]),
        seconds=np.array(hist["seconds"]),
        best_val=np.array(hist["best_val_loss"]),
        val_loss=np.array(hist["val_loss"]),
    )
    torch.save(hist["model"].state_dict(), cache / f"{name}.pt")
    print(f"\n[{name}] cached: mean Pearson={pearson.mean():.3f}  "
          f"params={hist['n_params']:,}  epochs={len(hist['val_loss'])}")


if __name__ == "__main__":
    main()
