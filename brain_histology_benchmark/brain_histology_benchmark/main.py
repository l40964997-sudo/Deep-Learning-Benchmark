"""
main.py
=======
End-to-end:

    real histology image(s)  ->  per-patch signature vectors  ->  benchmark
    several CNN architectures  ->  rank by test Pearson correlation

Usage
-----
    python main.py                                  # bundled real image, default models
    python main.py --epochs 60                      # override a hyper-parameter
    python main.py --models small_cnn deep_cnn resnet18   # add a standard backbone
    python main.py --data_dir ./tiles               # your own histology tiles
                                                     # (>=3 images => slide-level split)
"""
from __future__ import annotations

import argparse

from config import Config, TARGET_NAMES
from data import make_loaders
from train import set_seed
from benchmark import run_benchmark


def parse_args() -> Config:
    p = argparse.ArgumentParser(description="Benchmark CNNs for signature regression on real histology.")
    p.add_argument("--data_dir", type=str, default=None,
                   help="Folder of RGB histology images. Omit to use the bundled image.")
    p.add_argument("--models", nargs="+", default=None,
                   help="Subset of: small_cnn wide_cnn deep_cnn resnet18")
    p.add_argument("--split_mode", type=str, default=None, choices=["auto", "slide", "region"])
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--patch_size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()

    cfg = Config()
    if a.models is not None:
        cfg.models = tuple(a.models)
    for k in ("data_dir", "split_mode", "epochs", "patch_size", "seed"):
        v = getattr(a, k)
        if v is not None:
            setattr(cfg, k, v)
    return cfg


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    print(f"Config:\n{cfg.to_json()}\n")

    loaders, stats, ds = make_loaders(cfg)

    print("=" * 70)
    print(f"DATASET  (real histology patches; split = {ds['split_mode']}-level, "
          f"{ds['n_images']} image(s))")
    print("=" * 70)
    for s in ("train", "val", "test"):
        Y = ds[f"{s}_Y"]
        print(f"  {s:5s} n={len(Y):4d}   " +
              "  ".join(f"{n}:{Y[:, i].mean():.2f}" for i, n in enumerate(TARGET_NAMES)))
    print(f"  nuclei detected in source image: {len(ds['qc_centroids'])}\n")

    payload = run_benchmark(cfg, loaders, stats, ds)

    print("\n" + "=" * 70)
    print("BENCHMARK RESULTS  (mean test Pearson r over all targets)")
    print("=" * 70)
    rows = sorted(payload["models"].items(),
                  key=lambda kv: kv[1]["mean_pearson"], reverse=True)
    print(f"  {'model':12s}{'mean Pearson':>14s}{'params':>12s}{'train s':>10s}")
    for name, m in rows:
        print(f"  {name:12s}{m['mean_pearson']:14.3f}{m['n_params']:12,}{m['seconds']:10.0f}")
    print(f"  {'baseline':12s}{0.0:14.3f}{'-':>12s}{'-':>10s}")
    print(f"\n  Best model: {payload['best_model']}")
    print(f"  Benchmark : {cfg.benchmark_path}")
    print(f"  Manifest  : {cfg.manifest_path}")
    print(f"  Figures   : {cfg.figures}")
    print("=" * 70)


if __name__ == "__main__":
    main()
