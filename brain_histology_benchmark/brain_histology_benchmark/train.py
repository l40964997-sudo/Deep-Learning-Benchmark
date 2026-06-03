"""
train.py
========
Train one model (multi-target regression) with early stopping and a plateau LR
scheduler, keeping the checkpoint with the best validation loss.

Targets are standardised inside the dataset; `predict` converts predictions
back to real units (a length-K vector per patch) for reporting and metrics.
"""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn as nn

from config import Config
from models import build_model, num_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


@torch.no_grad()
def predict(model, loader, y_mean, y_std, device):
    """Return (Y_true, Y_pred) as (N, K) arrays in real (un-standardised) units."""
    model.eval()
    trues, preds = [], []
    ym = np.asarray(y_mean, dtype=np.float32)
    ys = np.asarray(y_std, dtype=np.float32)
    for x, y in loader:
        out = model(x.to(device)).cpu().numpy()
        preds.append(out * ys + ym)
        trues.append(y.numpy() * ys + ym)
    return np.concatenate(trues), np.concatenate(preds)


def _epoch(model, loader, criterion, optimizer, device) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
        n += len(x)
    return total / n


@torch.no_grad()
def _val_loss(model, loader, criterion, device) -> float:
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        total += criterion(model(x), y).item() * len(x)
        n += len(x)
    return total / n


def train_model(cfg: Config, model_name: str, loaders, stats, verbose: bool = True) -> dict:
    """Train `model_name` and return a history dict (includes the fitted model)."""
    train_loader, val_loader, _ = loaders
    device = cfg.device
    set_seed(cfg.seed)

    model = build_model(model_name, cfg.n_targets, cfg.dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=cfg.lr_patience)

    history = {"model_name": model_name, "train_loss": [], "val_loss": [], "lr": []}
    best_val, best_state, bad = float("inf"), None, 0
    t0 = time.time()

    if verbose:
        print(f"\n[{model_name}] {num_parameters(model):,} parameters on {device}")
    for epoch in range(1, cfg.epochs + 1):
        tr = _epoch(model, train_loader, criterion, optimizer, device)
        va = _val_loss(model, val_loader, criterion, device)
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        scheduler.step(va)

        flag = ""
        if va < best_val - 1e-5:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad, flag = 0, "  <-- best"
        else:
            bad += 1
        if verbose:
            print(f"  epoch {epoch:3d}/{cfg.epochs}  train {tr:.4f}  val {va:.4f}{flag}")
        if bad >= cfg.early_stop_patience:
            if verbose:
                print(f"  early stop at epoch {epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history["best_val_loss"] = best_val
    history["seconds"] = time.time() - t0
    history["n_params"] = int(num_parameters(model))
    history["model"] = model
    return history
