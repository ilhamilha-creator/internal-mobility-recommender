"""Strict temporal split: train < val < test. No timestamp may leak across folds."""
from __future__ import annotations

import argparse

import numpy as np

from src.common import data_path, load_config, load_pickle, save_json
from src.data.store import Dataset


def temporal_split(interactions, train_frac: float, val_frac: float):
    """Split by timestamp quantiles; returns boolean masks aligned to the frame."""
    ts = interactions["timestamp"].to_numpy()
    order = np.argsort(ts, kind="stable")
    n = len(ts)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    masks = np.zeros((3, n), dtype=bool)
    masks[0, order[:n_train]] = True
    masks[1, order[n_train:n_train + n_val]] = True
    masks[2, order[n_train + n_val:]] = True
    return masks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dd = data_path(cfg, "")
    inter = load_pickle(dd / "interactions.pkl")
    masks = temporal_split(inter, cfg["split"]["train_frac"], cfg["split"]["val_frac"])
    np.savez(dd / "temporal_split.npz", train=masks[0], val=masks[1], test=masks[2])

    stats = {}
    for name, m in zip(["train", "val", "test"], masks):
        sub = inter[m]
        stats[name] = dict(
            n=len(sub),
            t_min=int(sub.timestamp.min()), t_max=int(sub.timestamp.max()),
            users=sub.collaborateur_id.nunique(), items=sub.item_id.nunique(),
        )
    # leakage assertion (hard fail)
    assert stats["train"]["t_max"] < stats["val"]["t_min"], "train/val timestamp leak"
    assert stats["val"]["t_max"] < stats["test"]["t_min"], "val/test timestamp leak"
    save_json(stats, dd / "split_stats.json")
    print(f"[split] {stats}")


if __name__ == "__main__":
    main()
