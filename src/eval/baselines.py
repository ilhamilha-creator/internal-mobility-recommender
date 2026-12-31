"""Baselines: global popularity + business-rule skill matching.

Both produce (U, I) score matrices in the same format as learned models so the
eval harness treats them uniformly.
"""
from __future__ import annotations

import argparse

import numpy as np

from src.common import artifacts_path, load_config, save_json
from src.data.store import load_dataset


def popularity_scores(cfg: dict) -> np.ndarray:
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    U, I = len(z["user_ids"]), len(z["item_ids"])
    return np.tile(z["item_pop"], (U, 1)).astype(np.float32)


def rules_scores(cfg: dict) -> np.ndarray:
    """Cosine overlap between user skill vector and item competence profile."""
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    uc = z["user_comp"].astype(np.float32)
    ic = z["item_comp"].astype(np.float32)
    uc /= np.linalg.norm(uc, axis=1, keepdims=True) + 1e-9
    ic /= np.linalg.norm(ic, axis=1, keepdims=True) + 1e-9
    return (uc @ ic.T).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    np.savez_compressed(artifacts_path(cfg, "scores_popularity.npz"),
                        scores=popularity_scores(cfg))
    np.savez_compressed(artifacts_path(cfg, "scores_rules.npz"),
                        scores=rules_scores(cfg))
    save_json({"models": ["popularity", "rules"]}, artifacts_path(cfg, "model_baselines.json"))
    print("[baselines] popularity + rules scores written")


if __name__ == "__main__":
    main()
