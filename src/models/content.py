"""Content-Based recommender — cosine similarity on stored semantic embeddings.

Role: cold-start users/items and interpretable baseline. User/item embeddings
are fixed 48-d vectors built at generation time (competence-clustered).
"""
from __future__ import annotations

import argparse

import numpy as np

from src.common import artifacts_path, load_config, save_json


def fit_predict(cfg: dict) -> np.ndarray:
    """Return (U, I) cosine score matrix from features.npz embeddings."""
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    ue = z["user_emb"].astype(np.float32)
    ie = z["item_emb"].astype(np.float32)
    ue /= np.linalg.norm(ue, axis=1, keepdims=True) + 1e-9
    ie /= np.linalg.norm(ie, axis=1, keepdims=True) + 1e-9
    return ue @ ie.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    scores = fit_predict(cfg)
    np.savez_compressed(artifacts_path(cfg, "scores_content.npz"), scores=scores.astype(np.float32))
    save_json({"model": "content_based", "shape": list(scores.shape)},
              artifacts_path(cfg, "model_content.json"))
    print(f"[content] scores {scores.shape}")


if __name__ == "__main__":
    main()
