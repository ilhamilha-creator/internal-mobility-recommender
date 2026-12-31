"""Implicit ALS (Hu-Koren-Volinsky) on weighted user-item interactions.

Signal weights: view=1 < click=3 < application=8 < completion=12 <
assignment_success=15 ; assignment_failure contributes confidence only.
Trained ONLY on the train temporal split — the split is the anti-leakage
contract for every model in this repo.
"""
from __future__ import annotations

import argparse

import numpy as np
import scipy.sparse as sp

from src.common import artifacts_path, load_config, save_json, set_seed
from src.data.store import load_dataset

SIGNAL_WEIGHT = {
    "view": 1, "click": 3, "application": 8, "formation_completion": 12,
    "assignment_success": 15, "assignment_partial": 10, "assignment_failure": 0,
}


def build_interaction_matrix(ds, user_idx, item_idx, mask=None) -> sp.csr_matrix:
    inter = ds.interactions if mask is None else ds.interactions[mask]
    rows, cols, vals = [], [], []
    for r in inter.itertuples():
        u, i = user_idx.get(r.collaborateur_id), item_idx.get(r.item_id)
        if u is None or i is None:
            continue
        w = SIGNAL_WEIGHT.get(r.event_type, 0)
        rows.append(u); cols.append(i); vals.append(w)
    # aggregate duplicates by sum
    R = sp.coo_matrix((vals, (rows, cols)), shape=(len(user_idx), len(item_idx))).tocsr()
    R.sum_duplicates()
    return R


def fit_als(R: sp.csr_matrix, factors: int = 64, reg: float = 0.08,
            iterations: int = 12, confidence: float = 40.0,
            seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Alternating ridge regression for implicit feedback. Returns (X, Y)."""
    rng = np.random.default_rng(seed)
    U, I = R.shape
    X = rng.normal(0, 0.1, size=(U, factors)).astype(np.float64)
    Y = rng.normal(0, 0.1, size=(I, factors)).astype(np.float64)
    C = R.copy().astype(np.float64)
    C.data = 1.0 + confidence * C.data  # confidence weights
    P = C.copy()
    P.data = np.ones_like(P.data)        # binary preference
    I_reg = reg * np.eye(factors)
    for it in range(iterations):
        # fix Y, solve X
        YtY = Y.T @ Y
        for u in range(U):
            idx = P.indices[P.indptr[u]:P.indptr[u + 1]]
            if len(idx) == 0:
                continue
            Cu = C[u, idx].toarray().ravel() if sp.issparse(C[u, idx]) else C[u, idx]
            A = YtY + I_reg + (Y[idx].T * (Cu - 1.0)) @ Y[idx]
            b = (Cu[:, None] * Y[idx]).sum(axis=0)
            X[u] = np.linalg.solve(A, b)
        # item side via CSC for efficient column access
        Cc = C.tocsc(); Pc = P.tocsc()
        XtX = X.T @ X
        for i in range(I):
            s, e = Pc.indptr[i], Pc.indptr[i + 1]
            users = Pc.indices[s:e]
            if len(users) == 0:
                continue
            Cu = np.asarray(Cc[users, i].todense()).ravel()
            A = XtX + I_reg + (X[users].T * (Cu - 1.0)) @ X[users]
            b = (Cu[:, None] * X[users]).sum(axis=0)
            Y[i] = np.linalg.solve(A, b)
    return X.astype(np.float32), Y.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ds = load_dataset(cfg)
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    user_ids, item_ids = z["user_ids"], z["item_ids"]
    user_idx = {u: i for i, u in enumerate(user_ids)}
    item_idx = {it: i for i, it in enumerate(item_ids)}

    train_mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    R = build_interaction_matrix(ds, user_idx, item_idx, mask=train_mask)
    print(f"[als] matrix {R.shape} nnz={R.nnz}")

    p = cfg["models"]["als"]
    X, Y = fit_als(R, factors=p["factors"], reg=p["reg"],
                   iterations=p["iterations"], confidence=p["confidence"],
                   seed=cfg["seed"])
    scores = X @ Y.T
    np.savez_compressed(artifacts_path(cfg, "scores_als.npz"), scores=scores.astype(np.float32))
    np.savez_compressed(artifacts_path(cfg, "als_factors.npz"), X=X, Y=Y)
    save_json({"model": "als", "factors": p["factors"], "shape": list(scores.shape)},
              artifacts_path(cfg, "model_als.json"))
    print(f"[als] done scores {scores.shape}")


if __name__ == "__main__":
    main()
