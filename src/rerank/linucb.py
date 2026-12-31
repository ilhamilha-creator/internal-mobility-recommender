"""Contextual LinUCB over items for exploration in re-ranking.

Arm = item. Context x(u,i) = the 12 DCN feature dimensions (reused, cached).
A_i, b_i updated from TRAIN-split logged interactions only, reward =
normalized positive signal in [0,1]. Bonus = alpha * sqrt(x' A_i^-1 x).
Cold items keep A_i = I → maximal uncertainty bonus → systematic exploration.
"""
from __future__ import annotations

import argparse

import numpy as np

from src.common import artifacts_path, load_config, save_json
from src.data.store import load_dataset
from src.models.dcn import _features_for_pairs

D = 12  # feature dim (must match _features_for_pairs output)


def fit(cfg: dict, ds, seed: int = 0) -> dict:
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    uidx = {u: i for i, u in enumerate(z["user_ids"])}
    iidx = {item_id: idx for idx, item_id in enumerate(z["item_ids"])}
    I = len(z["item_ids"])
    alpha = cfg["rerank"]["linucb_alpha"]

    mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    inter = ds.interactions[mask]
    inter = inter[inter.reward > 0]

    # aggregate per (u,i): mean reward
    pairs = {}
    for r in inter.itertuples():
        u, i = uidx.get(r.collaborateur_id), iidx.get(r.item_id)
        if u is None or i is None:
            continue
        pairs.setdefault((u, i), []).append(min(1.0, r.reward / 15.0))
    items = sorted({i for _, i in pairs})
    us = np.array([p[0] for p in pairs]); ii = np.array([p[1] for p in pairs])
    rr = np.array([np.mean(pairs[(u, i)]) for u, i in pairs])

    X, _, _ = _features_for_pairs(cfg, ds, us, ii, chunk=50_000)
    X = X[:, :D]

    A = np.tile(np.eye(D, dtype=np.float64), (I, 1, 1))
    b = np.zeros((I, D), dtype=np.float64)
    for x, i, r in zip(X, ii, rr):
        A[i] += np.outer(x, x)
        b[i] += r * x

    np.savez_compressed(
        artifacts_path(cfg, "linucb.npz"),
        A=A.astype(np.float32), b=b.astype(np.float32), alpha=np.float32(alpha),
    )
    save_json({"model": "linucb", "alpha": alpha, "n_pairs": len(pairs), "dim": D},
              artifacts_path(cfg, "model_linucb.json"))
    print(f"[linucb] fit on {len(pairs)} pairs, alpha={alpha}")
    return {"A": A, "b": b}


def bonus(cfg: dict, ds, u_ids: np.ndarray, i_ids: np.ndarray) -> np.ndarray:
    """UCB bonus for candidate pairs (positional indices)."""
    z = np.load(artifacts_path(cfg, "linucb.npz"))
    A, b, alpha = z["A"].astype(np.float64), z["b"].astype(np.float64), float(z["alpha"])
    X, _, _ = _features_for_pairs(cfg, ds, u_ids, i_ids, chunk=50_000)
    X = X[:, :D]
    out = np.zeros(len(u_ids))
    for j in range(len(u_ids)):
        i = int(i_ids[j])
        Ainv = np.linalg.inv(A[i] + 1e-3 * np.eye(D))
        out[j] = alpha * float(np.sqrt(max(0.0, X[j] @ Ainv @ X[j])))
    return out


def apply_exploration(base_scores: np.ndarray, pool: np.ndarray,
                      bonuses: np.ndarray, k: int = 10,
                      n_explore: int = 1) -> list[int]:
    """Slot-based exploration: top-(k-n) by base score + n slots filled by the
    highest UCB bonus among the remaining pool candidates.

    Chosen over additive bonuses because it preserves the exploit ranking —
    the offline cost of exploration is bounded and measurable (see eval).
    Returns item indices ordered exploit-first then explore slots appended
    at the end of the list (positions k-n .. k-1 conceptually; we interleave
    by placing explore picks right after the exploit block for transparency).
    """
    order = np.argsort(-base_scores[pool])
    exploit = [int(pool[j]) for j in order[: max(0, k - n_explore)]]
    rest_pos = order[max(0, k - n_explore):]
    rest = [int(pool[j]) for j in rest_pos]
    explore = []
    if n_explore > 0 and len(rest):
        b_rest = bonuses[rest_pos] if len(bonuses) == len(pool) else bonuses[:len(rest)]
        ex_order = np.argsort(-np.asarray(b_rest))[:n_explore]
        explore = [rest[j] for j in ex_order]
    chosen = set(exploit) | set(explore)
    # fill any shortfall with next-best base scores outside pool choices
    tail = [int(i) for i in np.argsort(-base_scores) if int(i) not in chosen]
    merged = exploit + explore
    for i in tail:
        if len(merged) >= k:
            break
        merged.append(i)
    return merged[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fit(cfg, load_dataset(cfg))


if __name__ == "__main__":
    main()
