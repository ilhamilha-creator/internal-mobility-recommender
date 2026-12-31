"""Re-ranking: LinUCB exploration bonus + MMR diversity + tremplin equity quota.

Order of operations (documented, deterministic):
  1. base score = DCN-v2 final score (+ optional LinUCB bonus)
  2. equity pre-pass: reserve quota slots for best tremplin projects
  3. greedy MMR fill for remaining slots: argmax score - lambda * max_sim(selected)
"""
from __future__ import annotations

import numpy as np


def mmr_rerank(scores: np.ndarray, item_ids: list[str], item_comp: np.ndarray,
               item_idx: dict[str, int], k: int, lam: float = 0.7,
               tremplin_mask: np.ndarray | None = None,
               quota: float = 0.15) -> list[str]:
    """scores: 1-D array aligned with item_ids. Returns top-k item ids."""
    n = len(scores)
    order = np.argsort(-scores)
    selected: list[int] = []
    remaining = set(order.tolist())

    # equity pre-pass: best tremplin items up to quota
    if tremplin_mask is not None and quota > 0:
        n_quota = int(round(k * quota))
        tremplin_order = [i for i in order.tolist() if tremplin_mask[i]]
        for i in tremplin_order[:n_quota]:
            selected.append(i)
            remaining.discard(i)

    # precompute normalized competence vectors for selected candidates
    vecs = item_comp / (np.linalg.norm(item_comp, axis=1, keepdims=True) + 1e-9)

    while len(selected) < k and remaining:
        best_i, best_val = None, -np.inf
        for i in list(remaining):
            if selected:
                sims = vecs[selected] @ vecs[i]
                max_sim = float(sims.max())
            else:
                max_sim = 0.0
            val = scores[i] - lam * max_sim
            if val > best_val:
                best_val, best_i = val, i
        if best_i is None:
            break
        selected.append(best_i)
        remaining.discard(best_i)
    return [item_ids[i] for i in selected]
