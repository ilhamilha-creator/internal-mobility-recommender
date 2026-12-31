"""Ranking metrics + fairness/diversity metrics + bootstrap CIs."""
from __future__ import annotations

import numpy as np


def _dcg(rels: np.ndarray) -> float:
    return float(np.sum(rels / np.log2(np.arange(2, len(rels) + 2))))


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    rels = np.array([1.0 if it in relevant else 0.0 for it in ranked[:k]])
    ideal = np.sort(rels)[::-1]
    return _dcg(rels) / (_dcg(ideal) + 1e-12)


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr(ranked: list[str], relevant: set[str]) -> float:
    for i, it in enumerate(ranked):
        if it in relevant:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_rankings(ranked_lists: dict[str, list[str]],
                      ground_truth: dict[str, set[str]],
                      ks=(5, 10, 20)) -> dict:
    """ranked_lists/ground_truth keyed by user id. Returns mean metrics."""
    out = {f"ndcg@{k}": [] for k in ks}
    out.update({f"recall@{k}": [] for k in ks})
    out["mrr"] = []
    users = [u for u in ranked_lists if u in ground_truth]
    for u in users:
        rel = ground_truth[u]
        rk = ranked_lists[u]
        for k in ks:
            out[f"ndcg@{k}"].append(ndcg_at_k(rk, rel, k))
            out[f"recall@{k}"].append(recall_at_k(rk, rel, k))
        out["mrr"].append(mrr(rk, rel))
    return {k: float(np.mean(v)) if v else 0.0 for k, v in out.items()}


def coverage_at_k(all_ranked: list[list[str]], catalog: set[str], k: int) -> float:
    seen = {it for rk in all_ranked for it in rk[:k]}
    return len(seen) / max(1, len(catalog))


def gini(values) -> float:
    v = np.sort(np.asarray(values, dtype=float))
    v = v[v > 0]
    if len(v) == 0 or v.sum() == 0:
        return 0.0
    n = len(v)
    return float((2 * np.sum(np.arange(1, n + 1) * v)) / (n * v.sum()) - (n + 1) / n)


def intra_list_diversity(ranked: list[str], item_comp: np.ndarray,
                         item_idx: dict[str, int]) -> float:
    """Mean pairwise cosine distance between competence profiles in a list."""
    vecs = [item_comp[item_idx[it]] for it in ranked if it in item_idx]
    if len(vecs) < 2:
        return 0.0
    V = np.stack(vecs)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    sim = V @ V.T
    iu = np.triu_indices(len(V), k=1)
    return float(1.0 - sim[iu].mean())


def bootstrap_ci(values: np.ndarray, n_boot: int = 500, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    if len(vals) == 0:
        return (0.0, 0.0)
    boots = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))
