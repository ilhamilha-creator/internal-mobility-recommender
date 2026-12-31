"""Ablation evaluation harness.

Stages (cumulative, matching the brief):
  popularity → +content → +ALS → +LightGCN/TwoTower → +SASRec → +DCN-v2
  → +LinUCB → +re-ranking (MMR + tremplin quota)

Ground truth: positive test-split interactions per user. Metrics with bootstrap
CIs, overall + per-segment (cold/hot, site, seniority, gender_sim).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.common import artifacts_path, experiments_path, load_config, save_json, set_seed
from src.data.store import load_dataset
from src.eval.metrics import (bootstrap_ci, coverage_at_k, evaluate_rankings,
                              gini, intra_list_diversity, ndcg_at_k)
from src.rerank.linucb import bonus as linucb_bonus
from src.rerank.mmr import mmr_rerank

POSITIVE = {"application", "assignment_success", "assignment_partial",
            "assignment_failure", "formation_completion"}
ALL_MODELS = ["popularity", "rules", "content", "als", "lightgcn", "tower",
              "sasrec", "dcn"]


def load_scores(cfg: dict, name: str) -> np.ndarray | None:
    p = artifacts_path(cfg, f"scores_{name}.npz")
    if not p.exists():
        return None
    return np.load(p)["scores"].astype(np.float32)


def zscore(m: np.ndarray) -> np.ndarray:
    mu, sd = m.mean(), m.std() + 1e-9
    return (m - mu) / sd


def ground_truth(ds) -> dict[str, set[str]]:
    z = np.load(artifacts_path(load_config(), "features.npz"), allow_pickle=True)
    item_ids = z["item_ids"]
    iidx = {item_id: idx for idx, item_id in enumerate(item_ids)}
    gt: dict[str, set[str]] = {}
    test = ds.test
    for r in test[test.event_type.isin(POSITIVE)].itertuples():
        gt.setdefault(r.collaborateur_id, set()).add(r.item_id)
    return gt


def rankings_from_scores(scores: np.ndarray, user_ids: np.ndarray,
                         item_ids: np.ndarray, users: list[str], k: int = 50) -> dict[str, list[str]]:
    uidx = {u: i for i, u in enumerate(user_ids)}
    out = {}
    for u in users:
        if u not in uidx:
            continue
        row = scores[uidx[u]]
        top = np.argpartition(-row, min(k, len(row) - 1))[:k]
        top = top[np.argsort(-row[top])]
        out[u] = [item_ids[i] for i in top]
    return out


def user_segments(ds, users: list[str]) -> dict[str, dict[str, str]]:
    u = ds.users.set_index("collaborateur_id")
    inter_train = ds.interactions[ds.train_mask] if ds.train_mask is not None else ds.interactions
    cnt = inter_train.groupby("collaborateur_id").size()
    seg = {}
    for uid in users:
        if uid not in u.index:
            continue
        r = u.loc[uid]
        sen = "junior" if r.seniority_months < 24 else ("mid" if r.seniority_months < 72 else "senior")
        seg[uid] = dict(
            cold_hot="cold" if cnt.get(uid, 0) < 3 else "hot",
            site=r.site, seniority=sen, gender=r.gender_sim,
        )
    return seg


def eval_stage(name: str, ranked: dict[str, list[str]], gt: dict[str, set[str]],
               ds, cfg, catalog: set[str]) -> dict:
    users = [u for u in ranked if u in gt]
    m = evaluate_rankings(ranked, gt, ks=tuple(cfg["eval"]["ks"]))
    all_lists = [ranked[u] for u in users]
    m["coverage@10"] = coverage_at_k(all_lists, catalog, 10)
    m["gini_recs"] = gini(pd.Series([it for rk in all_lists for it in rk[:10]]).value_counts().values)
    item_comp, item_idx = _item_comp(cfg), _item_idx(cfg)
    m["diversity@10"] = float(np.mean([
        intra_list_diversity(ranked[u][:10], item_comp, item_idx) for u in users[:200]
    ])) if users else 0.0
    # bootstrap CI on ndcg@10
    vals = np.array([ndcg_at_k(ranked[u], gt[u], 10) for u in users])
    lo, hi = bootstrap_ci(vals, n_boot=cfg["eval"]["n_bootstrap"], seed=cfg["seed"])
    m["ndcg@10_ci"] = [lo, hi]
    # per-segment ndcg@10
    seg = user_segments(ds, users)
    m["segments"] = {}
    for attr in ["cold_hot", "site", "seniority", "gender"]:
        groups = {}
        for u in users:
            groups.setdefault(seg[u][attr], []).append(u)
        m["segments"][attr] = {
            g: float(np.mean([ndcg_at_k(ranked[u], gt[u], 10) for u in us])) if us else 0.0
            for g, us in groups.items()
        }
    return m


_ITEM_COMP = None
_ITEM_IDX = None


def _item_comp(cfg):
    global _ITEM_COMP
    if _ITEM_COMP is None:
        _ITEM_COMP = np.load(artifacts_path(cfg, "features.npz"))["item_comp"]
    return _ITEM_COMP


def _item_idx(cfg):
    global _ITEM_IDX
    if _ITEM_IDX is None:
        _ITEM_IDX = {item_id: idx for idx, item_id in enumerate(np.load(artifacts_path(cfg, "features.npz"))["item_ids"])}
    return _ITEM_IDX


def stage_rankings(cfg, ds, stage: str, scores_cache: dict) -> dict[str, list[str]]:
    """Return top-50 rankings per test user for an ablation stage."""
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    user_ids, item_ids = z["user_ids"], z["item_ids"]
    gt = ground_truth(ds)
    users = sorted(gt.keys())
    uidx = {u: i for i, u in enumerate(user_ids)}
    present_users = [u for u in users if u in uidx]
    ui = np.array([uidx[u] for u in present_users])

    def fused(names):
        mats = []
        for n in names:
            m = load_scores(cfg, n)
            if m is not None:
                mats.append(zscore(m))
        return np.mean(mats, axis=0) if mats else np.zeros((len(user_ids), len(item_ids)), np.float32)

    if stage == "popularity":
        S = load_scores(cfg, "popularity")
    elif stage == "content":
        S = load_scores(cfg, "content")
    elif stage == "als":
        S = fused(["content", "als"])
    elif stage == "retrieval":
        S = fused(["content", "als", "lightgcn", "tower"])
    elif stage == "sasrec":
        S = fused(["content", "als", "lightgcn", "tower", "sasrec"])
    elif stage == "dcn":
        S = load_scores(cfg, "dcn")
    elif stage in ("linucb", "rerank"):
        from src.rerank.linucb import apply_exploration
        # production base = best offline stage: retrieval ensemble + SASRec
        S = fused(["content", "als", "lightgcn", "tower", "sasrec"])
        k_pool = 200
        item_comp = _item_comp(cfg)
        z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
        n_explore = 1  # chosen on validation: bounded offline cost (~0.01 NDCG)
        ranked = {}
        for u in present_users:
            row = S[uidx[u]]
            pool = np.argpartition(-row, min(k_pool, len(row) - 1))[:k_pool]
            us = np.full(len(pool), uidx[u])
            b = linucb_bonus(cfg, ds, us, pool)
            sel = apply_exploration(row, pool, b, k=10, n_explore=n_explore)
            chosen = set(sel)
            rest = [int(i) for i in pool if int(i) not in chosen]
            rest.sort(key=lambda i: -row[i])
            all_idx = (sel + rest)[:50]
            ranked[u] = [item_ids[i] for i in all_idx]
            if stage == "rerank":
                # MMR selects a DIVERSE top-10 out of the top-50 pool
                pool50_ids = [item_ids[i] for i in all_idx[:50]]
                idx50 = all_idx[:50]
                sub_scores = row[idx50]
                trem = z["item_is_tremplin"][idx50] > 0
                mmr_top = mmr_rerank(sub_scores, pool50_ids, item_comp, _item_idx(cfg),
                                     k=10, lam=cfg["rerank"]["mmr_lambda"],
                                     tremplin_mask=trem,
                                     quota=cfg["rerank"]["tremplin_quota"])
                chosen2 = set(mmr_top)
                tail = [i for i in ranked[u] if i not in chosen2]
                ranked[u] = (mmr_top + tail)[:50]
        return ranked
    else:
        raise ValueError(stage)
    return rankings_from_scores(S, user_ids, item_ids, present_users, k=50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ds = load_dataset(cfg)
    ds.split_masks(cfg)
    t0 = time.time()

    stages = ["popularity", "content", "als", "retrieval", "sasrec",
              "dcn", "linucb", "rerank"]
    results = {}
    catalog = set(np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)["item_ids"].tolist())
    for st in stages:
        ranked = stage_rankings(cfg, ds, st, {})
        results[st] = eval_stage(st, ranked, ground_truth(ds), ds, cfg, catalog)
        print(f"[eval] {st}: ndcg@10={results[st]['ndcg@10']:.4f} "
              f"recall@10={results[st]['recall@10']:.4f} ({time.time()-t0:.0f}s)")

    out = experiments_path(cfg, "eval_results.json")
    save_json({"config": {"ks": cfg["eval"]["ks"], "seed": cfg["seed"]},
               "stages": results}, out)
    print(f"[eval] results -> {out}")

    # lightweight MLflow tracking (local file store, no server needed)
    try:
        import mlflow
        mlflow.set_tracking_uri(str(experiments_path(cfg, "mlruns")))
        mlflow.set_experiment("intern-mobility-ablation")
        with mlflow.start_run(run_name=f"ablation-seed{cfg['seed']}"):
            mlflow.log_params({"seed": cfg["seed"], "ks": str(cfg["eval"]["ks"]),
                               "n_bootstrap": cfg["eval"]["n_bootstrap"]})
            for st, m in results.items():
                mlflow.log_metrics({f"{st}/{k.replace('@','_at_')}": v
                                    for k, v in m.items() if isinstance(v, float)})
            mlflow.log_artifact(str(out))
        print("[eval] mlflow run logged")
    except Exception as e:  # pragma: no cover
        print(f"[eval] mlflow skipped: {e}")


if __name__ == "__main__":
    main()
