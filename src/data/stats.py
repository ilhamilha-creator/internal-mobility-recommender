"""Descriptive statistics for the dataset + data card scaffold."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

import numpy as np

from src.common import data_path, load_config, load_pickle, save_json
from src.data.store import load_dataset


def gini(values) -> float:
    v = np.sort(np.asarray(values, dtype=float))
    v = v[v > 0]
    if len(v) == 0 or v.sum() == 0:
        return 0.0
    n = len(v)
    return float((2 * np.sum((np.arange(1, n + 1)) * v)) / (n * v.sum()) - (n + 1) / n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = load_dataset(cfg)
    dd = data_path(cfg, "")
    inter = ds.interactions

    per_user = inter.groupby("collaborateur_id").size()
    per_item = inter.groupby(["item_type", "item_id"]).size()
    proj_inter = inter[inter.item_type == "project"]
    item_pop = proj_inter.groupby("item_id").size().reindex(ds.projects.projet_id, fill_value=0)

    stats = dict(
        generated_at=datetime.now(timezone.utc).isoformat(),
        seed=cfg["seed"],
        counts=dict(
            competences=len(ds.competences), competence_links=len(ds.competence_links),
            formations=len(ds.formations), projects=len(ds.projects),
            collaborators=len(ds.users), interactions=len(inter),
            affectations=len(ds.affectations),
        ),
        interactions=dict(
            event_counts=inter.event_type.value_counts().to_dict(),
            date_min=datetime.fromtimestamp(inter.timestamp.min(), timezone.utc).date().isoformat(),
            date_max=datetime.fromtimestamp(inter.timestamp.max(), timezone.utc).date().isoformat(),
            interactions_per_user_mean=float(per_user.mean()),
            interactions_per_user_std=float(per_user.std()),
            gini_interactions_per_user=gini(per_user.values),
            gini_project_popularity=gini(item_pop.values),
            cold_users=int((per_user.reindex(ds.users.collaborateur_id, fill_value=0) < 3).sum()),
            cold_projects=int((item_pop < 3).sum()),
            tremplin_projects=int(ds.projects.is_tremplin.sum()),
        ),
        segments=dict(
            by_site=ds.users.site.value_counts().to_dict(),
            by_seniority=pd_cut(ds.users.seniority_months),
            by_gender=ds.users.gender_sim.value_counts().to_dict(),
        ),
        split=__import__("json").loads((dd / "split_stats.json").read_text()) if (dd / "split_stats.json").exists() else {},
    )
    save_json(stats, dd / "descriptive_stats.json")
    print(f"[stats] interactions={len(inter)} gini_pop={stats['interactions']['gini_project_popularity']:.3f}")


def pd_cut(series):
    bins = [0, 24, 72, 240]
    labels = ["<2ans", "2-6ans", "6ans+"]
    return series.pipe(lambda s: __import__("pandas").cut(s, bins=bins, labels=labels, right=False)).value_counts().to_dict()


if __name__ == "__main__":
    main()
