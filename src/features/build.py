"""Feature matrices shared by all models.

Builds dense matrices (dataset is small by design):
  user × competence skill levels, item × competence requirements,
  plus index maps. Saved once to artifacts/features.npz.
"""
from __future__ import annotations

import argparse

import numpy as np

from src.common import artifacts_path, load_config, save_json
from src.data.store import load_dataset


def build_features(cfg: dict) -> dict:
    ds = load_dataset(cfg)
    comp_ids = ds.competences["competence_id"].tolist()
    comp_idx = {c: i for i, c in enumerate(comp_ids)}
    C = len(comp_ids)

    user_ids = ds.users["collaborateur_id"].tolist()
    user_idx = {u: i for i, u in enumerate(user_ids)}
    U = len(user_ids)

    # item universe = projects + formations
    item_ids = ds.projects["projet_id"].tolist() + ds.formations["formation_id"].tolist()
    item_type = np.array(["project"] * len(ds.projects) + ["formation"] * len(ds.formations))
    item_idx = {it: i for i, it in enumerate(item_ids)}
    I = len(item_ids)

    # user skill matrix (levels 0-5)
    user_comp = np.zeros((U, C), dtype=np.float32)
    for _, r in ds.users.iterrows():
        u = user_idx[r.collaborateur_id]
        for c, lvl in r.skills_level.items():
            if c in comp_idx:
                user_comp[u, comp_idx[c]] = lvl / 5.0

    # item -> required/taught competence matrix
    item_comp = np.zeros((I, C), dtype=np.float32)
    for _, r in ds.projects.iterrows():
        i = item_idx[r.projet_id]
        for c, lvl in r.required_competences.items():
            if c in comp_idx:
                item_comp[i, comp_idx[c]] = lvl / 5.0
    for _, r in ds.formations.iterrows():
        i = item_idx[r.formation_id]
        for c, lvl in r.target_competences.items():
            if c in comp_idx:
                item_comp[i, comp_idx[c]] = 0.6 * lvl / 5.0  # teaching ≠ requiring

    # item meta
    n_proj = len(ds.projects)
    item_pop = np.zeros(I, dtype=np.float32)
    counts = ds.interactions.groupby(["item_type", "item_id"]).size()
    for (t, iid), n in counts.items():
        if iid in item_idx:
            item_pop[item_idx[iid]] = np.log1p(n)
    item_is_tremplin = np.zeros(I, dtype=np.float32)
    for _, r in ds.projects.iterrows():
        item_is_tremplin[item_idx[r.projet_id]] = float(r.is_tremplin)
    # item embeddings come from the stored per-entity embeddings (48-d)

    # embeddings: users (48d) + items (48d) -> project to 64 via padding? keep 48
    user_emb = np.stack([np.asarray(e, dtype=np.float32) for e in ds.users["embedding"]])
    proj_emb = np.stack([np.asarray(e, dtype=np.float32) for e in ds.projects["embedding"]])
    form_emb = np.stack([np.asarray(e, dtype=np.float32) for e in ds.formations["embedding"]])
    item_emb = np.vstack([proj_emb, form_emb]).astype(np.float32)

    np.savez_compressed(
        artifacts_path(cfg, "features.npz"),
        user_comp=user_comp, item_comp=item_comp,
        item_pop=item_pop, item_is_tremplin=item_is_tremplin,
        item_type=item_type, user_emb=user_emb, item_emb=item_emb,
        user_ids=np.array(user_ids), item_ids=np.array(item_ids),
        comp_ids=np.array(comp_ids),
    )
    meta = dict(n_users=U, n_items=I, n_competences=C,
                n_projects=n_proj, n_formations=I - n_proj)
    save_json(meta, artifacts_path(cfg, "features_meta.json"))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    meta = build_features(load_config(args.config))
    print(f"[features] {meta}")


if __name__ == "__main__":
    main()
