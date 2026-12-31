"""Two-Tower retrieval model with in-batch negatives + FAISS index.

User tower : MLP over [skill vector (C), user embedding (48), activity stats]
Item tower : MLP over [competence profile (C), item embedding (48), popularity, type]
Loss       : InfoNCE with in-batch negatives (shared-batch contrastive).
Serving    : item tower embeddings L2-normalized → FAISS IndexFlatIP.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import artifacts_path, load_config, save_json, set_seed
from src.data.store import load_dataset


class Tower(nn.Module):
    def __init__(self, in_dim: int, hidden: list[int], out_dim: int):
        super().__init__()
        layers = []
        d = in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def build_towers(cfg: dict):
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    C = z["user_comp"].shape[1]
    emb_dim = z["user_emb"].shape[1]
    # user stats: log interaction count per user
    ds = load_dataset(cfg)
    ucounts = ds.interactions.groupby("collaborateur_id").size()
    uidx = {u: i for i, u in enumerate(z["user_ids"])}
    u_act = np.zeros(len(z["user_ids"]), dtype=np.float32)
    for u, n in ucounts.items():
        if u in uidx:
            u_act[uidx[u]] = np.log1p(n) / 10.0
    user_in = np.concatenate([z["user_comp"], z["user_emb"], u_act[:, None]], axis=1)
    item_in = np.concatenate(
        [z["item_comp"], z["item_emb"],
         z["item_pop"][:, None] / 10.0, z["item_is_tremplin"][:, None],
         (z["item_type"] == "formation").astype(np.float32)[:, None]],
        axis=1,
    )
    hp = cfg["models"]["tower"]
    user_tower = Tower(user_in.shape[1], hp["user_hidden"], cfg["models"]["embedding_dim"])
    item_tower = Tower(item_in.shape[1], hp["item_hidden"], cfg["models"]["embedding_dim"])
    return user_tower, item_tower, user_in.astype(np.float32), item_in.astype(np.float32)


def positive_pairs(cfg: dict, ds):
    """(user_idx, item_idx) pairs with positive signal, train split only."""
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    uidx = {u: i for i, u in enumerate(z["user_ids"])}
    iidx = {item_id: idx for idx, item_id in enumerate(z["item_ids"])}
    mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    inter = ds.interactions[mask]
    pos_events = {"application", "formation_completion", "assignment_success",
                  "assignment_partial", "click"}
    pairs = set()
    for r in inter.itertuples():
        if r.event_type in pos_events and r.collaborateur_id in uidx and r.item_id in iidx:
            pairs.add((uidx[r.collaborateur_id], iidx[r.item_id]))
    return np.array(list(pairs), dtype=np.int64)


def train(cfg: dict, ds, seed: int = 0):
    set_seed(seed)
    p = cfg["models"]["tower"]
    dim = cfg["models"]["embedding_dim"]
    user_tower, item_tower, U_in, I_in = build_towers(cfg)
    pairs = positive_pairs(cfg, ds)
    print(f"[tower] {len(pairs)} positive pairs")

    U_t = torch.tensor(U_in); I_t = torch.tensor(I_in)
    opt = torch.optim.Adam(list(user_tower.parameters()) + list(item_tower.parameters()),
                           lr=p["lr"])
    bs = p["batch_size"]; temp = p["temp"]
    n = len(pairs)
    for ep in range(p["epochs"]):
        perm = np.random.permutation(n)
        tot = 0.0
        for s in range(0, n, bs):
            b = pairs[perm[s:s + bs]]
            ue = user_tower(U_t[b[:, 0]])
            ie = item_tower(I_t[b[:, 1]])
            logits = ue @ ie.T / temp
            labels = torch.arange(len(b))
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        if ep % 5 == 0 or ep == p["epochs"] - 1:
            print(f"[tower] epoch {ep} loss={tot / n:.4f}")

    with torch.no_grad():
        ue = user_tower(U_t).numpy()
        ie = item_tower(I_t).numpy()
    scores = ue @ ie.T
    np.savez_compressed(artifacts_path(cfg, "scores_tower.npz"), scores=scores.astype(np.float32))
    np.savez_compressed(artifacts_path(cfg, "tower_emb.npz"), user_emb=ue, item_emb=ie)
    # FAISS index for retrieval (normalized inner product == cosine)
    try:
        import faiss
        index = faiss.IndexFlatIP(dim)
        index.add(ie.astype(np.float32))
        faiss.write_index(index, str(artifacts_path(cfg, "faiss_item.index")))
        print("[tower] faiss index written")
    except Exception as e:  # pragma: no cover
        print(f"[tower] faiss unavailable: {e}")
    save_json({"model": "two_tower", "dim": dim, "n_pairs": int(n)},
              artifacts_path(cfg, "model_tower.json"))
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = load_dataset(cfg)
    train(cfg, ds, seed=cfg["seed"])
    print("[tower] done")


if __name__ == "__main__":
    main()
