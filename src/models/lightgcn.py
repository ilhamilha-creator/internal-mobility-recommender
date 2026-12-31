"""LightGCN on the heterogeneous graph U-I-C.

Graph (all weighted, undirected for propagation):
  U-I  aggregated implicit signal weights from train interactions
  U-C  user skill levels (0-1)
  I-C  required/taught competence weights (0-1)
  C-C  prereq/complement links
Propagation: E^{l+1} = S E^l with S = D^-1/2 A D^-1/2, L layers,
final embedding = mean over layers (LightGCN). Score = dot(u, i).
Trained with BPR loss + uniform negatives on train split only.
"""
from __future__ import annotations

import argparse

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from src.common import artifacts_path, load_config, save_json, set_seed
from src.data.store import load_dataset
from src.models.als import SIGNAL_WEIGHT, build_interaction_matrix


def build_graph(cfg: dict, ds) -> tuple[sp.csr_matrix, int, int, int]:
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    user_ids, item_ids, comp_ids = z["user_ids"], z["item_ids"], z["comp_ids"]
    U, I, C = len(user_ids), len(item_ids), len(comp_ids)
    user_idx = {u: i for i, u in enumerate(user_ids)}
    item_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
    comp_idx = {c: i for i, c in enumerate(comp_ids)}

    train_mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    R = build_interaction_matrix(ds, user_idx, item_idx, mask=train_mask).tocsr()

    rows, cols, vals = [], [], []
    # U-I edges
    coo = R.tocoo()
    for u, i, v in zip(coo.row, coo.col, coo.data):
        rows += [u, U + i]; cols += [U + i, u]; vals += [v, v]
    # U-C skill edges
    uc = z["user_comp"]
    nz = np.argwhere(uc > 0)
    for u, c in nz:
        w = float(uc[u, c])
        rows += [u, U + I + c]; cols += [U + I + c, u]; vals += [w, w]
    # I-C requirement edges
    ic = z["item_comp"]
    nz = np.argwhere(ic > 0)
    for i, c in nz:
        w = float(ic[i, c])
        rows += [U + i, U + I + c]; cols += [U + I + c, U + i]; vals += [w, w]
    # C-C links
    for r in ds.competence_links.itertuples():
        a, b = comp_idx.get(r.competence_id), comp_idx.get(r.related_id)
        if a is None or b is None:
            continue
        w = float(r.strength)
        rows += [U + I + a, U + I + b]; cols += [U + I + b, U + I + a]; vals += [w, w]

    n = U + I + C
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    # symmetric normalization D^-1/2 A D^-1/2
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-9))
    D = sp.diags(dinv)
    S = (D @ A @ D).tocsr()
    return S, U, I, C


def train_lightgcn(cfg: dict, ds, seed: int = 0):
    p = cfg["models"]["lightgcn"]
    dim = cfg["models"]["embedding_dim"]
    S, U, I, C = build_graph(cfg, ds)
    n = S.shape[0]
    device = "cpu"
    rng = np.random.default_rng(seed)

    St = torch.sparse_coo_tensor(
        torch.tensor(np.vstack([S.tocoo().row, S.tocoo().col]), dtype=torch.long),
        torch.tensor(S.tocoo().data, dtype=torch.float32),
        S.shape,
    ).to(device)

    E = torch.randn(n, dim, device=device) * 0.1
    E = torch.nn.Parameter(E)
    opt = torch.optim.Adam([E], lr=p["lr"], weight_decay=p["weight_decay"])

    # positive edges (u,i) for BPR
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    user_ids, item_ids = z["user_ids"], z["item_ids"]
    user_idx = {u: i for i, u in enumerate(user_ids)}
    item_idx = {item_id: idx for idx, item_id in enumerate(item_ids)}
    train_mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    R = build_interaction_matrix(ds, user_idx, item_idx, mask=train_mask).tocoo()
    pos_u = torch.tensor(R.row, dtype=torch.long, device=device)
    pos_i = torch.tensor(U + R.col, dtype=torch.long, device=device)

    L = p["layers"]
    for ep in range(p["epochs"]):
        opt.zero_grad()
        embs = [E]
        cur = E
        for _ in range(L):
            cur = torch.sparse.mm(St, cur)
            embs.append(cur)
        agg = torch.stack(embs, 0).sum(0)
        bpr_u = agg[pos_u]; bpr_i = agg[pos_i]
        # in-batch-ish negatives: uniform random items
        neg_i = torch.randint(U, U + I, (len(pos_u), p["neg_samples"]), device=device)
        pos_score = (bpr_u * bpr_i).sum(1)
        neg_scores = torch.einsum("nd,nkd->nk", bpr_u, agg[neg_i])
        loss = -F.logsigmoid(pos_score[:, None] - neg_scores).mean()
        reg = (E ** 2).mean() * p["weight_decay"]
        (loss + reg).backward()
        opt.step()
        if ep % 5 == 0 or ep == p["epochs"] - 1:
            print(f"[lightgcn] epoch {ep} bpr_loss={loss.item():.4f}")

    with torch.no_grad():
        embs = [E]; cur = E
        for _ in range(L):
            cur = torch.sparse.mm(St, cur)
            embs.append(cur)
        agg = torch.stack(embs, 0).sum(0).cpu().numpy()
    user_emb = agg[:U]; item_emb = agg[U:U + I]
    scores = user_emb @ item_emb.T
    np.savez_compressed(artifacts_path(cfg, "scores_lightgcn.npz"),
                        scores=scores.astype(np.float32))
    save_json({"model": "lightgcn", "layers": L, "shape": list(scores.shape)},
              artifacts_path(cfg, "model_lightgcn.json"))
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ds = load_dataset(cfg)
    train_lightgcn(cfg, ds, seed=cfg["seed"])
    print("[lightgcn] done")


if __name__ == "__main__":
    main()
