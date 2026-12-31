"""DCN-v2 multi-task ranking model.

Cross network (explicit feature interactions) + deep network → 3 heads:
  P(application) · P(formation completion) · P(assignment success)
Trained on train-split interactions with 4 negatives per positive.
Final ranking score combines heads (weights fixed & documented in config-free
constants — see RANK_WEIGHTS).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common import artifacts_path, load_config, save_json, set_seed
from src.data.store import load_dataset

RANK_WEIGHTS = {"app": 0.6, "completion": 0.2, "success": 0.4}

POSITIVE_APP = {"application", "assignment_success", "assignment_partial"}
NEGATIVE_APP = {"view", "click"}


class CrossLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.w = nn.Parameter(torch.randn(dim, dim) * 0.01)
        self.b = nn.Parameter(torch.zeros(dim))

    def forward(self, x0, x):
        return x0 * (x @ self.w + self.b) + x


class DCNv2(nn.Module):
    def __init__(self, in_dim: int, cross_layers: int, deep_layers: list[int], n_tasks: int = 3):
        super().__init__()
        self.cross = nn.ModuleList([CrossLayer(in_dim) for _ in range(cross_layers)])
        deep = []
        d = in_dim
        for h in deep_layers:
            deep += [nn.Linear(d, h), nn.ReLU()]
            d = h
        deep.append(nn.Linear(d, in_dim))
        self.deep = nn.Sequential(*deep)
        self.heads = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(n_tasks)])

    def forward(self, x):
        x0 = x
        xc = x
        for layer in self.cross:
            xc = layer(x0, xc)
        xd = self.deep(x)
        z = xc + xd
        return torch.cat([h(z) for h in self.heads], dim=1).squeeze(-1)


def load_score_matrices(cfg: dict) -> dict[str, np.ndarray]:
    out = {}
    for name in ["content", "als", "lightgcn", "tower", "sasrec"]:
        p = artifacts_path(cfg, f"scores_{name}.npz")
        if p.exists():
            out[name] = np.load(p)["scores"].astype(np.float32)
    return out


def make_training_pairs(cfg: dict, ds):
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    uidx = {u: i for i, u in enumerate(z["user_ids"])}
    iidx = {item_id: idx for idx, item_id in enumerate(z["item_ids"])}
    mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    inter = ds.interactions[mask]
    # keep informative events: apps, completions, assignments (pos/neg), strong negatives
    keep = {"application", "formation_completion", "assignment_success",
            "assignment_partial", "assignment_failure", "click"}
    inter = inter[inter.event_type.isin(keep)]
    rng = np.random.default_rng(cfg["seed"] + 99)
    n_items = len(z["item_ids"])

    def label_for(ev, itype):
        app = 1.0 if ev in POSITIVE_APP or ev == "assignment_failure" else 0.0
        comp = 1.0 if ev == "formation_completion" else 0.0
        if ev == "assignment_success":
            suc = 1.0
        elif ev in {"assignment_partial", "assignment_failure"}:
            suc = 0.0
        else:
            suc = -1.0  # masked
        return app, comp, suc

    rows = []
    for r in inter.itertuples():
        u, i = uidx.get(r.collaborateur_id), iidx.get(r.item_id)
        if u is None or i is None:
            continue
        rows.append((u, i, r.event_type, r.item_type))
        # negatives
        for _ in range(2):
            j = int(rng.integers(0, n_items))
            rows.append((u, j, "__neg__", "project" if j < len(ds.projects) else "formation"))
    return rows, z


def train(cfg: dict, ds, seed: int = 0):
    set_seed(seed)
    p = cfg["models"]["dcn"]
    rows, z = make_training_pairs(cfg, ds)
    print(f"[dcn] {len(rows)} training pairs")
    u_ids = np.array([r[0] for r in rows], dtype=np.int64)
    i_ids = np.array([r[1] for r in rows], dtype=np.int64)
    evs = [r[2] for r in rows]
    X, mu, sd = _features_for_pairs(cfg, ds, u_ids, i_ids)

    y_app = np.array([1.0 if e in POSITIVE_APP or e == "assignment_failure" else 0.0 for e in evs])
    y_comp = np.array([1.0 if e == "formation_completion" else 0.0 for e in evs])
    y_suc = np.array([-1.0 if e not in {"assignment_success", "assignment_partial", "assignment_failure"}
                      else (1.0 if e == "assignment_success" else 0.0) for e in evs])

    Xt = torch.tensor(X); ya = torch.tensor(y_app); yc = torch.tensor(y_comp); ys = torch.tensor(y_suc)
    model = DCNv2(X.shape[1], p["cross_layers"], p["deep_layers"])
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
    bs = p["batch_size"]
    for ep in range(p["epochs"]):
        perm = np.random.permutation(len(Xt))
        tot = 0.0
        for s in range(0, len(Xt), bs):
            b = perm[s:s + bs]
            logits = model(Xt[b])
            loss = F.binary_cross_entropy_with_logits(logits[:, 0], ya[b])
            loss = loss + F.binary_cross_entropy_with_logits(logits[:, 1], yc[b])
            mask_s = ys[b] >= 0
            if mask_s.any():
                loss = loss + F.binary_cross_entropy_with_logits(logits[mask_s, 2], ys[b][mask_s])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        if ep % 5 == 0 or ep == p["epochs"] - 1:
            print(f"[dcn] epoch {ep} loss={tot:.3f}")

    # score ALL user×item pairs in batches → final ranking scores + heads
    z2 = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    U, I = len(z2["user_ids"]), len(z2["item_ids"])
    all_u = np.repeat(np.arange(U), I)
    all_i = np.tile(np.arange(I), U)
    # chunked to bound memory
    heads = np.zeros((U * I, 3), dtype=np.float32)
    chunk = 200_000
    with torch.no_grad():
        for s in range(0, U * I, chunk):
            e = min(s + chunk, U * I)
            Xc, _, _ = _features_for_pairs(cfg, ds, all_u[s:e], all_i[s:e])
            heads[s:e] = model(torch.tensor(Xc)).numpy()
    app = 1 / (1 + np.exp(-heads[:, 0]))
    comp = 1 / (1 + np.exp(-heads[:, 1]))
    suc = 1 / (1 + np.exp(-heads[:, 2]))
    final = (RANK_WEIGHTS["app"] * app + RANK_WEIGHTS["completion"] * comp
             + RANK_WEIGHTS["success"] * suc).reshape(U, I).astype(np.float32)
    np.savez_compressed(artifacts_path(cfg, "scores_dcn.npz"),
                        scores=final, p_app=app.reshape(U, I).astype(np.float32),
                        p_comp=comp.reshape(U, I).astype(np.float32),
                        p_suc=suc.reshape(U, I).astype(np.float32))
    torch.save(model.state_dict(), artifacts_path(cfg, "dcn.pt"))
    np.savez_compressed(artifacts_path(cfg, "dcn_norm.npz"), mu=mu, sd=sd)
    save_json({"model": "dcnv2", "in_dim": int(X.shape[1]), "n_pairs": len(rows)},
              artifacts_path(cfg, "model_dcn.json"))
    return final


_U_ACT_CACHE: dict[int, np.ndarray] = {}


def _user_activity(cfg, ds, n_users: int) -> np.ndarray:
    """log1p(train interaction count)/10 per user — cached per dataset."""
    key = id(ds.interactions)
    if key in _U_ACT_CACHE:
        return _U_ACT_CACHE[key]
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    u_act = np.zeros(n_users, dtype=np.float32)
    mask = ds.train_mask if ds.train_mask is not None else np.ones(len(ds.interactions), bool)
    cnt = ds.interactions[mask].groupby("collaborateur_id").size()
    for k, u in enumerate(z["user_ids"]):
        if u in cnt.index:
            u_act[k] = np.log1p(cnt[u]) / 10.0
    _U_ACT_CACHE[key] = u_act
    return u_act


_CTX_CACHE: dict[str, dict] = {}


def _context(cfg, ds):
    """Cached feature context shared across chunks."""
    key = str(artifacts_path(cfg, "features.npz"))
    if key in _CTX_CACHE:
        return _CTX_CACHE[key]
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    mats = load_score_matrices(cfg)
    normed = {}
    for name in ["content", "als", "lightgcn", "tower", "sasrec"]:
        if name in mats:
            m = mats[name]
            lo, hi = np.percentile(m, [1, 99])
            normed[name] = np.clip((m - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)
    ctx = dict(
        user_comp=z["user_comp"], item_comp=z["item_comp"],
        item_pop=z["item_pop"], item_tremplin=z["item_is_tremplin"],
        item_type=z["item_type"], user_ids=z["user_ids"], item_ids=z["item_ids"],
        normed=normed, u_act=_user_activity(cfg, ds, len(z["user_comp"])),
    )
    _CTX_CACHE[key] = ctx
    return ctx


def _features_for_pairs(cfg, ds, u_ids, i_ids, chunk: int = 100_000):
    """Vectorized features per (user_idx, item_idx) pair. Chunked for memory."""
    ctx = _context(cfg, ds)
    user_comp, item_comp = ctx["user_comp"], ctx["item_comp"]
    item_pop, item_tremplin = ctx["item_pop"], ctx["item_tremplin"]
    item_type = ctx["item_type"]
    u_act = ctx["u_act"]
    normed = ctx["normed"]

    n = len(u_ids)
    n_feats = 7 + 5  # 7 engineered + up to 5 retrieval scores
    out = np.zeros((n, n_feats), dtype=np.float32)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        us, is_ = u_ids[s:e], i_ids[s:e]
        have = user_comp[us]                       # (b, C)
        req = item_comp[is_]                       # (b, C)
        req_mask = req > 0
        lvl_req = req * 5.0
        lvl_have = have * 5.0
        valid = req_mask.sum(1) > 0
        num = np.where(req_mask, np.minimum(lvl_have, lvl_req) / np.maximum(lvl_req, 1.0), 0.0).sum(1)
        den = req_mask.sum(1)
        skill_ov = np.where(valid, num / np.maximum(den, 1), 0.0)
        cov = np.where(valid, ((lvl_have >= lvl_req) & req_mask).sum(1) / np.maximum(den, 1), 0.0)
        nmiss = np.where(valid, ((lvl_have < lvl_req) & req_mask).sum(1), 0.0)
        cols = [skill_ov, cov, np.log1p(nmiss) / 3.0,
                item_pop[is_] / 10.0, item_tremplin[is_],
                (item_type[is_] == "formation").astype(np.float32), u_act[us]]
        for name in ["content", "als", "lightgcn", "tower", "sasrec"]:
            cols.append(normed[name][us, is_] if name in normed else np.zeros(e - s, dtype=np.float32))
        out[s:e] = np.stack(cols, axis=1)
    X = out
    mu, sd = X.mean(0), X.std(0) + 1e-6
    return (X - mu) / sd, mu, sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = load_dataset(cfg)
    train(cfg, ds, seed=cfg["seed"])
    print("[dcn] done")


if __name__ == "__main__":
    main()
