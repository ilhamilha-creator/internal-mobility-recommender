"""Batch precompute of per-user top-N candidate pools.

Nightly/batch job: computes the ensemble ranking once per user and stores the
top-``n`` item ids. Serving then only re-ranks the cached pool (LinUCB + MMR),
cutting p99 latency from ~100 ms to a few ms for the retrieval stage.

Run::

    py -3.14 -m src.api.precompute --config config/config.yaml [--n 200]
"""
from __future__ import annotations

import argparse

import numpy as np

from src.api.store import Store
from src.common import artifacts_path, load_config, save_json
from src.data.store import load_dataset


def run(cfg: dict, n: int = 200) -> str:
    store = Store(cfg)
    ds = load_dataset(cfg)
    mat = store.ensemble if store.ensemble is not None else store.scores["dcn"]
    U, I = mat.shape
    top = np.zeros((U, n), dtype=np.int32)
    for u in range(U):
        top[u] = np.argpartition(-mat[u], min(n, I - 1))[:n]
        top[u] = top[u][np.argsort(-mat[u, top[u]])]
    p = artifacts_path(cfg, "precomputed_topk.npz")
    np.savez_compressed(p, top=top, n=np.int64(n),
                        user_ids=np.array(store.user_ids),
                        item_ids=np.array(store.item_ids))
    save_json({"n": int(n), "users": int(U), "file": p.name},
              artifacts_path(cfg, "precomputed_topk.json"))
    print(f"[precompute] wrote {p} ({U} users x {n} items)")
    return str(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()
    run(load_config(args.config), args.n)


if __name__ == "__main__":
    main()
