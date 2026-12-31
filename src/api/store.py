"""Artifact store: loads all trained matrices once at startup."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.common import artifacts_path, load_config


class Store:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
        self.user_ids = z["user_ids"].tolist()
        self.item_ids = z["item_ids"].tolist()
        self.comp_ids = z["comp_ids"].tolist()
        self.user_comp = z["user_comp"]
        self.item_comp = z["item_comp"]
        self.item_pop = z["item_pop"]
        self.item_tremplin = z["item_is_tremplin"]
        self.item_type = z["item_type"]
        self.user_emb = z["user_emb"]
        self.item_emb = z["item_emb"]
        self.uidx = {u: i for i, u in enumerate(self.user_ids)}
        self.iidx = {it: i for i, it in enumerate(self.item_ids)}
        self.scores = {}
        for name in ["popularity", "rules", "content", "als", "lightgcn",
                     "tower", "sasrec", "dcn"]:
            p = artifacts_path(cfg, f"scores_{name}.npz")
            if p.exists():
                zz = np.load(p)
                self.scores[name] = zz["scores"].astype(np.float32)
                for extra in ["p_app", "p_comp", "p_suc"]:
                    if extra in zz:
                        self.scores[f"dcn_{extra}"] = zz[extra].astype(np.float32)
        # LinUCB
        lp = artifacts_path(cfg, "linucb.npz")
        self.linucb = np.load(lp) if lp.exists() else None
        # isotonic calibration of DCN heads (fit on val split; identity if absent)
        cp = artifacts_path(cfg, "dcn_cal.npz")
        self.calibrated = cp.exists()
        if self.calibrated:
            from src.models.calibrate import apply_calibration
            cal = np.load(cp)
            cal = {k: cal[k] for k in cal.files}
            for head, key in [("p_app", "app"), ("p_comp", "comp"), ("p_suc", "suc")]:
                k = f"dcn_{head}"
                if k in self.scores:
                    self.scores[k] = apply_calibration(self.scores[k], cal, key)
        # optional batch-precomputed candidate pools (see src/api/precompute.py)
        pp = artifacts_path(cfg, "precomputed_topk.npz")
        self.precomputed = None
        if pp.exists():
            z = np.load(pp, allow_pickle=True)
            self.precomputed = {u: z["top"][i].tolist()
                                for i, u in enumerate(z["user_ids"].tolist())}
        # production ensemble = z-score mean of retrievers + SASRec (best offline)
        parts = []
        for name in ["content", "als", "lightgcn", "tower", "sasrec"]:
            if name in self.scores:
                m = self.scores[name]
                parts.append((m - m.mean()) / (m.std() + 1e-9))
        self.ensemble = np.mean(parts, axis=0).astype(np.float32) if parts else None

    def user_index(self, user_id: str) -> int | None:
        return self.uidx.get(user_id)
