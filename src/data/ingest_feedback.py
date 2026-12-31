"""Close the learning loop: ingest user feedback into the interaction stream.

Reads the ``feedback`` table (``data/processed/app.db``, written by
``POST /api/feedback`` and ``POST /api/action``) and appends rows to a LIVE
interaction file that downstream training consumes via ``load_dataset``.

Design decisions (documented, honest):

- Feedback is mapped onto EXISTING event types so every model's signal
  weighting applies unchanged::

      applied            -> application      (weight 8)
      relevant|clicked   -> click            (weight 3)
      saved              -> click            (weight 3, context flags 'saved')
      not_relevant|dismissed -> view         (weight 1 — weak signal, see limits)
      ignored            -> skipped

- ``propensity = 1.0``: feedback is logged with certainty (the user acted),
  unlike organic impressions — correct for IPS/OPE bookkeeping.

- Temporal split: feedback timestamps are *post-deployment* (newer than the
  whole synthetic history). Rather than corrupt the frozen val/test holdout,
  feedback rows are appended with ``train=True`` in
  ``temporal_split_live.npz`` — they are the newest training signal for the
  next model version; the historical holdout stays comparable across retrains.
  This mirrors prod practice (yesterday's feedback trains today's model).

- Idempotent: ingested feedback ids are tracked in
  ``data/processed/feedback_ingested.json``.

Run::

    py -3.14 -m src.data.ingest_feedback --config config/config.yaml
    # then retrain: make train && make eval
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.api import opsdb
from src.common import data_path, load_config, load_pickle, save_json
from src.data.store import load_dataset

# feedback label -> (event_type, reward)
LABEL_MAP = {
    "applied": ("application", 8),
    "relevant": ("click", 3),
    "clicked": ("click", 3),
    "saved": ("click", 3),
    "not_relevant": ("view", 1),
    "dismissed": ("view", 1),
    "ignored": None,  # skipped
}


def _feedback_rows(cfg: dict) -> list[dict]:
    db = data_path(cfg, "app.db")
    if not db.exists():
        return []
    c = sqlite3.connect(str(db), timeout=10)
    try:
        rows = c.execute(
            "SELECT id, ts, user_id, item_id, label, stage, context FROM feedback "
            "ORDER BY id").fetchall()
    finally:
        c.close()
    return [dict(id=r[0], ts=r[1], user_id=r[2], item_id=r[3], label=r[4],
                 stage=r[5], context=r[6]) for r in rows]


def ingest(cfg: dict) -> dict:
    ds = load_dataset(cfg)
    state_path = data_path(cfg, "feedback_ingested.json")
    ingested = set(json.loads(state_path.read_text())) if state_path.exists() else set()

    # item_type lookup from existing interactions + catalog
    itype = {}
    for r in ds.interactions[["item_id", "item_type"]].drop_duplicates().itertuples():
        itype[r.item_id] = r.item_type
    for r in ds.projects.itertuples():
        itype.setdefault(r.projet_id, "project")
    for r in ds.formations.itertuples():
        itype.setdefault(r.formation_id, "formation")

    new_rows = []
    added_ids = []
    skipped = {"unknown_item": 0, "ignored_label": 0, "already_ingested": 0}
    max_id = int(ds.interactions.interaction_id.max())
    for fb in _feedback_rows(cfg):
        if fb["id"] in ingested:
            skipped["already_ingested"] += 1
            continue
        mapped = LABEL_MAP.get(fb["label"])
        if mapped is None:
            skipped["ignored_label"] += 1
            continue
        ev, reward = mapped
        item_type = itype.get(fb["item_id"])
        if item_type is None:
            skipped["unknown_item"] += 1
            continue
        ctx = {}
        try:
            ctx = json.loads(fb["context"] or "{}")
        except Exception:
            pass
        ctx["source"] = "feedback"
        ctx["label"] = fb["label"]
        added_ids.append(fb["id"])
        new_rows.append(dict(
            interaction_id=max_id + len(new_rows) + 1,
            collaborateur_id=fb["user_id"], item_type=item_type, item_id=fb["item_id"],
            event_type=ev, timestamp=int(fb["ts"]), position=int(ctx.get("pos", 0) or 0),
            propensity=1.0, reward=reward, context=json.dumps(ctx)))

    if not new_rows:
        print(f"[ingest] nothing new to ingest {skipped}")
        return {"added": 0, **skipped}

    fb_df = pd.DataFrame(new_rows)
    live = pd.concat([ds.interactions, fb_df], ignore_index=True)
    live.to_pickle(data_path(cfg, "interactions_live.pkl"))

    # split: original masks preserved; feedback rows -> train (see docstring)
    n_orig = len(ds.interactions)
    tr = np.concatenate([ds.train_mask, np.ones(len(new_rows), bool)])
    va = np.concatenate([ds.val_mask, np.zeros(len(new_rows), bool)])
    te = np.concatenate([ds.test_mask, np.zeros(len(new_rows), bool)])
    np.savez(data_path(cfg, "temporal_split_live.npz"), train=tr, val=va, test=te)

    ingested.update(added_ids)
    state_path.write_text(json.dumps(sorted(ingested)))
    save_json({"added": len(new_rows), "total_interactions": len(live),
               "feedback_in_train": len(new_rows), **skipped,
               "note": "feedback rows appended with train=True; val/test holdout frozen"},
              data_path(cfg, "feedback_ingest_report.json"))
    print(f"[ingest] +{len(new_rows)} interactions from feedback "
          f"(total {len(live)}, {skipped})")
    return {"added": len(new_rows), **skipped}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    ingest(cfg)


if __name__ == "__main__":
    main()
