"""Population Stability Index (PSI) drift detection.

Two PSI flavours, both standard:
- ``psi_props``  : categorical proportion vectors (event mix, site mix)
- ``psi_samples``: continuous signals binned on pooled quantiles
                   (item popularity exposure, user activity *shape*)

PSI > 0.25 alert, > 0.10 warn. Activity is compared as a *shape* (users
bucketed into pooled-quantile bins) so window length does not fake drift.

    py -3.14 -m src.eval.drift --config config/config.yaml [--window val|test]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from src.common import experiments_path, load_config, save_json
from src.data.store import load_dataset

ALERT_THRESHOLD = 0.25
WARN_THRESHOLD = 0.10
_EPS = 1e-4


def psi_props(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI over proportion vectors with add-0.5 smoothing (standard for
    categorical PSI; avoids zero-bin blow-up)."""
    e = np.asarray(expected, dtype=np.float64) + 0.5
    a = np.asarray(actual, dtype=np.float64) + 0.5
    e /= e.sum(); a /= a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def psi_samples(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI over continuous samples, bins from pooled quantiles."""
    pooled = np.concatenate([expected, actual])
    qs = np.unique(np.quantile(pooled, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(expected, bins=qs)[0].astype(np.float64)
    a = np.histogram(actual, bins=qs)[0].astype(np.float64)
    return psi_props(e, a)  # counts: add-0.5 smoothing applies correctly


def _activity_rate(df: "pd.DataFrame") -> "pd.Series":
    """Interactions per user per day — window-length invariant."""
    days = max((df.timestamp.max() - df.timestamp.min()) / 86400.0, 1.0)
    return df.groupby("collaborateur_id").size() / days


def distribution_drift(cfg: dict, ds, window: str = "val") -> dict:
    mask = {"train": ds.train_mask, "val": ds.val_mask, "test": ds.test_mask}[window]
    ref = ds.interactions[ds.train_mask]
    cur = ds.interactions[mask]

    # 1) event-type mix (categorical proportions)
    idx = ref.event_type.value_counts().index.union(cur.event_type.value_counts().index)
    ev_psi = psi_props(
        ref.event_type.value_counts().reindex(idx, fill_value=0).values,
        cur.event_type.value_counts().reindex(idx, fill_value=0).values)

    # 2) item popularity exposure: popularity value of interacted items
    pop = ds.projects.set_index("projet_id")["popularity"]
    pop_psi = psi_samples(
        ref.item_id.map(pop).dropna().values,
        cur.item_id.map(pop).dropna().values)

    # 3) user activity drift on the MATCHED cohort (users active in both
    #    windows) — isolates temporal drift from cohort composition.
    a_ref, a_cur = _activity_rate(ref), _activity_rate(cur)
    common = a_ref.index.intersection(a_cur.index)
    act_psi = psi_samples(a_ref.loc[common].values, a_cur.loc[common].values) \
        if len(common) > 30 else 0.0

    # 4) site mix (sensitive segment exposure)
    site = ds.users.set_index("collaborateur_id")["site"]
    s_idx = site.unique()
    site_psi = psi_props(
        ref.collaborateur_id.map(site).value_counts()
           .reindex(s_idx, fill_value=0).values,
        cur.collaborateur_id.map(site).value_counts()
           .reindex(s_idx, fill_value=0).values)

    metrics = {"event_mix_psi": round(ev_psi, 4),
               "item_popularity_psi": round(pop_psi, 4),
               "user_activity_shape_psi": round(act_psi, 4),
               "site_mix_psi": round(site_psi, 4)}
    worst = max(metrics.values())
    status = "alert" if worst >= ALERT_THRESHOLD else "warn" if worst >= WARN_THRESHOLD else "ok"
    return {"window": window, "metrics": metrics, "worst_psi": round(worst, 4),
            "status": status,
            "thresholds": {"alert": ALERT_THRESHOLD, "warn": WARN_THRESHOLD}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    ap.add_argument("--window", default="val", choices=["val", "test"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    res = distribution_drift(cfg, load_dataset(cfg), args.window)
    print(json.dumps(res, indent=2))
    save_json(res, experiments_path(cfg, f"drift_{args.window}.json"))


if __name__ == "__main__":
    main()
