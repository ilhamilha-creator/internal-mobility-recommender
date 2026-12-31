"""Probability calibration for DCN-v2 heads (Platt-free isotonic regression).

Raw sigmoid outputs of a multi-task ranker are not calibrated probabilities:
the model optimizes ranking, not probability estimates. For business use
("72 % de chance de succès") the heads must be calibrated on held-out data.

Method: isotonic regression (sklearn) fitted on the *validation* split only —
never on train/test — mapping raw p -> calibrated p per head
(p_application, p_completion, p_success). Thresholds are persisted to
``artifacts/dcn_cal.npz`` and applied at serving time in ``Store``.

Run after ``python -m src.models.dcn``::

    py -3.14 -m src.models.calibrate --config config/config.yaml
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from src.common import artifacts_path, load_config, save_json
from src.data.store import load_dataset
from src.models.dcn import DCNv2, POSITIVE_APP, _features_for_pairs

HEADS = ["p_app", "p_comp", "p_suc"]
KEEP = {"application", "formation_completion", "assignment_success",
        "assignment_partial", "assignment_failure", "click", "view"}
MAX_PAIRS = 40_000


def _val_pairs(cfg: dict, ds) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(u_idx, i_idx, labels[3], item_type) for sampled validation events."""
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    uidx = {u: i for i, u in enumerate(z["user_ids"])}
    iidx = {iid: i for i, iid in enumerate(z["item_ids"])}
    inter = ds.interactions[ds.val_mask].copy()
    inter = inter[inter.event_type.isin(KEEP)]
    if len(inter) > MAX_PAIRS:
        inter = inter.sample(MAX_PAIRS, random_state=cfg["seed"])
    u, i, y = [], [], []
    for r in inter.itertuples():
        ui, ii = uidx.get(r.collaborateur_id), iidx.get(r.item_id)
        if ui is None or ii is None:
            continue
        ev = r.event_type
        app = 1.0 if ev in POSITIVE_APP or ev == "assignment_failure" else 0.0
        comp = 1.0 if ev == "formation_completion" else 0.0
        if ev == "assignment_success":
            suc = 1.0
        elif ev in {"assignment_partial", "assignment_failure"}:
            suc = 0.0
        else:
            suc = -1.0  # masked
        u.append(ui); i.append(ii); y.append((app, comp, suc))
    return (np.array(u), np.array(i),
            np.array(y, dtype=np.float32), inter[["event_type"]].values.ravel())


def _raw_probs(cfg: dict, ds, model: DCNv2, u: np.ndarray, i: np.ndarray) -> np.ndarray:
    """Raw head probabilities for pairs, chunked like training scoring."""
    out = np.zeros((len(u), 3), dtype=np.float32)
    chunk = 50_000
    with torch.no_grad():
        for s in range(0, len(u), chunk):
            e = min(s + chunk, len(u))
            X, _, _ = _features_for_pairs(cfg, ds, u[s:e], i[s:e])
            out[s:e] = torch.sigmoid(model(torch.tensor(X))).numpy()
    return out


def fit(cfg: dict, ds) -> dict:
    meta = __import__("json").loads(
        (artifacts_path(cfg, "model_dcn.json")).read_text())
    in_dim = int(meta["in_dim"])
    p = cfg["models"]["dcn"]
    model = DCNv2(in_dim, p["cross_layers"], p["deep_layers"])
    model.load_state_dict(torch.load(artifacts_path(cfg, "dcn.pt"),
                                     map_location="cpu", weights_only=True))
    model.eval()

    u, i, y, _ = _val_pairs(cfg, ds)
    raw = _raw_probs(cfg, ds, model, u, i)
    print(f"[calibrate] {len(u)} validation pairs")

    cal = {}
    metrics = {}
    for h, name in enumerate(HEADS):
        mask = y[:, h] >= 0
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(raw[mask, h], y[mask, h])
        cal[f"{name}_x"] = iso.X_thresholds_.astype(np.float32)
        cal[f"{name}_y"] = iso.y_thresholds_.astype(np.float32)
        # report ECE before/after on val (honest calibration check)
        p_raw, p_cal = raw[mask, h], iso.predict(raw[mask, h])
        ece_raw = _ece(p_raw, y[mask, h]); ece_cal = _ece(p_cal, y[mask, h])
        metrics[name] = {"n": int(mask.sum()), "ece_raw": round(ece_raw, 4),
                         "ece_cal": round(ece_cal, 4)}
        print(f"[calibrate] {name}: n={mask.sum()} ECE {ece_raw:.4f} -> {ece_cal:.4f}")
    np.savez_compressed(artifacts_path(cfg, "dcn_cal.npz"), **cal)
    save_json({"method": "isotonic", "fit_split": "val", "heads": metrics},
              artifacts_path(cfg, "model_dcn_cal.json"))
    return metrics


def _ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


def apply_calibration(p: np.ndarray, cal: dict, head: str) -> np.ndarray:
    """Piecewise-linear isotonic map on a probability matrix."""
    x, y = cal.get(f"{head}_x"), cal.get(f"{head}_y")
    if x is None or len(x) < 2:
        return p
    flat = np.interp(p.ravel(), x, y).reshape(p.shape).astype(np.float32)
    return np.clip(flat, 0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    fit(cfg, load_dataset(cfg))
    print("[calibrate] done")


if __name__ == "__main__":
    main()
