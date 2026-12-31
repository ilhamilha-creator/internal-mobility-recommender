"""Golden/regression tests: production invariants that must not silently break.

These guard the serving contract and the eval headline numbers — if a retrain
or refactor degrades them, CI fails before merge.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.api.store import Store
from src.common import artifacts_path, experiments_path, load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml")


@pytest.fixture(scope="module")
def store(cfg):
    return Store(cfg)


def test_ensemble_is_zscore_mean(store):
    """Production ensemble must equal the mean of z-scored member scores."""
    parts = []
    for name in ["content", "als", "lightgcn", "tower", "sasrec"]:
        m = store.scores[name]
        parts.append((m - m.mean()) / (m.std() + 1e-9))
    expected = np.mean(parts, axis=0)
    assert np.allclose(store.ensemble, expected, atol=1e-5)


def test_scores_finite_and_bounded(store):
    for name, m in store.scores.items():
        assert np.isfinite(m).all(), name
        if name.startswith("dcn_p_"):
            assert m.min() >= 0 and m.max() <= 1, f"{name} not a probability"


def test_calibrated_probs_in_range(store):
    if not store.calibrated:
        pytest.skip("no calibration artifact")
    for head in ["dcn_p_app", "dcn_p_comp", "dcn_p_suc"]:
        m = store.scores[head]
        assert m.min() >= 0 and m.max() <= 1


def test_headline_metrics_regression(cfg):
    """Ablation headline numbers must stay within tolerance of the last
    accepted run — catches silent model/eval breakage."""
    p = experiments_path(cfg, "eval_results.json")
    if not p.exists():
        pytest.skip("eval not run")
    stages = json.loads(p.read_text())["stages"]
    checks = {
        "retrieval": (0.55, 0.72),
        "sasrec": (0.55, 0.72),
        "rerank": (0.45, 0.65),
    }
    for stage, (lo, hi) in checks.items():
        v = stages[stage]["ndcg@10"]
        assert lo <= v <= hi, f"{stage} ndcg@10={v:.3f} outside [{lo},{hi}]"
    # monotonic sanity: learned models must beat popularity baseline
    assert stages["retrieval"]["ndcg@10"] > stages["popularity"]["ndcg@10"] * 2


def test_no_nan_in_features(cfg):
    z = np.load(artifacts_path(cfg, "features.npz"), allow_pickle=True)
    for key in ["user_comp", "item_comp"]:
        assert np.isfinite(z[key]).all(), key
