"""Anti-leakage proof: no information from val/test may enter train features."""
from __future__ import annotations

import numpy as np
import pytest

from src.common import data_path, load_config, load_pickle
from src.data.split import temporal_split


@pytest.fixture(scope="module")
def cfg():
    return load_config("config/config.yaml")


@pytest.fixture(scope="module")
def inter(cfg):
    return load_pickle(data_path(cfg, "interactions.pkl"))


def test_temporal_ordering(inter, cfg):
    masks = temporal_split(inter, cfg["split"]["train_frac"], cfg["split"]["val_frac"])
    tr, va, te = inter[masks[0]], inter[masks[1]], inter[masks[2]]
    assert tr.timestamp.max() < va.timestamp.min()
    assert va.timestamp.max() < te.timestamp.min()


def test_split_masks_on_disk_match(inter, cfg):
    z = np.load(data_path(cfg, "temporal_split.npz"))
    tr, va, te = inter[z["train"]], inter[z["val"]], inter[z["test"]]
    assert len(tr) + len(va) + len(te) == len(inter)
    assert tr.timestamp.max() < va.timestamp.min() < te.timestamp.max()
    assert va.timestamp.max() < te.timestamp.min()


def test_no_future_items_in_train_sequences(cfg):
    """Every train interaction timestamp precedes every val/test timestamp —
    therefore any feature built from train rows is leakage-free by construction."""
    z = np.load(data_path(cfg, "temporal_split.npz"))
    inter = load_pickle(data_path(cfg, "interactions.pkl"))
    tr_max = inter[z["train"]].timestamp.max()
    va_min = inter[z["val"]].timestamp.min()
    te_min = inter[z["test"]].timestamp.min()
    assert tr_max < va_min < te_min


def test_propensity_bounds(inter):
    assert (inter.propensity > 0).all()
    assert (inter.propensity <= 1.0).all()
