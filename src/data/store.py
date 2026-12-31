"""Typed accessors for the processed synthetic dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import data_path, load_config, load_pickle


@dataclass
class Dataset:
    competences: pd.DataFrame
    competence_links: pd.DataFrame
    projects: pd.DataFrame
    formations: pd.DataFrame
    users: pd.DataFrame
    interactions: pd.DataFrame
    affectations: pd.DataFrame
    train_mask: np.ndarray | None = None
    val_mask: np.ndarray | None = None
    test_mask: np.ndarray | None = None

    def split_masks(self, cfg: dict | None = None, name: str = "temporal_split.npz") -> None:
        cfg = cfg or load_config()
        z = np.load(data_path(cfg, name))
        self.train_mask, self.val_mask, self.test_mask = z["train"], z["val"], z["test"]

    @property
    def train(self) -> pd.DataFrame:
        return self.interactions[self.train_mask]

    @property
    def val(self) -> pd.DataFrame:
        return self.interactions[self.val_mask]

    @property
    def test(self) -> pd.DataFrame:
        return self.interactions[self.test_mask]


def load_dataset(cfg: dict | None = None) -> Dataset:
    cfg = cfg or load_config()
    dd = data_path(cfg, "")
    # prefer the LIVE interaction stream when feedback has been ingested
    # (see src/data/ingest_feedback.py) — falls back to the synthetic base.
    inter_file = "interactions_live.pkl" if (dd / "interactions_live.pkl").exists() \
        else "interactions.pkl"
    split_file = "temporal_split_live.npz" if (dd / "temporal_split_live.npz").exists() \
        else "temporal_split.npz"
    ds = Dataset(
        competences=load_pickle(dd / "competences.pkl"),
        competence_links=load_pickle(dd / "competence_links.pkl"),
        projects=load_pickle(dd / "projects.pkl"),
        formations=load_pickle(dd / "formations.pkl"),
        users=load_pickle(dd / "collaborators.pkl"),
        interactions=load_pickle(dd / inter_file),
        affectations=load_pickle(dd / "affectations.pkl"),
    )
    sp = dd / split_file
    if sp.exists():
        ds.split_masks(name=split_file)
    return ds
