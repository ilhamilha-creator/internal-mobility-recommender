"""Shared helpers: config loading, paths, seeding, IO conventions."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path = "config/config.yaml") -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed every RNG used across the pipeline for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # torch optional at data-gen time
        pass


def data_path(cfg: dict[str, Any], name: str) -> Path:
    p = Path(cfg["paths"]["data_dir"]) / "processed"
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def artifacts_path(cfg: dict[str, Any], name: str) -> Path:
    p = Path(cfg["paths"]["artifacts_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def experiments_path(cfg: dict[str, Any], name: str) -> Path:
    p = Path(cfg["paths"]["experiments_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p / name


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")


def load_pickle(path: Path):
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        import pickle

        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
