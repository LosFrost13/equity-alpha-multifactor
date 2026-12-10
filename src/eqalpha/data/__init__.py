"""Data layer: synthetic ground-truth market or real Yahoo Finance prices."""
from __future__ import annotations

import pickle

from ..config import RAW_DIR, DataConfig


def load_data(cfg: DataConfig = DataConfig(), refresh: bool = False) -> dict:
    """Load (and cache) the raw dataset for the configured source."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"{cfg.source}_{cfg.seed}_{cfg.n_stocks}.pkl"
    if cache.exists() and not refresh:
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    if cfg.source == "synthetic":
        from .synthetic import generate_market
        data = generate_market(cfg)
    elif cfg.source == "real":
        from .real import load_real
        data = load_real(cfg)
    elif cfg.source == "yahoo":
        from .yahoo import load_yahoo
        data = load_yahoo(cfg)
    else:
        raise ValueError(f"unknown data source {cfg.source!r}")
    with open(cache, "wb") as fh:
        pickle.dump(data, fh)
    return data
