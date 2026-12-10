"""Builds the research dataset: point-in-time universe, signals and labels."""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import PROCESSED_DIR, Config
from .data import load_data
from .data.pit import (build_universe, daily_returns, forward_returns, market_cap,
                       pit_fundamentals)
from .factors import NO_NEUTRALIZE, compute_signals, market_return, preprocess


@dataclass
class Dataset:
    prices: pd.DataFrame
    volume: pd.DataFrame
    returns: pd.DataFrame
    mcap: pd.DataFrame
    meta: pd.DataFrame
    sectors: pd.Series
    universe: pd.DataFrame          # monthly rows, bool
    rebal_dates: pd.DatetimeIndex
    signals: dict                   # name -> monthly z-scores
    fwd: dict                       # horizon -> monthly forward returns
    target: pd.DataFrame            # sector-relative 21d fwd return, monthly
    adv_usd: pd.DataFrame           # daily 63d average dollar volume
    sigma_d: pd.DataFrame           # daily 63d return vol
    spread_bps: pd.DataFrame        # daily estimated quoted spread
    mkt: pd.Series                  # daily cap-weighted market return
    value_daily: pd.DataFrame       # raw book-to-market (or proxy) for the risk model
    truth: dict | None
    macro: pd.DataFrame | None = None  # FRED series (daily, ffilled), real data only


def estimate_spread_bps(mcap: pd.DataFrame) -> pd.DataFrame:
    """Size-based spread model (large caps ~2-4 bps, small caps 20-60 bps)."""
    return (3 + 30 / np.sqrt(mcap / 1e9)).clip(2, 60)


def build_dataset(cfg: Config = Config(), refresh: bool = False) -> Dataset:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    import hashlib
    key = hashlib.md5(repr(cfg.data).encode()).hexdigest()[:8]   # any data-config change -> new cache
    cache = PROCESSED_DIR / f"dataset_{cfg.data.source}_{key}.pkl"
    if cache.exists() and not refresh:
        with open(cache, "rb") as fh:
            return pickle.load(fh)

    raw = load_data(cfg.data, refresh=refresh)
    ds = assemble(raw, cfg)
    with open(cache, "wb") as fh:
        pickle.dump(ds, fh)
    return ds


def assemble(raw: dict, cfg: Config = Config()) -> Dataset:
    """Turn raw prices/fundamentals into the point-in-time research dataset."""
    prices, volume, meta = raw["prices"], raw["volume"], raw["meta"]
    val_px = raw.get("val_prices", prices)          # split-adjusted traded prices (real data)
    sectors = meta.set_index("ticker")["sector"]
    ret = daily_returns(prices, meta)
    if raw.get("shares_daily") is not None:         # point-in-time shares from SEC filings
        mcap = val_px * raw["shares_daily"]
        mcap = mcap.fillna((val_px * volume).rolling(63, min_periods=20).mean() * 100)
    else:
        mcap = market_cap(prices, meta, volume)
    universe = build_universe(val_px, volume, meta, cfg.data, mcap=mcap)
    rebal = universe.index[universe.sum(axis=1) >= 50]

    fund = None
    if raw["fundamentals"] is not None:
        fund = pit_fundamentals(raw["fundamentals"], prices.index, prices.columns)
    raw_sigs = compute_signals(prices, volume, ret, mcap, sectors, fund, val_px=val_px)
    uni = universe.loc[rebal]
    signals = {k: preprocess(v, uni, sectors, cfg.research.winsor_pct,
                             neutralize=k not in NO_NEUTRALIZE)
               for k, v in raw_sigs.items()}
    signals = {k: v for k, v in signals.items() if v.notna().any().any()}

    fwd = {h: forward_returns(ret, prices, h).loc[rebal].where(uni)
           for h in cfg.research.decay_horizons}
    h = cfg.research.horizon
    f = fwd[h]
    sec = sectors.reindex(f.columns)
    target = f - f.T.groupby(sec).transform("mean").T

    return Dataset(prices=prices, volume=volume, returns=ret, mcap=mcap, meta=meta,
                   sectors=sectors, universe=universe, rebal_dates=rebal, signals=signals,
                   fwd=fwd, target=target,
                   adv_usd=(val_px * volume).rolling(63, min_periods=20).mean(),
                   sigma_d=ret.rolling(63, min_periods=20).std(),
                   spread_bps=estimate_spread_bps(mcap), mkt=market_return(ret, mcap),
                   value_daily=raw_sigs.get("book_to_market",
                                            -np.log1p(ret.fillna(0)).rolling(756, min_periods=252).sum()),
                   truth=raw["truth"],
                   macro=(raw["macro"].reindex(raw["macro"].index.union(prices.index)).ffill()
                          .reindex(prices.index) if raw.get("macro") is not None else None))
