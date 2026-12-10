"""Real US-equity dataset: Yahoo Finance prices + SEC EDGAR point-in-time fundamentals.

Files are produced by `scripts/fetch_real_data.py` into data/real/:
  prices.pkl      dict of DataFrames: "Adj Close", "Close", "Volume", "Stock Splits"
  sec/<T>.json.gz SEC XBRL company facts per ticker
  fred.csv        FRED macro series: DTB3 (3-month T-bill, used as the cash/financing rate),
                  T10Y2Y (yield-curve slope), BAA10Y (credit spread), VIXCLS (VIX)
What this dataset is and is not:
  * prices are real daily closes, Dec 2016 - Dec 2026 (10 years), dividend-adjusted for returns and
    split-adjusted for valuation ratios;
  * fundamentals are real, as first reported, usable from their SEC filing date;
  * the ticker list is today's large caps, so firms that were delisted or shrank out of the
    large-cap universe are missing: SURVIVORSHIP BIAS remains and flatters the results;
  * borrow costs and short availability are not public: general-collateral fee for all.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DATA_DIR, DataConfig
from .sec import load_sec_fundamentals

REAL_DIR = DATA_DIR / "real"
TICKER_FILE = Path(__file__).with_name("us_large_caps.csv")


def load_real(cfg: DataConfig = DataConfig()) -> dict:
    with open(REAL_DIR / "prices.pkl", "rb") as fh:
        px = pickle.load(fh)
    meta = pd.read_csv(TICKER_FILE)
    adj = px["Adj Close"].loc[cfg.start:cfg.end]
    close = px["Close"].reindex_like(adj)
    vol = px["Volume"].reindex_like(adj)
    keep = [t for t in meta["ticker"] if t in adj.columns and adj[t].notna().sum() > 500]
    adj, close, vol = adj[keep], close[keep], vol[keep]
    # a missing day inside a stock's life is a data gap, not a delisting
    first = adj.apply(pd.Series.first_valid_index)
    alive = pd.DataFrame({t: adj.index >= first[t] for t in keep}, index=adj.index)
    adj, close = adj.ffill().where(alive), close.ffill().where(alive)
    vol = vol.where(alive).fillna(0)
    splits = px["Stock Splits"].reindex(columns=keep)
    fund = load_sec_fundamentals(REAL_DIR / "sec", keep, splits)
    shares = (fund.pivot_table(index="report_date", columns="ticker", values="shares_adj", aggfunc="last")
              .reindex(columns=keep))
    shares = shares.reindex(shares.index.union(adj.index)).ffill().reindex(adj.index).where(alive)
    meta = meta[meta["ticker"].isin(keep)].reset_index(drop=True)
    meta["list_date"] = meta["ticker"].map(first)
    meta["delist_date"] = pd.NaT
    meta["delist_type"] = ""
    meta["delist_return"] = 0.0
    meta["shares_out"] = np.nan
    meta["borrow_fee"] = 0.0025
    meta["shortable"] = True
    fred = REAL_DIR / "fred.csv"
    macro = pd.read_csv(fred, index_col=0, parse_dates=True) if fred.exists() else None
    return {"macro": macro, "prices": adj, "val_prices": close, "volume": vol, "meta": meta,
            "fundamentals": fund.drop(columns=["shares_adj"]), "shares_daily": shares, "truth": None}
