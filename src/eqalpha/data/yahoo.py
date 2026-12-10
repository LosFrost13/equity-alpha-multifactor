"""Real-data loader (Yahoo Finance via yfinance).

Free sources give adjusted prices and volume but NOT point-in-time
fundamentals, historical index membership, delisted names or borrow data.
In this mode the pipeline therefore:
  * runs only the price/volume signal families (momentum, reversal, risk,
    liquidity, technical);
  * uses today's ticker list, which introduces survivorship bias - every
    report produced in this mode is labelled accordingly.
For a production-grade study swap this module for CRSP/Compustat (or
EDGAR XBRL + a licensed membership file); the rest of the pipeline only
expects the same dictionary of DataFrames that `synthetic.py` returns.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import DataConfig

TICKER_FILE = Path(__file__).with_name("us_large_caps.csv")


def load_yahoo(cfg: DataConfig = DataConfig()) -> dict[str, pd.DataFrame]:
    import yfinance as yf  # imported lazily: optional dependency

    meta = pd.read_csv(TICKER_FILE)
    raw = yf.download(meta["ticker"].tolist(), start=cfg.start, end=cfg.end,
                      auto_adjust=True, progress=False, group_by="column")
    prices = raw["Close"].dropna(how="all", axis=1)
    volume = raw["Volume"].reindex(columns=prices.columns)
    meta = meta[meta["ticker"].isin(prices.columns)].reset_index(drop=True)
    first = prices.apply(pd.Series.first_valid_index)
    meta["list_date"] = meta["ticker"].map(first)
    meta["delist_date"] = pd.NaT
    meta["delist_type"] = ""
    meta["delist_return"] = 0.0
    meta["shares_out"] = np.nan          # unknown -> dollar volume used as size proxy
    meta["borrow_fee"] = 0.0025
    meta["shortable"] = True
    return {"prices": prices, "volume": volume, "meta": meta,
            "fundamentals": None, "truth": None}
