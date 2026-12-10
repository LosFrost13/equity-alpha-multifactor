"""Alpha factor library: 34 candidate signals in six families.

Every signal is oriented so that a *higher* value is the hypothesised
long side (e.g. `low_vol` = minus volatility).  Each function only uses
data available at the close of the date on its row.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FAMILIES = {
    "value": ["earnings_yield", "book_to_market", "ebitda_ev", "fcf_yield", "sales_yield"],
    "momentum": ["mom_12_1", "mom_6_1", "mom_3m", "high_52w", "industry_mom"],
    "quality": ["roe", "roa", "gross_profitability", "low_accruals", "ebitda_margin",
                "low_leverage", "roe_stability"],
    "growth": ["sales_growth", "eps_growth", "low_asset_growth", "earnings_surprise"],
    "risk_liquidity": ["low_beta", "low_vol", "low_idio_vol", "low_turnover", "amihud_illiq",
                       "low_max_ret", "small_size"],
    "technical": ["reversal_5d", "reversal_21d", "ma_dev_50", "ma_dev_200", "rsi_oversold",
                  "volume_trend"],
}
# Sector-level signals lose all information if sector-neutralised.
NO_NEUTRALIZE = {"industry_mom"}
ALL_SIGNALS = [s for fam in FAMILIES.values() for s in fam]
FAMILY_OF = {s: fam for fam, sigs in FAMILIES.items() for s in sigs}


def rolling_beta(ret: pd.DataFrame, mkt: pd.Series, window: int = 252, min_periods: int = 126):
    m = mkt.reindex(ret.index)
    rm = ret.mul(m, axis=0).rolling(window, min_periods=min_periods).mean()
    r_ = ret.rolling(window, min_periods=min_periods).mean()
    m_ = m.rolling(window, min_periods=min_periods).mean()
    var_m = m.rolling(window, min_periods=min_periods).var(ddof=0)
    beta = (rm - r_.mul(m_, axis=0)).div(var_m, axis=0)
    var_r = ret.rolling(window, min_periods=min_periods).var(ddof=0)
    idio = np.sqrt((var_r - beta.pow(2).mul(var_m, axis=0)).clip(lower=0))
    return beta, idio


def market_return(ret: pd.DataFrame, mcap: pd.DataFrame) -> pd.Series:
    w = mcap.shift(1).where(ret.notna())
    return (ret * w).sum(axis=1) / w.sum(axis=1)


def compute_signals(prices, volume, ret, mcap, sectors: pd.Series, fund: dict | None,
                    val_px: pd.DataFrame | None = None) -> dict:
    """Return {signal_name: DataFrame(dates x tickers)} of raw oriented signals.

    `prices` are total-return (dividend-adjusted) prices used for momentum and technicals;
    `val_px` are split-adjusted traded prices used for valuation ratios and dollar volume
    (they are on the same per-share basis as the fundamentals). Defaults to `prices`."""
    s: dict[str, pd.DataFrame] = {}
    px = prices
    vp = prices if val_px is None else val_px
    lr = np.log1p(ret.fillna(0)).where(prices.notna())

    # ---- momentum -----------------------------------------------------------
    cum = lambda a, b: np.expm1(lr.shift(b).rolling(a - b, min_periods=int(0.8 * (a - b))).sum())
    s["mom_12_1"] = cum(252, 21)
    s["mom_6_1"] = cum(126, 21)
    s["mom_3m"] = cum(63, 0)
    s["high_52w"] = px / px.rolling(252, min_periods=200).max()
    sec_mom = s["mom_12_1"].T.groupby(sectors.reindex(px.columns)).transform("mean").T
    s["industry_mom"] = sec_mom

    # ---- risk / liquidity ---------------------------------------------------
    mkt = market_return(ret, mcap)
    beta, idio = rolling_beta(ret, mkt)
    vol63 = ret.rolling(63, min_periods=40).std()
    dollar_vol = vp * volume
    s["low_beta"] = -beta
    s["low_vol"] = -vol63
    s["low_idio_vol"] = -idio
    s["low_turnover"] = -(dollar_vol.rolling(63, min_periods=40).mean() / mcap)
    s["amihud_illiq"] = np.log((ret.abs() / dollar_vol).rolling(21, min_periods=15).mean() * 1e9 + 1e-12)
    s["low_max_ret"] = -ret.rolling(21, min_periods=15).max()
    s["small_size"] = -np.log(mcap)

    # ---- technical ----------------------------------------------------------
    s["reversal_5d"] = -cum(5, 0)
    s["reversal_21d"] = -cum(21, 0)
    s["ma_dev_50"] = px / px.rolling(50, min_periods=40).mean() - 1
    s["ma_dev_200"] = px / px.rolling(200, min_periods=150).mean() - 1
    gain = ret.clip(lower=0).ewm(alpha=1 / 14, min_periods=14).mean()
    loss = (-ret.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14).mean()
    s["rsi_oversold"] = -(100 - 100 / (1 + gain / loss))
    s["volume_trend"] = (volume.rolling(21, min_periods=15).mean()
                         / volume.rolling(252, min_periods=150).mean())

    # ---- fundamentals (point-in-time) --------------------------------------
    if fund is not None:
        f = fund
        s["earnings_yield"] = f["eps_ttm"] / vp
        s["book_to_market"] = f["bvps"] / vp
        s["ebitda_ev"] = f["ebitda_ttm"] / (vp + f["net_debt_ps"]).where(lambda x: x > 0)
        s["fcf_yield"] = f["fcf_ttm"] / vp
        s["sales_yield"] = f["sales_ttm"] / vp
        s["roe"] = f["eps_ttm"] / f["bvps"]
        s["roa"] = f["eps_ttm"] / f["assets_ps"]
        s["gross_profitability"] = f["gp_ttm"] / f["assets_ps"]
        s["low_accruals"] = -(f["eps_ttm"] - f["cfo_ttm"]) / f["assets_ps"]
        s["ebitda_margin"] = f["ebitda_ttm"] / f["sales_ttm"]
        s["low_leverage"] = -f["net_debt_ps"] / f["assets_ps"]
        s["roe_stability"] = -f["roe_std"]
        s["sales_growth"] = f["sales_growth"]
        s["eps_growth"] = f["eps_growth"]
        s["low_asset_growth"] = -f["asset_growth"]
        s["earnings_surprise"] = f["sue"]

    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in s.items()}


def winsorize_rows(df: pd.DataFrame, pct: float) -> pd.DataFrame:
    lo = df.quantile(pct, axis=1)
    hi = df.quantile(1 - pct, axis=1)
    return df.clip(lower=lo, upper=hi, axis=0)


def zscore_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1).replace(0, np.nan), axis=0)


def sector_neutralize(df: pd.DataFrame, sectors: pd.Series) -> pd.DataFrame:
    sec = sectors.reindex(df.columns)
    return df - df.T.groupby(sec).transform("mean").T


def preprocess(raw: pd.DataFrame, universe: pd.DataFrame, sectors: pd.Series,
               winsor: float = 0.01, neutralize: bool = True, min_coverage: float = 0.5):
    """Cross-sectional cleaning on the rows of `universe` (bool mask).

    winsorize -> z-score -> (sector-neutralize -> re-z-score) -> fill 0.
    Rows with < `min_coverage` non-missing names in the universe are NaN.
    """
    x = raw.reindex(index=universe.index, columns=universe.columns).where(universe)
    coverage = x.notna().sum(axis=1) / universe.sum(axis=1).replace(0, np.nan)
    x = zscore_rows(winsorize_rows(x, winsor))
    if neutralize:
        x = zscore_rows(sector_neutralize(x, sectors))
    x = x.where(~universe | x.notna(), 0.0).where(universe)
    x[coverage < min_coverage] = np.nan
    return x
