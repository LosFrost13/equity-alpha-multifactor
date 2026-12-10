"""Point-in-time data assembly.

Rules that prevent look-ahead bias:
  1. Fundamentals become visible on their *publication* date (`report_date`),
     never on the fiscal period end.
  2. Universe membership at date t uses only prices/volume up to t.
  3. Delisted stocks stay in history; their final (delisting) return is
     booked on the delisting date so returns are survivorship-free.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DataConfig

FUND_FIELDS = ["eps_ttm", "bvps", "sales_ttm", "ebitda_ttm", "fcf_ttm", "gp_ttm",
               "cfo_ttm", "assets_ps", "net_debt_ps", "sales_growth", "eps_growth",
               "sue", "roe_std", "asset_growth"]


def daily_returns(prices: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    ret = prices.pct_change(fill_method=None)
    m = meta.set_index("ticker")
    for tk, row in m[m["delist_date"].notna()].iterrows():
        if row["delist_date"] in ret.index:
            ret.loc[row["delist_date"], tk] = row["delist_return"]
    return ret


def forward_returns(returns: pd.DataFrame, prices: pd.DataFrame, h: int) -> pd.DataFrame:
    """Compound return from close(t) to close(t+h); after delisting the
    position is cash (0 return). NaN when the stock is not trading at t or
    when t+h is beyond the sample."""
    lr = np.log1p(returns.fillna(0.0))
    fwd = np.expm1(lr.rolling(h).sum().shift(-h))
    return fwd.where(prices.notna())


def pit_fundamentals(fund: pd.DataFrame, dates: pd.DatetimeIndex,
                     tickers, max_age_days: int = 400) -> dict[str, pd.DataFrame]:
    """Return {field: DataFrame(dates x tickers)} as known on each date."""
    f = fund.sort_values(["ticker", "period_end"]).copy()
    g = f.groupby("ticker", group_keys=False)
    s4 = lambda c: g[c].transform(lambda x: x.rolling(4).sum())
    f["eps_ttm"] = s4("eps")
    f["sales_ttm"] = s4("sales_ps")
    f["ebitda_ttm"] = s4("ebitda_ps")
    f["gp_ttm"] = s4("gross_profit_ps")
    f["cfo_ttm"] = s4("cfo_ps")
    f["fcf_ttm"] = f["cfo_ttm"] - s4("capex_ps")
    f["sales_growth"] = f["sales_ttm"] / g["sales_ttm"].shift(4) - 1
    d_eps = f["eps"] - g["eps"].shift(4)
    f["eps_growth"] = d_eps / f["bvps"].abs()
    f["_deps"] = d_eps
    f["sue"] = d_eps / f.groupby("ticker")["_deps"].transform(lambda x: x.rolling(8, min_periods=4).std())
    f["_roe"] = f["eps_ttm"] / f["bvps"]
    f["roe_std"] = f.groupby("ticker")["_roe"].transform(lambda x: x.rolling(8, min_periods=4).std())
    f["asset_growth"] = f["assets_ps"] / g["assets_ps"].shift(4) - 1

    # Several filings could share a report date; keep the latest fiscal period.
    f = f.sort_values(["ticker", "report_date", "period_end"]).drop_duplicates(
        ["ticker", "report_date"], keep="last")
    out = {}
    for field in FUND_FIELDS:
        wide = f.pivot(index="report_date", columns="ticker", values=field)
        idx = wide.index.union(dates)
        wide = wide.reindex(idx).ffill().reindex(dates)
        rep = f.pivot(index="report_date", columns="ticker", values="report_date")
        age_src = rep.reindex(idx).ffill().reindex(dates)
        age = (pd.DataFrame(np.repeat(dates.values[:, None], age_src.shape[1], 1),
                            index=dates, columns=age_src.columns) - age_src)
        wide = wide.where(age <= pd.Timedelta(days=max_age_days))
        out[field] = wide.reindex(columns=tickers)
    return out


def build_universe(prices: pd.DataFrame, volume: pd.DataFrame, meta: pd.DataFrame,
                   cfg: DataConfig = DataConfig(), mcap: pd.DataFrame | None = None) -> pd.DataFrame:
    """Monthly membership (month-end rows, bool). Uses data up to each date only.
    `prices` here should be traded (split-adjusted) prices; `mcap` overrides the size measure."""
    adv = (prices * volume).rolling(63, min_periods=40).mean()
    hist_len = prices.notna().cumsum()
    shares = meta.set_index("ticker")["shares_out"].reindex(prices.columns)
    if mcap is not None:
        size = mcap.fillna(adv * 100)
    else:
        size = prices * shares if shares.notna().any() else adv
    month_ends = prices.groupby(prices.index.to_period("M")).apply(lambda x: x.index[-1])
    rows = {}
    for d in month_ends:
        ok = (prices.loc[d] >= cfg.min_price) & (adv.loc[d] >= cfg.min_adv_usd) & (hist_len.loc[d] >= 252)
        top = size.loc[d][ok].nlargest(cfg.universe_size).index
        rows[d] = prices.columns.isin(top)
    return pd.DataFrame(rows, index=prices.columns).T


def market_cap(prices: pd.DataFrame, meta: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    shares = meta.set_index("ticker")["shares_out"].reindex(prices.columns)
    if shares.notna().any():
        return prices * shares
    return (prices * volume).rolling(63, min_periods=20).mean() * 100  # proxy
