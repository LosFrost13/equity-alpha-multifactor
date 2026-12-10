"""Live-style risk reporting and return attribution.

Daily P&L identity (verified in tests):
    NAV_t - NAV_{t-1} = sum_i h_{i,t-1} r_{i,t}             (position P&L)
                       + financing_t - borrow_t - costs_t
and position P&L is split with the risk model:
    sum_i h_i r_i = net_exposure x market                      (market)
                  + sum_ind e_ind x (f_ind - market)           (industry)
                  + sum_style e_style x f_style                (style)
                  + sum_i h_i e_i                              (specific)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .risk_model import STYLES, market_factor_split


def pnl_attribution(res, ds, rm) -> pd.DataFrame:
    days = res.daily.index
    cols = ds.prices.columns
    px = ds.prices.ffill().reindex(days)
    h = (res.holdings * px).shift(1).fillna(0.0)          # dollars held overnight
    r = ds.returns.reindex(days).fillna(0.0)
    pos_pnl = (h * r).sum(axis=1)
    fsplit = market_factor_split(rm, ds.mcap).reindex(days).fillna(0.0)
    resid = rm.resid.reindex(days)
    sec = ds.sectors.reindex(cols)
    hm = h.where(resid.notna() & (h != 0), 0.0)        # names the risk model explains
    ind_e = hm.T.groupby(sec).sum().T.reindex(columns=rm.industries, fill_value=0.0)
    att = pd.DataFrame(index=days)
    att["market"] = ind_e.sum(axis=1) * fsplit["market"]
    att["industry"] = (ind_e * fsplit[rm.industries]).sum(axis=1)
    for s_ in STYLES:
        e = (hm * rm.style_exp[s_].reindex(days).fillna(0.0)).sum(axis=1)
        att[f"style_{s_}"] = e * fsplit[s_]
    att["specific"] = pos_pnl - att.sum(axis=1)
    dl = res.daily
    att["financing"] = dl["financing"]
    att["borrow"] = -dl["borrow"]
    att["trading_costs"] = -(dl["commission"] + dl["spread"] + dl["impact"])
    att["total"] = att.sum(axis=1)
    att["nav_change"] = dl["nav"].diff().fillna(dl["nav"].iloc[0] - res.initial_nav)
    att["unexplained"] = att["nav_change"] - att["total"]
    return att


def risk_report(res, ds, rm, window: int = 252) -> pd.DataFrame:
    """Daily exposures, realised beta, historical VaR / expected shortfall,
    drawdown and liquidity (days to liquidate at 10% ADV)."""
    d = res.daily
    r = d["ret"]
    days = d.index
    mkt = ds.mkt.reindex(days)
    beta = r.rolling(63, min_periods=40).cov(mkt) / mkt.rolling(63, min_periods=40).var()
    var95 = -r.rolling(window, min_periods=60).quantile(0.05)
    var99 = -r.rolling(window, min_periods=60).quantile(0.01)
    es95 = -r.rolling(window, min_periods=60).apply(lambda x: x[x <= np.quantile(x, 0.05)].mean(), raw=True)
    adv_sh = ds.volume.rolling(63, min_periods=20).mean().reindex(days)
    dtl = (res.holdings.abs() / (0.10 * adv_sh)).replace([np.inf], np.nan)
    out = pd.DataFrame({
        "gross_leverage": d["gross_lev"], "net_leverage": d["net_lev"], "realised_beta_63d": beta,
        "var95_1d": var95, "var99_1d": var99, "es95_1d": es95,
        "drawdown": d["nav"] / d["nav"].cummax() - 1,
        "max_days_to_liquidate": dtl.max(axis=1),
        "pct_book_liquid_1d": (dtl <= 1).where(res.holdings != 0).mean(axis=1),
    })
    return out


def style_exposures(res, ds, rm) -> pd.DataFrame:
    """Portfolio style exposures (NAV-normalised) on each rebalance+1 day."""
    days = res.daily.index
    px = ds.prices.ffill().reindex(days)
    w = (res.holdings * px).div(res.daily["nav"], axis=0)
    rows = {}
    for dt in res.rebalances["date"]:
        nxt = days[days > dt]
        if len(nxt) == 0:
            continue
        e = nxt[min(1, len(nxt) - 1)]
        rows[e] = {s: float((w.loc[e] * rm.style_exp[s].loc[e].reindex(w.columns).fillna(0)).sum())
                   for s in STYLES}
    return pd.DataFrame(rows).T
