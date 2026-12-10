"""Independent reconciliation of the trade ledger.

The backtester's NAV is recomputed from scratch using ONLY
  * the trade ledger (fills, prices, costs, delisting proceeds),
  * market prices, borrow fees and the cash rate,
with separate code from the simulator.  Positions, cash and NAV must agree
to within rounding on every day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def reconcile(res, ds, cfg) -> dict:
    days = res.daily.index
    cols = ds.prices.columns
    px = ds.prices.ffill().reindex(days)
    tr = res.trades.copy()
    meta = ds.meta.set_index("ticker").reindex(cols)
    fee = (meta["borrow_fee"].fillna(cfg.costs.gc_borrow_fee) + cfg.costs.short_rebate_haircut).values

    flows = tr.pivot_table(index="date", columns="ticker", values="shares", aggfunc="sum")
    flows = flows.reindex(index=days, columns=cols).fillna(0.0)
    positions = flows.cumsum()
    dl = tr[tr["kind"] == "delist"]
    delist_flows = dl.pivot_table(index="date", columns="ticker", values="shares", aggfunc="sum")
    delist_flows = delist_flows.reindex(index=days, columns=cols).fillna(0.0).values
    pos_diff = (positions - res.holdings).abs().to_numpy().max()

    cash_flow = -(tr["notional"] + tr["commission"] + tr["spread"] + tr["impact"])
    cash_by_day = cash_flow.groupby(tr["date"]).sum().reindex(days).fillna(0.0)
    delist_by_day = tr[tr["kind"] == "delist"].groupby("date")["notional"].sum().reindex(days).fillna(0.0)
    trade_by_day = cash_by_day + delist_by_day        # trades only (delist added before financing)

    from .backtest import cash_rate_series
    rate = cash_rate_series(ds, cfg).reindex(days).values
    cash = res.initial_nav
    navs = []
    pos_prev = np.zeros(len(cols))
    P = px.values
    for t, d in enumerate(days):
        cash += -delist_by_day.iloc[t]                # delisting proceeds (notional is -proceeds)
        mv_prev_pos = np.nan_to_num((pos_prev + delist_flows[t]) * P[t])
        fin = cash * rate[t] / 252
        borrow = (np.where(mv_prev_pos < 0, -mv_prev_pos, 0) * fee).sum() / 252
        cash += fin - borrow + trade_by_day.iloc[t]
        pos_prev = positions.values[t]
        navs.append(cash + np.nansum(pos_prev * P[t]))
    nav = pd.Series(navs, index=days)
    nav_diff = (nav - res.daily["nav"]).abs()
    return {
        "max_position_diff_shares": float(pos_diff),
        "max_nav_diff_usd": float(nav_diff.max()),
        "max_nav_diff_bps": float((nav_diff / res.daily["nav"]).max() * 1e4),
        "n_trades": int((tr["kind"] == "trade").sum()),
        "n_delistings": int((tr["kind"] == "delist").sum()),
        "passed": bool(pos_diff < 1e-6 and (nav_diff / res.daily["nav"]).max() < 1e-8),
    }


def constraint_audit(res, ds, bt, cfg) -> pd.DataFrame:
    """Verify portfolio constraints on the *executed* book (after fills,
    rounding and one day of price drift), at every rebalance."""
    pc = cfg.portfolio
    days = res.daily.index
    px = ds.prices.ffill().reindex(days)
    rows = []
    ind = bt.industries.values
    for d in res.rebalances["date"]:
        nxt = days[days > d]
        if len(nxt) < 1:
            continue
        e = nxt[min(len(nxt) - 1, (cfg.costs.vwap_days - 1) if res.meta["execution"] == "participation" else 0)]
        w = (res.holdings.loc[e] * px.loc[e] / res.daily.loc[e, "nav"]).fillna(0).values
        beta = bt.beta_blume.loc[d].reindex(ds.prices.columns).values
        rows.append({
            "signal_date": d, "executed_date": e, "gross": np.abs(w).sum(), "net": w.sum(),
            "max_abs_weight": np.abs(w).max(), "beta": float(np.nansum(beta * w)),
            "max_abs_industry_net": np.abs(ind.T @ w).max(),
            "short_in_non_shortable": float(-w[~bt.shortable].clip(max=0).sum()),
        })
    a = pd.DataFrame(rows)
    dl = res.trades[res.trades["kind"] == "delist"] if len(res.trades) else pd.DataFrame(columns=["date"])
    a["note"] = [
        "delisting between signal and execution: " + ",".join(
            dl[(dl["date"] > r.signal_date) & (dl["date"] <= r.executed_date)]["ticker"])
        if ((dl["date"] > r.signal_date) & (dl["date"] <= r.executed_date)).any() else ""
        for r in a.itertuples()]
    a["ok"] = ((a["gross"] <= pc.max_gross) & (a["net"].abs() <= pc.max_abs_net)
               & (a["max_abs_weight"] <= pc.max_weight)
               & (a["beta"].between(*pc.beta_bounds))
               & (a["max_abs_industry_net"] <= pc.max_industry_net)
               & (a["short_in_non_shortable"] <= 1e-9))
    return a
