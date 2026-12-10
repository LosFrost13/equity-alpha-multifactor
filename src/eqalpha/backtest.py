"""Daily walk-forward portfolio simulator with a full trade ledger.

Timeline for each rebalance (no look-ahead):
  close of month-end day d : signals, forecasts and risk model use data <= d;
                             optimiser produces target weights
  close of day d+1 (..d+k) : weights converted to share orders at that day's
                             prices and NAV; orders execute (immediate or
                             participation schedule)
Every day: delisting proceeds booked, cash financing and borrow fees
accrued, positions marked to market.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .execution import schedule, target_shares, trade_costs
from .factors import rolling_beta
from .optimizer import OptInputs, build_cost_terms, check_constraints, optimize


@dataclass
class BacktestResult:
    name: str
    daily: pd.DataFrame
    trades: pd.DataFrame
    rebalances: pd.DataFrame
    holdings: pd.DataFrame          # shares, dates x tickers (end of day)
    initial_nav: float
    meta: dict = field(default_factory=dict)


def cash_rate_series(ds, cfg: Config) -> pd.Series:
    """Annual cash/financing rate per day: the 3-month T-bill (FRED DTB3) when macro data is
    loaded, otherwise the flat rate in the config."""
    flat = pd.Series(cfg.costs.cash_rate, index=ds.prices.index)
    macro = getattr(ds, "macro", None)
    if macro is None or "DTB3" not in macro:
        return flat
    return (macro["DTB3"].reindex(ds.prices.index).ffill() / 100).fillna(flat)


class Backtester:
    def __init__(self, ds, rm, cfg: Config = Config()):
        self.ds, self.rm, self.cfg = ds, rm, cfg
        beta, _ = rolling_beta(ds.returns, ds.mkt)
        self.beta_blume = (0.67 * beta + 0.33).fillna(1.0)
        meta = ds.meta.set_index("ticker").reindex(ds.prices.columns)
        self.shortable = meta["shortable"].fillna(True).values.astype(bool)
        self.borrow_fee = meta["borrow_fee"].fillna(cfg.costs.gc_borrow_fee).values
        self.delist_date = meta["delist_date"]
        self.delist_ret = meta["delist_return"].fillna(0.0).values
        self.adv_shares = ds.volume.rolling(63, min_periods=20).mean()
        self.industries = pd.get_dummies(ds.sectors.reindex(ds.prices.columns)).astype(float)
        self.cash_rate = cash_rate_series(ds, cfg)

    # ------------------------------------------------------------------ targets
    def optimized_target(self, scores: pd.DataFrame, ic_prior: float = 0.03, cost_mult=1.0):
        ds, rm, pc = self.ds, self.rm, self.cfg.portfolio
        cols = ds.prices.columns

        def fn(d, w_prev, nav):
            if d not in scores.index:
                return None, {}
            uni = ds.universe.loc[d].reindex(cols).fillna(False).values.astype(bool)
            z = scores.loc[d].reindex(cols).fillna(0.0).values
            sig21 = (ds.sigma_d.loc[d].reindex(cols) * np.sqrt(21)).fillna(0.1).values
            mu = np.where(uni, ic_prior * sig21 * z, 0.0)
            B, F, D = rm.at(d, cols)
            price = ds.prices.loc[d].reindex(cols).values
            lin, imp = build_cost_terms(price, ds.adv_usd.loc[d].reindex(cols).values,
                                        ds.sigma_d.loc[d].reindex(cols).values,
                                        ds.spread_bps.loc[d].reindex(cols).values, nav, self.cfg.costs)
            max_trade = np.nan_to_num(pc.adv_participation * ds.adv_usd.loc[d].reindex(cols).values / nav)
            inp = OptInputs(tickers=cols, mu=mu, B=B.values, F=F, D=D.values,
                            beta=self.beta_blume.loc[d].reindex(cols).values,
                            industry=self.industries.values, w_prev=w_prev, in_universe=uni,
                            shortable=self.shortable, borrow_fee=self.borrow_fee,
                            lin_cost=lin, impact_k=imp, max_trade=max_trade)
            w, status = optimize(inp, pc, cost_mult=cost_mult)
            relaxed = False
            if w is None:
                w, status = optimize(inp, pc, cost_mult=cost_mult, relax_liquidity=True)
                relaxed = True
            if w is None:
                return None, {"status": status}
            info = {"status": status, "liquidity_relaxed": relaxed, **check_constraints(w, inp, pc)}
            info["ex_ante_alpha_21d"] = float(mu @ w)
            return w, info
        return fn

    def quantile_target(self, scores: pd.DataFrame, q: int = 5, gross: float = 2.0):
        ds = self.ds
        cols = ds.prices.columns

        def fn(d, w_prev, nav):
            if d not in scores.index:
                return None, {}
            s = scores.loc[d].reindex(cols)
            uni = ds.universe.loc[d].reindex(cols).fillna(False).values.astype(bool)
            s = s.where(uni).dropna()
            r = s.rank(pct=True)
            longs, shorts = r[r > 1 - 1 / q].index, r[r <= 1 / q].index
            shorts = [t for t in shorts if self.shortable[cols.get_loc(t)]]
            w = pd.Series(0.0, index=cols)
            w[longs] = gross / 2 / len(longs)
            w[shorts] = -gross / 2 / len(shorts)
            return w.values, {"status": "rule", "gross": gross, "net": w.sum()}
        return fn

    # --------------------------------------------------------------------- run
    def run(self, target_fn, start, end=None, name="strategy", execution="immediate",
            cost_mult: float = 1.0) -> BacktestResult:
        ds, cc = self.ds, self.cfg.costs
        days = ds.prices.index[(ds.prices.index >= start) & ((ds.prices.index <= end) if end else True)]
        cols = ds.prices.columns
        P = ds.prices.reindex(days).values
        P_ff = ds.prices.ffill().reindex(days).values
        adv_sh = self.adv_shares.reindex(days).values
        sig = ds.sigma_d.reindex(days).values
        spr = ds.spread_bps.reindex(days).values
        rebal_set = set(ds.rebal_dates)
        delist_on = {d: np.where(self.delist_date.values == np.datetime64(d))[0] for d in days}

        nav0 = self.cfg.portfolio.initial_nav
        shares = np.zeros(len(cols))
        cash = nav0
        pending: list[np.ndarray] = []
        pending_w = None
        daily, trades, rebs, hold = [], [], [], np.zeros((len(days), len(cols)))
        for t, d in enumerate(days):
            px = P_ff[t]
            # 1. delistings -> cash at last price x (1 + delisting return)
            for i in delist_on[d]:
                if shares[i] != 0:
                    last = P_ff[t - 1, i] if t > 0 else px[i]
                    proceeds = shares[i] * last * (1 + self.delist_ret[i])
                    cash += proceeds
                    trades.append({"date": d, "ticker": cols[i], "shares": -shares[i],
                                   "price": last * (1 + self.delist_ret[i]), "notional": -proceeds,
                                   "commission": 0.0, "spread": 0.0, "impact": 0.0, "kind": "delist"})
                    shares[i] = 0.0
            # 2. financing and borrow
            mv = np.nan_to_num(shares * px)
            short_mv = -mv[mv < 0].sum()
            rate_t = float(self.cash_rate.loc[d])
            fin = cash * rate_t / 252
            borrow = (np.where(mv < 0, -mv, 0) * (self.borrow_fee + cc.short_rebate_haircut)).sum() / 252
            cash += fin - borrow
            # 3. execute today's child orders at the close
            comm_t = spr_t = imp_t = 0.0
            if pending_w is not None:
                # convert target weights to share orders at today's prices/NAV
                nav_pre = cash + np.nansum(shares * px)
                orders = target_shares(pending_w, nav_pre, px) - shares
                pending = schedule(orders, execution, cc.vwap_days)
                pending_w = None
            if pending:
                q = pending.pop(0)
                tradable = np.isfinite(P[t]) & (q != 0)
                q = np.where(tradable, q, 0.0)
                c, s, im = trade_costs(q, px, adv_sh[t], sig[t], spr[t], cc, cost_mult)
                c, s, im = [np.nan_to_num(a) for a in (c, s, im)]
                cash -= np.nansum(q * px) + c.sum() + s.sum() + im.sum()
                shares += q
                comm_t, spr_t, imp_t = c.sum(), s.sum(), im.sum()
                for i in np.where(q != 0)[0]:
                    trades.append({"date": d, "ticker": cols[i], "shares": q[i], "price": px[i],
                                   "notional": q[i] * px[i], "commission": c[i], "spread": s[i],
                                   "impact": im[i], "kind": "trade"})
            nav = cash + np.nansum(shares * px)
            # 4. rebalance decision at the close (executes from next day)
            if d in rebal_set and t < len(days) - 1:
                w_prev = np.where(nav != 0, np.nan_to_num(shares * px) / nav, 0)
                w, info = target_fn(d, w_prev, nav)
                if w is not None:
                    pending_w, pending = w, []
                    rebs.append({"date": d, "nav": nav, **info,
                                 "turnover": np.abs(w - w_prev).sum() / 2})
            mv = np.nan_to_num(shares * px)
            hold[t] = shares
            daily.append({"date": d, "nav": nav, "cash": cash, "long_mv": mv[mv > 0].sum(),
                          "short_mv": mv[mv < 0].sum(), "commission": comm_t, "spread": spr_t,
                          "impact": imp_t, "borrow": borrow, "financing": fin, "cash_rate": rate_t,
                          "n_long": int((shares > 0).sum()), "n_short": int((shares < 0).sum())})
        daily = pd.DataFrame(daily).set_index("date")
        daily["ret"] = daily["nav"].pct_change().fillna(daily["nav"].iloc[0] / nav0 - 1)
        daily["gross_lev"] = (daily["long_mv"] - daily["short_mv"]) / daily["nav"]
        daily["net_lev"] = (daily["long_mv"] + daily["short_mv"]) / daily["nav"]
        return BacktestResult(name=name, daily=daily, trades=pd.DataFrame(trades),
                              rebalances=pd.DataFrame(rebs), initial_nav=nav0,
                              holdings=pd.DataFrame(hold, index=days, columns=cols),
                              meta={"execution": execution, "cost_mult": cost_mult})


def performance(daily: pd.DataFrame, rebalances: pd.DataFrame | None = None, nav0: float = None,
                rf: float = 0.02) -> dict:
    """Sharpe is computed on returns in excess of the cash rate the book earns."""
    r = daily["ret"]
    ex = r - (daily["cash_rate"] if "cash_rate" in daily else rf) / 252
    ann = 252
    nav = daily["nav"]
    dd = nav / nav.cummax() - 1
    years = len(r) / ann
    total = nav.iloc[-1] / (nav0 or nav.iloc[0]) - 1
    costs = daily[["commission", "spread", "impact"]].sum().sum()
    out = {
        "cagr": (1 + total) ** (1 / years) - 1 if years > 0 else np.nan,
        "ann_vol": r.std() * np.sqrt(ann),
        "sharpe": ex.mean() / ex.std() * np.sqrt(ann) if ex.std() > 0 else np.nan,
        "max_drawdown": dd.min(),
        "total_return": total,
        "trading_costs_usd": costs,
        "borrow_usd": daily["borrow"].sum(),
        "avg_gross_leverage": daily["gross_lev"].mean(),
        "avg_net_leverage": daily["net_lev"].mean(),
    }
    if rebalances is not None and len(rebalances):
        out["avg_monthly_turnover"] = rebalances["turnover"].mean()
    return out
