"""Alpha research and validation: IC, ICIR, decay, quintiles, regimes,
turnover, capacity and incremental (Fama-MacBeth) value after costs.

All functions take *monthly* cross-sections: `signals[name]` and `fwd[h]`
are DataFrames indexed by rebalance date with tickers as columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _row_corr(a: pd.DataFrame, b: pd.DataFrame, method: str) -> pd.Series:
    out = {}
    for d in a.index:
        x, y = a.loc[d], b.loc[d]
        m = x.notna() & y.notna()
        if m.sum() < 30:
            continue
        if method == "spearman":
            out[d] = x[m].rank().corr(y[m].rank())
        else:
            out[d] = x[m].corr(y[m])
    return pd.Series(out, dtype=float)


def ic_series(sig: pd.DataFrame, fwd: pd.DataFrame, method: str = "spearman") -> pd.Series:
    return _row_corr(sig, fwd.reindex(index=sig.index, columns=sig.columns), method)


def ic_summary(ic: pd.Series, periods_per_year: int = 12) -> dict:
    ic = ic.dropna()
    if len(ic) < 3:
        return {"ic_mean": np.nan, "ic_std": np.nan, "icir": np.nan, "t_stat": np.nan, "hit_rate": np.nan}
    m, s = ic.mean(), ic.std()
    return {"ic_mean": m, "ic_std": s, "icir": m / s * np.sqrt(periods_per_year),
            "t_stat": m / s * np.sqrt(len(ic)), "hit_rate": (ic > 0).mean(), "n": len(ic)}


def quantile_returns(sig: pd.DataFrame, fwd: pd.DataFrame, q: int = 5) -> pd.DataFrame:
    """Mean forward return of each signal quantile, per date (rows) x quantile."""
    fwd = fwd.reindex(index=sig.index, columns=sig.columns)
    rows = {}
    for d in sig.index:
        x, y = sig.loc[d], fwd.loc[d]
        m = x.notna() & y.notna()
        if m.sum() < q * 10:
            continue
        bins = pd.qcut(x[m].rank(method="first"), q, labels=range(1, q + 1))
        rows[d] = y[m].groupby(bins, observed=True).mean()
    return pd.DataFrame(rows).T


def rank_autocorr(sig: pd.DataFrame) -> float:
    """Average month-on-month rank autocorrelation (1 - turnover proxy)."""
    vals = []
    for d0, d1 in zip(sig.index[:-1], sig.index[1:]):
        a, b = sig.loc[d0], sig.loc[d1]
        m = a.notna() & b.notna()
        if m.sum() > 30:
            vals.append(a[m].rank().corr(b[m].rank()))
    return float(np.mean(vals)) if vals else np.nan


def factor_correlation(signals: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Time-average of cross-sectional Spearman correlations between signals."""
    names = list(signals)
    dates = signals[names[0]].index
    acc = np.zeros((len(names), len(names)))
    n = 0
    for d in dates:
        mat = pd.DataFrame({k: signals[k].loc[d] for k in names}).dropna(how="all")
        if len(mat) < 30:
            continue
        acc += mat.rank().corr().fillna(0).values
        n += 1
    return pd.DataFrame(acc / max(n, 1), index=names, columns=names)


def regime_ic(ic: pd.Series, market_fwd: pd.Series, market_vol: pd.Series,
              macro: pd.DataFrame | None = None) -> dict:
    """IC conditional on market direction and volatility regime and, when FRED data is
    loaded, on macro regimes known at the signal date: yield curve (10y-2y) inverted or not,
    and credit spread (Baa - 10y Treasury) above or below its median."""
    ic = ic.dropna()
    up = market_fwd.reindex(ic.index) > 0
    hv = market_vol.reindex(ic.index) > market_vol.reindex(ic.index).median()
    out = {"ic_up_mkt": ic[up].mean(), "ic_down_mkt": ic[~up].mean(),
           "ic_high_vol": ic[hv].mean(), "ic_low_vol": ic[~hv].mean()}
    if macro is not None:
        m = macro.reindex(ic.index)
        if "T10Y2Y" in m:
            inv = m["T10Y2Y"] < 0
            out.update({"ic_curve_inverted": ic[inv].mean(), "ic_curve_normal": ic[~inv].mean()})
        if "BAA10Y" in m:
            wide = m["BAA10Y"] > m["BAA10Y"].median()
            out.update({"ic_credit_wide": ic[wide].mean(), "ic_credit_tight": ic[~wide].mean()})
    return out


def fama_macbeth_incremental(sig: pd.DataFrame, control: pd.DataFrame, fwd: pd.DataFrame) -> float:
    """t-stat of the signal's slope when the composite of all *other*
    signals is included as a control (does it add incremental information?)."""
    fwd = fwd.reindex(index=sig.index, columns=sig.columns)
    betas = []
    for d in sig.index:
        x, c, y = sig.loc[d], control.loc[d], fwd.loc[d]
        m = x.notna() & c.notna() & y.notna()
        if m.sum() < 50:
            continue
        X = np.column_stack([np.ones(m.sum()), x[m], c[m]])
        yr = y[m].rank(pct=True) - 0.5
        coef, *_ = np.linalg.lstsq(X, yr, rcond=None)
        betas.append(coef[1])
    b = np.array(betas)
    return float(b.mean() / b.std() * np.sqrt(len(b))) if len(b) > 3 else np.nan


def capacity_usd(sig: pd.DataFrame, adv_usd: pd.DataFrame, q: int = 5,
                 participation: float = 0.10, autocorr: float = 0.9) -> float:
    """Rough AUM capacity: the long/short quintile book can be rebuilt each
    month while trading at most `participation` x ADV per name.  Higher
    turnover (lower rank autocorrelation) means less capacity."""
    caps = []
    for d in sig.index[::3]:
        x = sig.loc[d].dropna()
        if len(x) < 50:
            continue
        r = x.rank(pct=True)
        legs = r[(r > 1 - 1 / q) | (r <= 1 / q)].index
        adv = adv_usd.loc[:d].iloc[-1].reindex(legs).dropna()
        if len(adv) == 0:
            continue
        # gross book of 2 x AUM spread equally over len(legs) names
        per_name_turn = max(1 - autocorr, 0.05)
        caps.append(adv.quantile(0.1) * participation * len(adv) / (2 * per_name_turn))
    return float(np.median(caps)) if caps else np.nan


def signal_report(signals_z: dict, fwd: dict, horizon: int, mkt_fwd, mkt_vol,
                  adv_usd: pd.DataFrame, cost_bps_per_turn: float, macro=None) -> pd.DataFrame:
    """One row per signal with every validation statistic."""
    from .factors import FAMILY_OF
    names = list(signals_z)
    composite = sum(signals_z[n].fillna(0) for n in names) / len(names)
    rows = []
    for n in names:
        sig = signals_z[n]
        ic_s = ic_series(sig, fwd[horizon], "spearman")
        ic_p = ic_series(sig, fwd[horizon], "pearson")
        summ = ic_summary(ic_s)
        qr = quantile_returns(sig, fwd[horizon])
        hml = (qr.iloc[:, -1] - qr.iloc[:, 0]).mean() if len(qr) else np.nan
        ac = rank_autocorr(sig)
        # turnover of a quintile L/S book ~ (1 - autocorr); cost per month
        cost = 2 * (1 - ac) * cost_bps_per_turn / 1e4
        others = (composite * len(names) - sig.fillna(0)) / (len(names) - 1)
        row = {"signal": n, "family": FAMILY_OF.get(n, "?"),
               "ic_pearson": ic_p.mean(), "ic_spearman": summ["ic_mean"],
               "icir": summ["icir"], "t_stat": summ["t_stat"], "hit_rate": summ["hit_rate"],
               "q5_minus_q1_monthly": hml, "net_hml_monthly": abs(hml) - cost if pd.notna(hml) else np.nan,
               "rank_autocorr": ac,
               "incremental_t": fama_macbeth_incremental(sig, others, fwd[horizon]),
               "capacity_usd_m": capacity_usd(sig, adv_usd, autocorr=ac) / 1e6}
        for h, f in fwd.items():
            row[f"ic_h{h}"] = ic_series(sig, f, "spearman").mean()
        row.update(regime_ic(ic_s, mkt_fwd, mkt_vol, macro))
        rows.append(row)
    return pd.DataFrame(rows).set_index("signal")
