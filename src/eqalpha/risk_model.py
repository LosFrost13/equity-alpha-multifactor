"""Fundamental multifactor risk model:  r = B f + e,   Sigma = B F B' + D.

Factors
  * market (cap-weighted average of industry factor returns)
  * 11 industries (expressed relative to the market)
  * 6 styles: beta, momentum, size, value, volatility, liquidity
Exposures B at date t are built from data up to t-1.  Factor returns are
estimated each day by weighted least squares (weights = sqrt(market cap)).
F is an EWMA covariance of factor returns (half-life 90d); D is an EWMA of
squared residuals (half-life 60d) shrunk toward the industry median.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from .factors import rolling_beta, sector_neutralize, winsorize_rows, zscore_rows

STYLES = ["beta", "momentum", "size", "value", "volatility", "liquidity"]


def _z(df):
    return zscore_rows(winsorize_rows(df, 0.01)).fillna(0.0)


@dataclass
class RiskModel:
    dates: pd.DatetimeIndex
    tickers: pd.Index
    industries: list
    style_exp: dict              # style -> DataFrame (dates x tickers), lagged
    factor_returns: pd.DataFrame # dates x (industries + styles)
    resid: pd.DataFrame          # dates x tickers
    F: dict                      # date -> factor covariance (daily units)
    spec_var: pd.DataFrame       # dates x tickers (daily units)
    sector_of: pd.Series

    @property
    def factor_names(self):
        return self.industries + STYLES

    def exposures(self, date, tickers) -> pd.DataFrame:
        sec = self.sector_of.reindex(tickers)
        ind = pd.get_dummies(sec).reindex(columns=self.industries, fill_value=0).astype(float)
        sty = pd.DataFrame({s: self.style_exp[s].loc[date].reindex(tickers) for s in STYLES})
        return pd.concat([ind, sty.fillna(0.0)], axis=1)

    def at(self, date, tickers, horizon_days: int = 21):
        """(B, F, D) scaled to `horizon_days`."""
        B = self.exposures(date, tickers)
        F = self.F[date] * horizon_days
        D = self.spec_var.loc[date].reindex(tickers)
        D = D.fillna(D.median()) * horizon_days
        return B, F, D

    def cov(self, date, tickers, horizon_days: int = 21) -> np.ndarray:
        B, F, D = self.at(date, tickers, horizon_days)
        return B.values @ F @ B.values.T + np.diag(D.values)


def build_risk_model(returns, prices, volume, mcap, mkt, sectors, signals_bm=None,
                     universe_daily=None, hl_factor=90, hl_spec=60) -> RiskModel:
    dates = returns.index
    tickers = returns.columns
    industries = sorted(sectors.unique())
    beta, idio = rolling_beta(returns, mkt)
    lr = np.log1p(returns.fillna(0)).where(prices.notna())
    raw = {
        "beta": beta,
        "momentum": lr.shift(21).rolling(231, min_periods=180).sum(),
        "size": np.log(mcap),
        "value": signals_bm if signals_bm is not None else -lr.rolling(756, min_periods=252).sum(),
        "volatility": returns.rolling(63, min_periods=40).std(),
        "liquidity": np.log((prices * volume).rolling(63, min_periods=40).mean() / mcap),
    }
    live = prices.notna() if universe_daily is None else universe_daily
    style_exp = {k: _z(v.where(live)).shift(1).where(live) for k, v in raw.items()}

    sec = sectors.reindex(tickers)
    ind_dummies = pd.get_dummies(sec).reindex(columns=industries, fill_value=0).astype(float).values
    w_all = np.sqrt(mcap.shift(1))
    k = len(industries) + len(STYLES)
    fr = np.full((len(dates), k), np.nan)
    resid = np.full((len(dates), len(tickers)), np.nan)
    R = returns.values
    S = np.stack([style_exp[s].values for s in STYLES], axis=2)  # T x N x 6
    W = w_all.values
    for t in range(len(dates)):
        m = np.isfinite(R[t]) & np.isfinite(W[t]) & live.values[t] & np.isfinite(S[t]).all(axis=1)
        if m.sum() < 60:
            continue
        X = np.hstack([ind_dummies[m], S[t][m]])
        w = W[t][m]
        sw = np.sqrt(w / w.sum())
        coef, *_ = np.linalg.lstsq(X * sw[:, None], R[t][m] * sw, rcond=None)
        fr[t] = coef
        resid[t, m] = R[t][m] - X @ coef
    factor_returns = pd.DataFrame(fr, index=dates, columns=industries + STYLES)
    resid = pd.DataFrame(resid, index=dates, columns=tickers)

    # EWMA factor covariance, evaluated at every date (using data up to t)
    lam = 0.5 ** (1 / hl_factor)
    F = {}
    cov = None
    for t, d in enumerate(dates):
        f = factor_returns.iloc[t].values
        if np.isfinite(f).all():
            outer = np.outer(f, f)
            cov = outer if cov is None else lam * cov + (1 - lam) * outer
        if cov is not None:
            F[d] = cov + np.eye(k) * 1e-8
    spec = (resid ** 2).ewm(halflife=hl_spec, min_periods=20).mean()
    ind_med = spec.T.groupby(sec).transform("median").T
    spec_var = 0.7 * spec + 0.3 * ind_med
    spec_var = spec_var.clip(lower=(0.08 ** 2) / 252)
    return RiskModel(dates=dates, tickers=tickers, industries=industries, style_exp=style_exp,
                     factor_returns=factor_returns, resid=resid, F=F, spec_var=spec_var,
                     sector_of=sectors)


def market_factor_split(rm: RiskModel, mcap: pd.DataFrame) -> pd.DataFrame:
    """Express industry factor returns as market + (industry - market)."""
    fr = rm.factor_returns
    sec = rm.sector_of.reindex(mcap.columns)
    ind_cap = mcap.shift(1).T.groupby(sec).sum().T.reindex(columns=rm.industries)
    w = ind_cap.div(ind_cap.sum(axis=1), axis=0)
    mkt = (fr[rm.industries] * w).sum(axis=1)
    out = fr.copy()
    out[rm.industries] = fr[rm.industries].sub(mkt, axis=0)
    out.insert(0, "market", mkt)
    return out


def covariance_bias_test(rm: RiskModel, returns: pd.DataFrame, universe: pd.DataFrame,
                         dates, n_port: int = 25, seed: int = 0, horizon: int = 21) -> pd.DataFrame:
    """Compare sample, Ledoit-Wolf and factor covariance forecasts.

    For random dollar-neutral portfolios, standardise the realised next-21d
    return by each model's predicted volatility.  A perfect forecast gives a
    bias statistic (std of standardised returns) of 1.0.
    """
    rng = np.random.default_rng(seed)
    z = {"sample_252d": [], "ledoit_wolf_252d": [], "factor_model": []}
    idx = returns.index
    for d in dates:
        p = idx.get_loc(d)
        if p + horizon >= len(idx) or p < 252:
            continue
        tk = universe.columns[universe.loc[d].values.astype(bool)]
        hist = returns.iloc[p - 251:p + 1][tk].dropna(axis=1, thresh=240).fillna(0)
        tk = hist.columns
        fut = returns.iloc[p + 1:p + 1 + horizon][tk].fillna(0)
        realised_daily = fut.values
        S = np.cov(hist.values.T) * horizon
        L = LedoitWolf().fit(hist.values).covariance_ * horizon
        Fm = rm.cov(d, tk, horizon)
        for _ in range(n_port):
            w = rng.standard_normal(len(tk))
            w -= w.mean()
            w /= np.abs(w).sum()
            real = np.prod(1 + realised_daily @ w) - 1
            for name, C in [("sample_252d", S), ("ledoit_wolf_252d", L), ("factor_model", Fm)]:
                z[name].append(real / np.sqrt(w @ C @ w))
    rows = []
    for name, v in z.items():
        v = np.array(v)
        rows.append({"estimator": name, "bias_stat": v.std(), "n": len(v)})
    return pd.DataFrame(rows)
