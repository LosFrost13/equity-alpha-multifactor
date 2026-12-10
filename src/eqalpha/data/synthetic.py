"""Synthetic US-equity-like market with a *known* data-generating process.

Why synthetic?  Point-in-time fundamentals, historical index membership and
borrow data are paid datasets.  A simulated market with a documented ground
truth lets us test the research pipeline itself: a correct pipeline must
recover the signals that were planted (value, quality, persistent drift ->
momentum, short-term reversal) and must *reject* the ones that carry no
information (growth, size, most technicals).

Features that make the simulation realistic rather than toy-like:
  * market, sector and style factor structure with volatility regimes
  * IPOs during the sample and delistings (M&A premium or failure), with
    delisting returns, so survivorship bias can be tested
  * quarterly fundamentals published with realistic 10-Q / 10-K lags
  * size-dependent spreads, volume and idiosyncratic volatility
  * hard-to-borrow and non-shortable names
  * expected-return signal-to-noise in line with real equity anomalies
    (information coefficients of roughly 0.01 - 0.05)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SECTORS, DataConfig

# Ground truth: annualised expected-return loading per unit latent z-score.
TRUE_ALPHA = {"value": 0.020, "quality": 0.020, "drift": 0.120}


def _ar1(rng, T, N, half_life, init=None):
    phi = np.exp(np.log(0.5) / half_life)
    sd = np.sqrt(1 - phi**2)
    x = np.empty((T, N))
    x[0] = rng.standard_normal(N) if init is None else init
    shocks = rng.standard_normal((T, N)) * sd
    for t in range(1, T):
        x[t] = phi * x[t - 1] + shocks[t]
    return x


def generate_market(cfg: DataConfig = DataConfig()) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(cfg.seed)
    dates = pd.bdate_range(cfg.start, cfg.end)
    T, N = len(dates), cfg.n_stocks
    tickers = np.array([f"S{i:03d}" for i in range(N)])
    sector = rng.integers(0, len(SECTORS), N)

    # ---- listing / delisting calendar ------------------------------------
    list_idx = np.where(rng.random(N) < 0.85, 0, rng.integers(60, T - 600, N))
    will_delist = rng.random(N) < 0.12
    delist_idx = np.where(will_delist, rng.integers(0, T, N), T)
    delist_idx = np.where(will_delist, np.maximum(delist_idx, list_idx + 300), T)
    delist_idx = np.minimum(delist_idx, T)
    will_delist &= delist_idx < T - 5
    delist_idx = np.where(will_delist, delist_idx, T)
    delist_type = np.where(will_delist, np.where(rng.random(N) < 0.6, "merger", "failure"), "")
    delist_ret = np.where(delist_type == "merger", rng.uniform(0.15, 0.35, N),
                          np.where(delist_type == "failure", rng.uniform(-0.6, -0.3, N), 0.0))

    # ---- factor returns with volatility regimes ---------------------------
    regime = np.ones(T)
    for start in rng.choice(T - 120, 4, replace=False):
        regime[start:start + rng.integers(40, 120)] = 1.8
    mkt = rng.normal(0.07 / 252, 0.15 / np.sqrt(252), T) * regime
    sec_f = rng.normal(0, 0.07 / np.sqrt(252), (T, len(SECTORS))) * regime[:, None]
    style_f = rng.normal(0, 0.05 / np.sqrt(252), (T, 3)) * regime[:, None]

    beta = np.clip(1 + 0.3 * rng.standard_normal(N), 0.3, 2.0)
    style_x = rng.standard_normal((N, 3))
    log_shares = rng.normal(np.log(2e8), 1.0, N)
    p0 = np.exp(rng.normal(np.log(60), 0.7, N))
    mcap0 = np.exp(log_shares) * p0
    idio_vol = np.clip(0.22 - 0.03 * (np.log(mcap0) - np.log(1e10)), 0.10, 0.45)

    # ---- latent characteristics (ground truth) ----------------------------
    value = _ar1(rng, T, N, half_life=504)
    quality = _ar1(rng, T, N, half_life=756)
    growth = _ar1(rng, T, N, half_life=378)
    drift = _ar1(rng, T, N, half_life=378)
    noise_u = _ar1(rng, T, N, half_life=3) * 0.008          # transient -> reversal

    alpha = (TRUE_ALPHA["value"] * value + TRUE_ALPHA["quality"] * quality
             + TRUE_ALPHA["drift"] * drift) / 252
    eps = rng.standard_normal((T, N)) * (idio_vol / np.sqrt(252)) * np.sqrt(regime)[:, None]
    logret = (mkt[:, None] * beta + sec_f[:, sector] + style_f @ style_x.T + alpha + eps
              - 0.5 * (idio_vol**2 / 252))
    logret[1:] += noise_u[1:] - noise_u[:-1]
    logret[0] = 0.0

    logp = np.log(p0) + np.cumsum(logret, axis=0)
    price = np.exp(logp)
    alive = (np.arange(T)[:, None] >= list_idx) & (np.arange(T)[:, None] < delist_idx)
    # IPO names start at their own price level
    for i in np.where(list_idx > 0)[0]:
        price[:, i] *= p0[i] / price[list_idx[i], i]
    price = np.where(alive, price, np.nan)

    shares = np.exp(log_shares)
    turnover = np.clip(rng.lognormal(np.log(0.008), 0.35, N), 0.002, 0.04)
    vol_noise = rng.lognormal(0, 0.35, (T, N))
    abs_ret = np.abs(np.nan_to_num(np.diff(np.log(price), axis=0, prepend=np.nan)))
    volume = shares * turnover * vol_noise * (1 + 25 * abs_ret)
    volume = np.where(alive, np.round(volume), np.nan)

    prices = pd.DataFrame(price, index=dates, columns=tickers)
    vols = pd.DataFrame(volume, index=dates, columns=tickers)

    meta = pd.DataFrame({
        "ticker": tickers,
        "sector": np.array(SECTORS)[sector],
        "shares_out": shares.round(),
        "list_date": dates[np.minimum(list_idx, T - 1)],
        "delist_date": [dates[d] if d < T else pd.NaT for d in delist_idx],
        "delist_type": delist_type,
        "delist_return": delist_ret,
    })
    htb = rng.random(N)
    meta["borrow_fee"] = np.where(htb < 0.06, rng.uniform(0.03, 0.15, N), 0.0025)
    meta["shortable"] = htb >= 0.02

    fundamentals = _fundamentals(rng, dates, prices, value, quality, growth, tickers, list_idx, delist_idx)
    truth = {"value": value, "quality": quality, "growth": growth, "drift": drift}
    truth_df = {k: pd.DataFrame(v, index=dates, columns=tickers) for k, v in truth.items()}
    return {"prices": prices, "volume": vols, "meta": meta,
            "fundamentals": fundamentals, "truth": truth_df}


def _fundamentals(rng, dates, prices, value, quality, growth, tickers, list_idx, delist_idx):
    """Quarterly per-share fundamentals with SEC-style publication lags."""
    qends = pd.date_range(dates[0] - pd.offsets.QuarterEnd(4), dates[-1], freq="QE")
    rows = []
    pos = dates.searchsorted(qends)
    for j, tk in enumerate(tickers):
        sales_ps = None
        hist = []
        for k, qe in enumerate(qends):
            ti = min(max(pos[k], 0), len(dates) - 1)
            if ti < list_idx[j] - 63 or ti >= delist_idx[j]:
                continue
            px = prices.iloc[max(ti, list_idx[j]), j]
            if not np.isfinite(px):
                continue
            v, q, g = value[ti, j], quality[ti, j], growth[ti, j]
            bvps = px * 0.45 * np.exp(0.45 * v + 0.15 * rng.standard_normal())
            roe = 0.11 + 0.05 * q + 0.02 * rng.standard_normal()
            eps_q = roe * bvps / 4 * (1 + 0.15 * rng.standard_normal())
            if sales_ps is None or len(hist) < 4:
                sales_ps = px * 0.15 * np.exp(0.3 * rng.standard_normal())
            else:
                sales_ps = hist[-4]["sales_ps"] * (1 + 0.05 + 0.08 * g + 0.04 * rng.standard_normal())
            margin = np.clip(0.18 + 0.05 * q + 0.03 * rng.standard_normal(), -0.2, 0.6)
            assets = bvps * (1.8 + 0.4 * abs(rng.standard_normal()))
            cfo = eps_q * (1 + 0.25 * q) + 0.01 * assets * rng.standard_normal()
            rec = {
                "ticker": tk, "period_end": qe,
                "form": "10-K" if qe.month == 12 else "10-Q",
                "report_date": qe + pd.Timedelta(days=int(rng.integers(55, 80) if qe.month == 12
                                                          else rng.integers(25, 45))),
                "eps": eps_q, "bvps": bvps, "sales_ps": sales_ps,
                "ebitda_ps": sales_ps * margin, "gross_profit_ps": sales_ps * (0.35 + 0.08 * q),
                "cfo_ps": cfo, "capex_ps": sales_ps * 0.05, "assets_ps": assets,
                "net_debt_ps": bvps * (0.3 + 0.2 * rng.standard_normal()),
            }
            hist.append(rec)
            rows.append(rec)
    return pd.DataFrame(rows)
