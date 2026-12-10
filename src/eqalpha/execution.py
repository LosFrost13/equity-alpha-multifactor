"""Order generation and transaction-cost model.

    order shares  dQ = target shares - current shares
    commission    = |dQ| x commission_per_share
    spread cost   = |dQ| x price x half-spread
    market impact = eta x sigma_daily x sqrt(|dQ| / ADV_shares) x |dQ| x price
Borrow fees and cash financing are accrued daily in the backtester.
Synthetic prices are total-return series, so no dividends are owed on
shorts; with real data use dividend-adjusted prices (Yahoo `auto_adjust`).
"""
from __future__ import annotations

import numpy as np

from .config import CostConfig


def target_shares(weights: np.ndarray, nav: float, price: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(np.isfinite(price) & (price > 0), weights * nav / price, 0.0)
    return np.round(s)


def trade_costs(q: np.ndarray, price: np.ndarray, adv_shares: np.ndarray, sigma_d: np.ndarray,
                spread_bps: np.ndarray, costs: CostConfig, mult: float = 1.0):
    """Return (commission, spread, impact) arrays in dollars, all >= 0."""
    aq = np.abs(q)
    notional = aq * price
    commission = aq * costs.commission_per_share
    spread = notional * np.nan_to_num(spread_bps, nan=20.0) / 2 / 1e4
    part = np.where(adv_shares > 0, aq / adv_shares, 1.0)
    impact = costs.impact_coef * np.nan_to_num(sigma_d, nan=0.03) * np.sqrt(part) * notional
    return commission * mult, spread * mult, impact * mult


def schedule(orders: np.ndarray, mode: str, days: int) -> list[np.ndarray]:
    """Split parent orders into daily child orders.

    immediate      -> everything on the first execution day
    participation  -> equal slices over `days` days (VWAP-like schedule)
    """
    if mode == "immediate":
        return [orders]
    if mode == "participation":
        base = np.trunc(orders / days)
        slices = [base.copy() for _ in range(days)]
        slices[-1] = orders - base * (days - 1)
        return slices
    raise ValueError(mode)
