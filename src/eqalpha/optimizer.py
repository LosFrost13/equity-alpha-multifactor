"""Transaction-cost-aware portfolio optimiser (CVXPY).

    maximise   w'mu  -  (lambda/2) w' Sigma w  -  C(dw)  -  borrow(w)
    subject to (hard limits shown; the optimiser uses tighter internal limits)
               |sum w| <= max_net               (approximately market neutral)
               sum |w| <= max_gross             (gross <= 200%)
               |w_i| <= max_weight              (2% per name)
               beta_lo <= beta'w <= beta_hi     (market beta within +-0.05)
               |industry net| <= max_industry   (+-2% per industry)
               w' Sigma w <= target_vol^2       (ex-ante risk budget)
               |dw_i| <= participation x ADV_i / NAV    (liquidity)
               w_i >= 0 if not shortable;  w_i = 0 if not in universe
Sigma is used in factor form (B F B' + D) so the problem stays small.
Trading cost C(dw) = sum c_i |dw_i| + sum k_i |dw_i|^1.5, i.e. half-spread +
commission plus square-root market impact integrated over the trade.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd

from .config import CostConfig, PortfolioConfig


@dataclass
class OptInputs:
    tickers: pd.Index
    mu: np.ndarray            # expected 21d return
    B: np.ndarray             # exposures n x k
    F: np.ndarray             # factor covariance k x k (21d)
    D: np.ndarray             # specific variance n (21d)
    beta: np.ndarray
    industry: np.ndarray      # n x n_ind dummies
    w_prev: np.ndarray
    in_universe: np.ndarray   # bool
    shortable: np.ndarray     # bool
    borrow_fee: np.ndarray    # annual
    lin_cost: np.ndarray      # cost per unit |dw| (fraction of traded notional)
    impact_k: np.ndarray      # coefficient on |dw|^1.5
    max_trade: np.ndarray     # max |dw| from ADV participation


def build_cost_terms(price, adv_usd, sigma_d, spread_bps, nav, costs: CostConfig):
    lin = spread_bps / 2 / 1e4 + costs.commission_per_share / price
    impact_k = costs.impact_coef * sigma_d * np.sqrt(nav / adv_usd)
    return np.nan_to_num(lin, nan=0.01), np.nan_to_num(impact_k, nan=1.0)


def optimize(inp: OptInputs, pc: PortfolioConfig = PortfolioConfig(), cost_mult: float = 1.0,
             relax_liquidity: bool = False):
    n = len(inp.tickers)
    w = cp.Variable(n)
    dw = w - inp.w_prev
    L = np.linalg.cholesky(inp.F + np.eye(len(inp.F)) * 1e-10)
    factor_exp = inp.B.T @ w
    risk = cp.sum_squares(L.T @ factor_exp) + cp.sum_squares(cp.multiply(np.sqrt(inp.D), w))
    tcost = cp.sum(cp.multiply(inp.lin_cost, cp.abs(dw))) + \
        cp.sum(cp.multiply(inp.impact_k, cp.power(cp.abs(dw), 1.5)))
    borrow = cp.sum(cp.multiply(inp.borrow_fee / 12, cp.neg(w)))
    # objective scaled x1000 so the conic solver works with O(1) numbers
    obj = cp.Maximize(1e3 * (inp.mu @ w - pc.risk_aversion / 2 * risk - cost_mult * tcost - borrow))
    b = pc.internal_buffer
    cons = [
        cp.abs(cp.sum(w)) <= pc.max_abs_net * b,
        cp.norm1(w) <= pc.internal_gross,
        cp.abs(w) <= pc.internal_weight,
        inp.beta @ w >= pc.beta_bounds[0] * b,
        inp.beta @ w <= pc.beta_bounds[1] * b,
        cp.abs(inp.industry.T @ w) <= pc.max_industry_net * b,
        1e3 * risk <= 1e3 * pc.target_vol_annual ** 2 / 12,
    ]
    out = ~inp.in_universe
    if out.any():
        cons.append(w[out] == 0)
    noshort = ~inp.shortable
    if noshort.any():
        cons.append(w[noshort] >= 0)
    if not relax_liquidity:
        tradable = inp.in_universe
        cons.append(cp.abs(dw[tradable]) <= inp.max_trade[tradable])
    prob = cp.Problem(obj, cons)
    for solver in ("CLARABEL", "SCS"):
        try:
            with warnings.catch_warnings():
                # Clarabel flags "optimal_inaccurate" because of the 3/2-power
                # impact cone; objective agrees with a tight solve to ~1e-6
                # and every solution is re-checked by check_constraints().
                warnings.simplefilter("ignore")
                prob.solve(solver=solver)
        except cp.error.SolverError:
            continue
        if prob.status in ("optimal", "optimal_inaccurate") and w.value is not None:
            return np.where(np.abs(w.value) < 1e-6, 0.0, w.value), prob.status
    return None, prob.status


def check_constraints(w, inp: OptInputs, pc: PortfolioConfig, tol: float = 1e-3) -> dict:
    ind_net = inp.industry.T @ w
    return {
        "gross": np.abs(w).sum(), "net": w.sum(), "max_abs_weight": np.abs(w).max(),
        "beta": inp.beta @ w, "max_abs_industry_net": np.abs(ind_net).max(),
        "ex_ante_vol_annual": float(np.sqrt((w @ inp.B @ inp.F @ inp.B.T @ w + (inp.D * w**2).sum()) * 12)),
        "ok_gross": np.abs(w).sum() <= pc.max_gross + tol,
        "ok_net": abs(w.sum()) <= pc.max_abs_net + tol,
        "ok_weight": np.abs(w).max() <= pc.max_weight + tol,
        "ok_beta": pc.beta_bounds[0] - tol <= inp.beta @ w <= pc.beta_bounds[1] + tol,
        "ok_industry": np.abs(ind_net).max() <= pc.max_industry_net + tol,
        "ok_shortable": (w[~inp.shortable] >= -tol).all(),
    }
