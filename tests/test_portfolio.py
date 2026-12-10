"""Optimiser constraints, execution costs, ledger reconciliation, attribution."""
import numpy as np
import pandas as pd
import pytest

from eqalpha.attribution import pnl_attribution
from eqalpha.backtest import Backtester
from eqalpha.config import CostConfig, PortfolioConfig
from eqalpha.execution import schedule, trade_costs
from eqalpha.optimizer import OptInputs, check_constraints, optimize


def _random_problem(n=80, k=6, seed=0):
    rng = np.random.default_rng(seed)
    B = rng.standard_normal((n, k))
    A = rng.standard_normal((k, k)) * 0.02
    ind = np.zeros((n, 4))
    ind[np.arange(n), rng.integers(0, 4, n)] = 1
    shortable = rng.random(n) > 0.1
    return OptInputs(tickers=pd.Index([f"T{i}" for i in range(n)]), mu=rng.normal(0, 0.01, n),
                     B=B, F=A @ A.T + np.eye(k) * 1e-4, D=np.full(n, 0.004),
                     beta=rng.uniform(0.5, 1.5, n), industry=ind, w_prev=np.zeros(n),
                     in_universe=rng.random(n) > 0.05, shortable=shortable,
                     borrow_fee=np.full(n, 0.0025), lin_cost=np.full(n, 5e-4),
                     impact_k=np.full(n, 0.01), max_trade=np.full(n, 0.05))


def test_optimizer_respects_every_constraint():
    pc = PortfolioConfig()
    inp = _random_problem()
    w, status = optimize(inp, pc)
    assert w is not None, status
    c = check_constraints(w, inp, pc, tol=1e-4)
    assert all(c[k] for k in c if k.startswith("ok_"))
    assert np.allclose(w[~inp.in_universe], 0, atol=1e-6)
    assert c["ex_ante_vol_annual"] <= pc.target_vol_annual + 1e-3


def test_costs_are_positive_and_concave_in_size():
    cc = CostConfig()
    q = np.array([1_000.0, 10_000.0, -10_000.0])
    c, s, i = trade_costs(q, np.full(3, 50.0), np.full(3, 1e6), np.full(3, 0.02), np.full(3, 10.0), cc)
    assert (c >= 0).all() and (s >= 0).all() and (i >= 0).all()
    assert np.isclose(i[1], i[2])                                   # symmetric buy/sell
    per_share = i / np.abs(q)
    assert per_share[1] > per_share[0]                              # bigger trades cost more per share


@pytest.mark.parametrize("mode", ["immediate", "participation"])
def test_schedule_preserves_parent_quantity(mode):
    orders = np.array([1003.0, -57.0, 0.0, 12.0])
    slices = schedule(orders, mode, 5)
    assert np.allclose(sum(slices), orders)


@pytest.fixture(scope="module")
def run(small_ds, small_rm, small_cfg):
    bt = Backtester(small_ds, small_rm, small_cfg)
    scores = small_ds.signals["earnings_yield"]
    start = small_ds.rebal_dates[14]
    res = bt.run(bt.optimized_target(scores), start, name="test")
    return bt, res


def test_ledger_reconciles_independently(run, small_ds, small_cfg):
    from eqalpha.reconcile import reconcile
    _, res = run
    rec = reconcile(res, small_ds, small_cfg)
    assert rec["passed"], rec
    assert rec["n_trades"] > 0


def test_attribution_sums_to_nav_change(run, small_ds, small_rm):
    _, res = run
    att = pnl_attribution(res, small_ds, small_rm)
    assert att["unexplained"].abs().max() < 1e-4


def test_executed_book_within_hard_limits(run, small_ds, small_cfg):
    from eqalpha.reconcile import constraint_audit
    bt, res = run
    audit = constraint_audit(res, small_ds, bt, small_cfg)
    explained = audit["note"] != ""
    assert audit.loc[~explained, "ok"].all(), audit[~audit["ok"]]


def test_no_trading_after_delisting(run, small_ds):
    _, res = run
    meta = small_ds.meta.set_index("ticker")
    tr = res.trades[res.trades["kind"] == "trade"]
    dl = meta["delist_date"].reindex(tr["ticker"]).values
    assert not (pd.to_datetime(tr["date"]).values >= dl).any()
