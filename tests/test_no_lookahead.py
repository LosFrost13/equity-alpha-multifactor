"""Look-ahead / leakage tests."""
import numpy as np
import pandas as pd

from eqalpha.data.pit import build_universe, daily_returns, forward_returns, market_cap, pit_fundamentals
from eqalpha.factors import compute_signals
from eqalpha.models import _purged_dates


def test_fundamentals_visible_only_after_report_date(small_raw):
    f = small_raw["fundamentals"]
    dates = small_raw["prices"].index
    pit = pit_fundamentals(f, dates, small_raw["prices"].columns)
    row = f[f["ticker"] == "S005"].sort_values("report_date").iloc[6]
    before = dates[dates < row["report_date"]][-1]
    after = dates[dates >= row["report_date"]][0]
    # the value of bvps published on report_date must not appear before it
    assert pit["bvps"].loc[before, "S005"] != row["bvps"]
    assert np.isclose(pit["bvps"].loc[after, "S005"], row["bvps"])


def test_signals_unchanged_when_future_data_is_scrambled(small_raw):
    p, v, meta = small_raw["prices"], small_raw["volume"], small_raw["meta"]
    cut = p.index[600]
    p2, v2 = p.copy(), v.copy()
    rng = np.random.default_rng(0)
    future = p2.index > cut
    p2.loc[future] = p2.loc[future] * rng.uniform(0.5, 1.5, p2.loc[future].shape)
    v2.loc[future] = v2.loc[future] * rng.uniform(0.5, 1.5, v2.loc[future].shape)
    sec = meta.set_index("ticker")["sector"]
    fund = pit_fundamentals(small_raw["fundamentals"], p.index, p.columns)

    def sigs(px, vol):
        r = daily_returns(px, meta)
        return compute_signals(px, vol, r, market_cap(px, meta, vol), sec, fund)

    a, b = sigs(p, v), sigs(p2, v2)
    for name in a:
        pd.testing.assert_series_equal(a[name].loc[cut], b[name].loc[cut], check_names=False)


def test_universe_uses_only_past_data(small_raw, small_cfg):
    p, v, meta = small_raw["prices"], small_raw["volume"], small_raw["meta"]
    u_full = build_universe(p, v, meta, small_cfg.data)
    d = u_full.index[30]
    u_trunc = build_universe(p.loc[:d], v.loc[:d], meta, small_cfg.data)
    assert (u_full.loc[d] == u_trunc.loc[d]).all()


def test_forward_returns_include_delisting_return(small_raw):
    p, meta = small_raw["prices"], small_raw["meta"]
    r = daily_returns(p, meta)
    dl = meta[meta["delist_date"].notna()].iloc[0]
    d = dl["delist_date"]
    t = p.index.get_loc(d)
    fwd = forward_returns(r, p, 5)
    start = p.index[t - 2]
    expected = (1 + r[dl["ticker"]].iloc[t - 1]) * (1 + dl["delist_return"]) - 1
    assert np.isclose(fwd.loc[start, dl["ticker"]], expected)


def test_purged_training_labels_end_before_test_block():
    days = pd.bdate_range("2018-01-01", "2020-12-31")
    month_ends = pd.DatetimeIndex(pd.Series(days).groupby(days.to_period("M")).max().values)
    start = pd.Timestamp("2020-01-01")
    kept = _purged_dates(month_ends[month_ends < start], days, start, horizon=21)
    for d in kept:
        assert days[days.get_loc(d) + 21] < start
    assert pd.Timestamp("2019-12-31") not in kept     # label would overlap 2020
