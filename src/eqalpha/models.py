"""Expected-return forecasting with purged walk-forward validation.

Four models predict the next-21-day sector-relative return (rank-normalised):
  ew        equal-weight composite of signals that pass a training-period
            significance test (|t| > 2 and sign matches the hypothesis)
  ridge     L2-regularised linear model
  enet      Elastic Net (L1 + L2)
  lgbm      LightGBM gradient-boosted trees

Leakage controls
  * chronological splits only; models are refit once a year
  * purging: a training sample at date d is kept only if its label window
    (d, d+21 trading days] ends before the next block starts
  * hyper-parameters are chosen on the last 12 purged months of the
    training window, never on test data
  * the final test period (`holdout_start` onwards) is locked: no design
    decision in this repository was made by looking at it
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Ridge

from .config import ModelConfig
from .research import ic_series, ic_summary

MODELS = ["ew", "ridge", "enet", "lgbm"]


def make_panel(signals: dict, target: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    names = sorted(signals)
    uni = universe.reindex(index=target.index, columns=target.columns).fillna(False)
    frames = []
    for d in target.index:
        m = uni.loc[d].values.astype(bool)
        if m.sum() == 0:
            continue
        tk = target.columns[m]
        X = pd.DataFrame({n: signals[n].loc[d, tk].values for n in names}, index=tk)
        X["y_raw"] = target.loc[d, tk].values
        X["date"] = d
        frames.append(X)
    panel = pd.concat(frames)
    panel.index.name = "ticker"
    panel = panel.reset_index().set_index(["date", "ticker"])
    feats = panel[names].fillna(0.0)
    y = panel["y_raw"].groupby(level="date").rank(pct=True) - 0.5
    out = feats.assign(y=y, y_raw=panel["y_raw"])
    return out


def _purged_dates(dates: pd.DatetimeIndex, trading_days: pd.DatetimeIndex,
                  block_start: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Dates whose label window ends strictly before `block_start`."""
    pos = trading_days.searchsorted(dates)
    end_pos = np.minimum(pos + horizon, len(trading_days) - 1)
    label_end = trading_days[end_pos]
    ok = (label_end < block_start) & (pos + horizon < len(trading_days))
    return dates[ok]


def _cs_ic(pred: pd.Series, y: pd.Series) -> float:
    df = pd.DataFrame({"p": pred, "y": y}).dropna()
    ics = df.groupby(level="date").apply(lambda g: g["p"].rank().corr(g["y"].rank()))
    return float(ics.mean())


def _select_ew(train: pd.DataFrame, feats: list[str]) -> list[str]:
    rows = []
    for f in feats:
        ic = train.groupby(level="date").apply(lambda g: g[f].rank().corr(g["y"].rank()))
        s = ic_summary(ic)
        rows.append((f, s["ic_mean"], s["t_stat"]))
    keep = [f for f, m, t in rows if t > 2.0 and m > 0]
    if len(keep) < 3:
        keep = [f for f, m, t in sorted(rows, key=lambda r: -r[2])[:5] if m > 0]
    return keep


def _fit_predict(name, tr, va, te, feats):
    """Pick hyper-parameters on (tr -> va), refit on tr+va, predict te."""
    Xtr, ytr = tr[feats].values, tr["y"].values
    full = pd.concat([tr, va])
    info = {}
    if name == "ew":
        sel = _select_ew(full, feats)
        info["selected"] = sel
        return te[sel].mean(axis=1), info
    if name in ("ridge", "enet"):
        grid = [0.1, 1, 10, 100, 1000] if name == "ridge" else [1e-4, 3e-4, 1e-3, 3e-3]
        best, best_ic = grid[0], -np.inf
        for a in grid:
            m = Ridge(alpha=a) if name == "ridge" else ElasticNet(alpha=a, l1_ratio=0.5, max_iter=5000)
            m.fit(Xtr, ytr)
            ic = _cs_ic(pd.Series(m.predict(va[feats].values), index=va.index), va["y"])
            if ic > best_ic:
                best, best_ic = a, ic
        m = Ridge(alpha=best) if name == "ridge" else ElasticNet(alpha=best, l1_ratio=0.5, max_iter=5000)
        m.fit(full[feats].values, full["y"].values)
        info.update(alpha=best, val_ic=best_ic, coef=dict(zip(feats, m.coef_)))
        return pd.Series(m.predict(te[feats].values), index=te.index), info
    if name == "lgbm":
        import lightgbm as lgb
        params = dict(objective="regression", learning_rate=0.03, num_leaves=15,
                      min_child_samples=200, feature_fraction=0.7, bagging_fraction=0.8,
                      bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0)
        dtr = lgb.Dataset(Xtr, ytr)
        dva = lgb.Dataset(va[feats].values, va["y"].values)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            booster = lgb.train(params, dtr, num_boost_round=600, valid_sets=[dva],
                                callbacks=[lgb.early_stopping(50, verbose=False)])
        n_iter = max(booster.best_iteration or 50, 20)
        final = lgb.train(params, lgb.Dataset(full[feats].values, full["y"].values),
                          num_boost_round=n_iter)
        info.update(n_iter=n_iter,
                    importance=dict(zip(feats, final.feature_importance("gain"))))
        return pd.Series(final.predict(te[feats].values), index=te.index), info
    raise ValueError(name)


def walk_forward(panel: pd.DataFrame, trading_days: pd.DatetimeIndex,
                 cfg: ModelConfig = ModelConfig(), horizon: int = 21,
                 models=MODELS) -> tuple[dict, list]:
    """Return ({model: predictions DataFrame (dates x tickers)}, refit log)."""
    feats = [c for c in panel.columns if c not in ("y", "y_raw")]
    dates = panel.index.get_level_values("date").unique().sort_values()
    years = sorted({d.year for d in dates if d.year >= cfg.first_test_year})
    preds = {m: [] for m in models}
    log = []
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        test_dates = dates[(dates >= start) & (dates < pd.Timestamp(f"{y + 1}-01-01"))]
        avail = _purged_dates(dates[dates < start], trading_days, start, horizon)
        if len(avail) < cfg.min_train_months:
            continue
        va_dates = avail[-cfg.validation_months:]
        tr_dates = _purged_dates(avail[:-cfg.validation_months], trading_days, va_dates[0], horizon)
        tr = panel.loc[panel.index.get_level_values("date").isin(tr_dates)]
        va = panel.loc[panel.index.get_level_values("date").isin(va_dates)]
        te = panel.loc[panel.index.get_level_values("date").isin(test_dates)]
        for m in models:
            p, info = _fit_predict(m, tr, va, te, feats)
            preds[m].append(p)
            log.append({"model": m, "refit_year": y, "train_start": tr_dates[0],
                        "train_end": tr_dates[-1], "valid_end": va_dates[-1],
                        "n_train": len(tr), "n_valid": len(va), **{k: v for k, v in info.items()}})
    out = {}
    for m in models:
        s = pd.concat(preds[m])
        wide = s.unstack("ticker")
        wide = wide.sub(wide.mean(axis=1), axis=0).div(wide.std(axis=1), axis=0)
        out[m] = wide
    return out, log


def evaluate_predictions(preds: dict, fwd: pd.DataFrame, holdout_start: str) -> pd.DataFrame:
    rows = []
    for m, p in preds.items():
        ic = ic_series(p, fwd)
        for label, mask in [("development_oos", ic.index < holdout_start),
                            ("locked_holdout", ic.index >= holdout_start)]:
            s = ic_summary(ic[mask])
            rows.append({"model": m, "period": label, **s})
    return pd.DataFrame(rows)
