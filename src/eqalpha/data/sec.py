"""Point-in-time fundamentals from SEC EDGAR XBRL "company facts".

Each US-GAAP fact in a 10-Q / 10-K carries its fiscal period (start, end) and the date the
filing was published (`filed`).  For every period we keep the value AS FIRST REPORTED (the
earliest filing), so later restatements never leak into the past, and the value becomes
usable only from its filing date.

Flow items (income and cash-flow statements) are reported both as 3-month figures and as
year-to-date (YTD) cumulatives; quarterly values are taken directly where reported and
otherwise derived by differencing consecutive YTD values (e.g. Q4 = FY - 9M YTD).
Balance-sheet items are point-in-time ("instant") values.

Per-share values use shares outstanding from the filing cover page, adjusted for later stock
splits, so they are on the same basis as Yahoo's split-adjusted close.

Download the raw files with `scripts/fetch_real_data.py` (SEC asks for a User-Agent with a
contact e-mail; set SEC_USER_AGENT).
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

FLOW = {
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "gross_profit": ["GrossProfit"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "operating_income": ["OperatingIncomeLoss"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
}
INSTANT = {
    "equity": ["StockholdersEquity",
               "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "assets": ["Assets"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "Cash"],
}
FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT"}


def _facts(gaap: dict, concepts: list[str]) -> pd.DataFrame:
    rows = []
    for pri, c in enumerate(concepts):
        if c not in gaap:
            continue
        for unit, vals in gaap[c]["units"].items():
            if not unit.startswith("USD"):
                continue
            for v in vals:
                if v.get("form") in FORMS:
                    rows.append({"start": v.get("start"), "end": v["end"], "val": v["val"],
                                 "filed": v["filed"], "form": v["form"], "pri": pri})
    if not rows:
        return pd.DataFrame(columns=["start", "end", "val", "filed", "form", "pri"])
    df = pd.DataFrame(rows)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    # first-reported value per period; earlier concept in the list wins ties
    df = df.sort_values(["filed", "pri"]).drop_duplicates(["start", "end"], keep="first")
    return df


def quarterly_flow(gaap: dict, concepts: list[str]) -> pd.DataFrame:
    """Quarterly values (end -> val, filed) from direct 3-month facts and YTD differences."""
    df = _facts(gaap, concepts)
    if df.empty:
        return pd.DataFrame(columns=["val", "filed"])
    df["days"] = (df["end"] - df["start"]).dt.days
    q = {}
    for r in df[(df["days"] >= 80) & (df["days"] <= 100)].itertuples():
        q[r.end] = (r.val, r.filed)
    for start, g in df[df["days"] >= 80].groupby("start"):
        g = g.sort_values("end")
        prev = None
        for r in g.itertuples():
            if prev is not None and r.end not in q and 80 <= (r.end - prev.end).days <= 100 \
                    and r.days - prev.days in range(80, 101):
                q[r.end] = (r.val - prev.val, max(r.filed, prev.filed))
            prev = r
    out = pd.DataFrame.from_dict(q, orient="index", columns=["val", "filed"]).sort_index()
    out.index.name = "end"
    return out


def instant(gaap: dict, concepts: list[str]) -> pd.DataFrame:
    df = _facts(gaap, concepts)
    if df.empty:
        return pd.DataFrame(columns=["val", "filed"])
    df = df.sort_values(["filed", "pri"]).drop_duplicates("end", keep="first")
    return df.set_index("end")[["val", "filed"]].sort_index()


def cover_shares(facts: dict) -> pd.Series:
    """Shares outstanding indexed by as-of date: the filing cover page (dei) where available,
    otherwise the weighted-average diluted share count from the income statement."""
    def collect(node):
        rows = [(pd.Timestamp(v["end"]), v["val"]) for v in node.get("units", {}).get("shares", [])]
        if not rows:
            return pd.Series(dtype=float)
        return pd.DataFrame(rows).groupby(0)[1].sum().sort_index()   # share classes -> total
    dei = collect(facts.get("dei", {}).get("EntityCommonStockSharesOutstanding", {}))
    wavg = collect(facts.get("us-gaap", {}).get("WeightedAverageNumberOfDilutedSharesOutstanding", {}))
    if dei.empty:
        return wavg
    if wavg.empty:
        return dei
    earlier = wavg[wavg.index < dei.index.min()]
    return pd.concat([earlier, dei]).sort_index()


def split_factor_after(splits: pd.Series, dates) -> np.ndarray:
    """Product of split ratios that happen strictly after each date."""
    splits = splits[splits > 0]
    out = np.ones(len(dates))
    for d, ratio in splits.items():
        out[np.asarray(dates) < np.datetime64(d)] *= ratio
    return out


def company_fundamentals(path: Path, ticker: str, splits: pd.Series) -> pd.DataFrame:
    facts = json.loads(gzip.decompress(Path(path).read_bytes()))["facts"]
    gaap = facts.get("us-gaap", {})
    flows = {k: quarterly_flow(gaap, v) for k, v in FLOW.items()}
    inst = {k: instant(gaap, v) for k, v in INSTANT.items()}
    ni = flows["net_income"]
    if ni.empty:
        return pd.DataFrame()
    shares = cover_shares(facts)
    if shares.empty:
        return pd.DataFrame()
    adj = pd.Series(shares.values * split_factor_after(splits, shares.index), index=shares.index)
    rows = []
    for end, (ni_v, filed) in ni.iterrows():
        sh = adj[adj.index <= filed + pd.Timedelta(days=5)]
        if sh.empty:
            continue
        n = sh.iloc[-1]

        def f(name, src=flows):
            d = src[name]
            return d.loc[end, "val"] if end in d.index else np.nan

        rev = f("revenue")
        gp = f("gross_profit")
        if np.isnan(gp) and not np.isnan(rev):
            gp = rev - f("cost_of_revenue")
        debt, cash = f("debt", inst), f("cash", inst)
        rows.append({
            "ticker": ticker, "period_end": end, "report_date": filed,
            "form": "10-Q/10-K",
            "eps": ni_v / n, "bvps": f("equity", inst) / n, "sales_ps": rev / n,
            "ebitda_ps": f("operating_income") / n,          # EBIT proxy (D&A not tagged uniformly)
            "gross_profit_ps": gp / n, "cfo_ps": f("cfo") / n, "capex_ps": f("capex") / n,
            "assets_ps": f("assets", inst) / n,
            "net_debt_ps": (np.nan_to_num(debt) - np.nan_to_num(cash)) / n,
            "shares_adj": n,
        })
    out = pd.DataFrame(rows)
    # keep one row per quarter end (fiscal quarters are ~91 days apart)
    return out.sort_values("period_end").drop_duplicates("period_end")


def load_sec_fundamentals(sec_dir: Path, tickers, splits: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for t in tickers:
        p = Path(sec_dir) / f"{t}.json.gz"
        if not p.exists():
            continue
        s = splits[t].dropna() if t in splits.columns else pd.Series(dtype=float)
        s = s[s != 0]
        df = company_fundamentals(p, t, s)
        if len(df):
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
