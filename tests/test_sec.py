"""SEC XBRL parsing: quarterly derivation, first-reported values, split adjustment."""
import gzip
import json

import numpy as np
import pandas as pd

from eqalpha.data.sec import company_fundamentals, quarterly_flow


def fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form}


GAAP = {"NetIncomeLoss": {"units": {"USD": [
    fact("2020-01-01", "2020-03-31", 10, "2020-05-01"),
    fact("2020-01-01", "2020-06-30", 25, "2020-08-01"),            # YTD 6M -> Q2 = 15
    fact("2020-04-01", "2020-06-30", 15, "2020-08-01"),
    fact("2020-01-01", "2020-09-30", 45, "2020-11-01"),            # YTD 9M -> Q3 = 20
    fact("2020-01-01", "2020-12-31", 70, "2021-02-15", "10-K"),    # FY -> Q4 = 25
    fact("2020-01-01", "2020-03-31", 99, "2021-05-01", "10-Q/A"),  # later restatement: ignored
]}}}


def test_quarterly_from_ytd_and_first_reported():
    q = quarterly_flow(GAAP, ["NetIncomeLoss"])
    assert list(q["val"]) == [10, 15, 20, 25]
    assert q.loc["2020-03-31", "filed"] == pd.Timestamp("2020-05-01")   # original, not the restatement
    assert q.loc["2020-12-31", "filed"] == pd.Timestamp("2021-02-15")


def test_per_share_values_are_split_adjusted(tmp_path):
    facts = {"us-gaap": GAAP, "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
        {"end": "2020-04-20", "val": 100, "filed": "2020-05-01", "form": "10-Q"}]}}}}
    p = tmp_path / "X.json.gz"
    p.write_bytes(gzip.compress(json.dumps({"facts": facts}).encode()))
    splits = pd.Series({pd.Timestamp("2022-01-10"): 4.0})              # 4:1 split after the filings
    df = company_fundamentals(p, "X", splits)
    first = df.iloc[0]
    assert first["shares_adj"] == 400                                   # 100 shares x 4
    assert np.isclose(first["eps"], 10 / 400)
    assert first["report_date"] == pd.Timestamp("2020-05-01")
