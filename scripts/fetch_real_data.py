"""Download the real dataset into data/real/.

    SEC_USER_AGENT="Your Name your@email.com" python scripts/fetch_real_data.py [END_DATE]

  * prices: Yahoo Finance, 10 years of daily data (Dec 2016 onwards);
  * fundamentals: SEC EDGAR XBRL company facts (one JSON per company);
  * macro: FRED series (3-month T-bill, 10y-2y curve slope, Baa credit spread, VIX).

The universe file (src/eqalpha/data/us_large_caps.csv) holds the ~600 largest US-listed
companies that file 10-K/10-Q with the SEC (foreign filers, SPACs and funds excluded), with
their CIK and SIC code; sectors are mapped from SIC codes.
SEC's fair-access policy requires a User-Agent with a contact e-mail and <= 10 requests/s.
"""
import gzip
import io
import os
import pickle
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "real"
UNIVERSE = pd.read_csv(ROOT / "src" / "eqalpha" / "data" / "us_large_caps.csv")
START = "2016-12-01"
END = sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.today().strftime("%Y-%m-%d")
FRED = ["DTB3", "T10Y2Y", "BAA10Y", "VIXCLS"]


def get(url, headers=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=60).read()


def main():
    (OUT / "sec").mkdir(parents=True, exist_ok=True)
    raw = yf.download(UNIVERSE["ticker"].tolist(), start=START, end=END, auto_adjust=False,
                      actions=True, progress=False, group_by="column", threads=True)
    with open(OUT / "prices.pkl", "wb") as fh:
        pickle.dump({k: raw[k] for k in ["Adj Close", "Close", "Volume", "Stock Splits", "Dividends"]}, fh)

    ua = {"User-Agent": os.environ.get("SEC_USER_AGENT", "research contact@example.com")}
    for t, cik in zip(UNIVERSE["ticker"], UNIVERSE["cik"]):
        f = OUT / "sec" / f"{t}.json.gz"
        if not f.exists():
            f.write_bytes(gzip.compress(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json", ua)))
            time.sleep(0.12)

    macro = pd.concat([pd.read_csv(io.BytesIO(get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}")),
                                   index_col=0, parse_dates=True, na_values=".").iloc[:, 0].rename(s)
                       for s in FRED], axis=1)
    macro.loc["2015-01-01":END].to_csv(OUT / "fred.csv")


if __name__ == "__main__":
    main()
