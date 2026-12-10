"""Download the real dataset into data/real/ (prices from Yahoo Finance, fundamentals from SEC).

    SEC_USER_AGENT="Your Name your@email.com" python scripts/fetch_real_data.py

SEC's fair-access policy requires a User-Agent with a contact e-mail and <= 10 requests/s.
"""
import gzip
import json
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
TICKERS = pd.read_csv(ROOT / "src" / "eqalpha" / "data" / "us_large_caps.csv")["ticker"].tolist()
START, END = "2010-01-01", sys.argv[1] if len(sys.argv) > 1 else pd.Timestamp.today().strftime("%Y-%m-%d")


def main():
    (OUT / "sec").mkdir(parents=True, exist_ok=True)
    raw = yf.download(TICKERS, start=START, end=END, auto_adjust=False, actions=True,
                      progress=False, group_by="column", threads=True)
    with open(OUT / "prices.pkl", "wb") as fh:
        pickle.dump({k: raw[k] for k in ["Adj Close", "Close", "Volume", "Stock Splits", "Dividends"]}, fh)
    ua = {"User-Agent": os.environ.get("SEC_USER_AGENT", "research contact@example.com")}
    get = lambda url: urllib.request.urlopen(urllib.request.Request(url, headers=ua), timeout=60).read()
    cik = {v["ticker"].upper(): int(v["cik_str"]) for v in json.loads(get(
        "https://www.sec.gov/files/company_tickers.json")).values()}
    for t in TICKERS:
        c = cik.get(t.replace("-", ".")) or cik.get(t)
        if c is None:
            continue
        data = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json")
        (OUT / "sec" / f"{t}.json.gz").write_bytes(gzip.compress(data))
        time.sleep(0.15)


if __name__ == "__main__":
    main()
