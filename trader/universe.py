"""The stock universe: S&P 500 + Nasdaq-100 members, saved to universe.csv.

Index members change several times a year, so `python main.py update-universe`
re-downloads both lists (a GitHub Actions workflow does it monthly).
Symbols use the broker's format with a dot, e.g. BRK.B.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

WIKI_SP500 = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
WIKI_NDX = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
WIKI_NDX_OLD = "https://en.wikipedia.org/wiki/Nasdaq-100"  # held the table until late 2026
SP500_CSV = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
HEADERS = {"User-Agent": "rsi52w-universe/1.0 (python-requests)"}


def _norm(sym) -> str:
    return str(sym).strip().upper().replace("-", ".").replace("/", ".")


def _find_table(tables: list[pd.DataFrame], symbol_cols, name_cols, min_rows, max_rows):
    for t in tables:
        cols = {str(c).strip(): c for c in t.columns}
        sym = next((cols[c] for c in symbol_cols if c in cols), None)
        name = next((cols[c] for c in name_cols if c in cols), None)
        if sym is not None and min_rows <= len(t) <= max_rows:
            return pd.DataFrame({"symbol": t[sym].map(_norm),
                                 "name": t[name].astype(str) if name is not None else ""})
    return None


def parse_sp500_html(html: str) -> pd.DataFrame | None:
    return _find_table(pd.read_html(io.StringIO(html)), ["Symbol", "Ticker"],
                       ["Security", "Company"], 450, 550)


def parse_ndx_html(html: str) -> pd.DataFrame | None:
    return _find_table(pd.read_html(io.StringIO(html)), ["Ticker", "Symbol"],
                       ["Company", "Security"], 95, 110)


def _get(url: str) -> str:
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text


def fetch_sp500() -> pd.DataFrame:
    try:
        df = parse_sp500_html(_get(WIKI_SP500))
        if df is not None:
            return df
    except Exception as e:  # fall back to the maintained CSV
        print(f"S&P 500 from Wikipedia failed ({e}); using the GitHub dataset instead.")
    raw = pd.read_csv(io.StringIO(_get(SP500_CSV)))
    return pd.DataFrame({"symbol": raw["Symbol"].map(_norm), "name": raw["Security"]})


def fetch_nasdaq100() -> pd.DataFrame:
    for url in (WIKI_NDX, WIKI_NDX_OLD):
        try:
            df = parse_ndx_html(_get(url))
        except requests.HTTPError:
            continue
        if df is not None:
            return df
    raise RuntimeError("Couldn't find the Nasdaq-100 member table on Wikipedia.")


FETCHERS = {"SP500": fetch_sp500, "NASDAQ100": fetch_nasdaq100}


def combine(lists: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: dict[str, dict] = {}
    for index_name, df in lists.items():
        for sym, name in zip(df["symbol"], df["name"]):
            r = rows.setdefault(sym, {"symbol": sym, "name": name, "indexes": []})
            r["indexes"].append(index_name)
    out = pd.DataFrame(rows.values()).sort_values("symbol")
    out["indexes"] = out["indexes"].map(";".join)
    return out.reset_index(drop=True)


def update_universe(path: str | Path = "universe.csv", indexes=("SP500", "NASDAQ100")) -> pd.DataFrame:
    lists = {name: FETCHERS[name]() for name in indexes}
    for name, df in lists.items():
        print(f"{name}: {len(df)} symbols")
    out = combine(lists)
    old = set(pd.read_csv(path)["symbol"]) if Path(path).exists() else set()
    new = set(out["symbol"])
    if old:
        added, removed = sorted(new - old), sorted(old - new)
        print(f"Added: {', '.join(added) or 'none'}   Removed: {', '.join(removed) or 'none'}")
    out.to_csv(path, index=False)
    print(f"Saved {len(out)} unique symbols to {path}")
    return out
