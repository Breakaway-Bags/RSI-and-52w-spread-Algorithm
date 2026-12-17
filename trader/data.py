"""Daily price data from yfinance, Alpaca or CSV files.

Every loader returns {symbol: DataFrame} with a date index (no time zone,
New York trading date) and columns Open, High, Low, Close, Volume, adjusted
for splits and dividends.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import requests

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
NY = "America/New_York"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert(NY).tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    df = df[[c for c in COLUMNS if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["Close"])
    return df[~df.index.duplicated(keep="last")].sort_index()


def load_csv(symbols: list[str], csv_dir: str) -> dict[str, pd.DataFrame]:
    out = {}
    for sym in symbols:
        path = Path(csv_dir) / f"{sym}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df.columns = [c.strip().title() for c in df.columns]
        df = df.set_index(pd.to_datetime(df["Date"]))
        out[sym] = _clean(df)
    return out


def load_yfinance(symbols: list[str], start, end=None) -> dict[str, pd.DataFrame]:
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover
        raise SystemExit("yfinance is not installed: pip install yfinance") from e
    out = {}
    for i in range(0, len(symbols), 100):  # download in batches of 100
        batch = symbols[i:i + 100]
        yf_names = {s.replace(".", "-"): s for s in batch}  # Yahoo writes BRK.B as BRK-B
        raw = yf.download(list(yf_names), start=str(start), end=None if end is None else str(end),
                          auto_adjust=True, group_by="ticker", progress=False, threads=True)
        for yf_sym, sym in yf_names.items():
            if isinstance(raw.columns, pd.MultiIndex):
                if yf_sym not in raw.columns.get_level_values(0):
                    continue
                df = raw[yf_sym]
            else:
                df = raw
            df = _clean(df.dropna(how="all"))
            if len(df):
                out[sym] = df
    return out


ALPACA_DATA_URL = "https://data.alpaca.markets/v2/stocks/bars"


def load_alpaca(symbols: list[str], start, end=None, feed: str = "iex",
                session: requests.Session | None = None) -> dict[str, pd.DataFrame]:
    key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY must be set for Alpaca data.")
    s = session or requests.Session()
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    bars: dict[str, list] = {}
    for i in range(0, len(symbols), 100):  # batches of 100 symbols per request
        params = {"symbols": ",".join(symbols[i:i + 100]), "timeframe": "1Day", "start": str(start),
                  "adjustment": "all", "feed": feed, "limit": 10000}
        if end is not None:
            params["end"] = str(end)
        while True:
            r = s.get(ALPACA_DATA_URL, headers=headers, params=params, timeout=60)
            if r.status_code >= 400:
                raise RuntimeError(f"Alpaca data error {r.status_code}: {r.text[:300]}")
            body = r.json()
            for sym, rows in (body.get("bars") or {}).items():
                bars.setdefault(sym, []).extend(rows)
            token = body.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
    out = {}
    for sym, rows in bars.items():
        df = pd.DataFrame(rows).rename(columns={"t": "Date", "o": "Open", "h": "High",
                                                "l": "Low", "c": "Close", "v": "Volume"})
        df = df.set_index(pd.to_datetime(df["Date"], utc=True))
        out[sym] = _clean(df)
    return out


def load_demo(symbols: list[str], start, end=None, seed: int = 7) -> dict[str, pd.DataFrame]:
    """Synthetic random-walk prices, for trying the tools without internet or keys."""
    import numpy as np

    idx = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end) if end else pd.Timestamp.today().normalize())
    out = {}
    for i, sym in enumerate(symbols):
        rng = np.random.default_rng(seed + i)
        close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, len(idx))))
        opn = close * np.exp(rng.normal(0, 0.004, len(idx)))
        wiggle = np.abs(rng.normal(0, 0.008, len(idx)))
        out[sym] = pd.DataFrame({
            "Open": opn, "High": np.maximum(opn, close) * (1 + wiggle),
            "Low": np.minimum(opn, close) * (1 - wiggle), "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, len(idx)),
        }, index=idx)
    return out


def load_prices(source: str, symbols: list[str], start, end=None, data_cfg: dict | None = None):
    data_cfg = data_cfg or {}
    symbols = list(dict.fromkeys(symbols))
    if source == "demo":
        return load_demo(symbols, start, end)
    if source == "yfinance":
        return load_yfinance(symbols, start, end)
    if source == "alpaca":
        return load_alpaca(symbols, start, end, feed=data_cfg.get("alpaca_feed", "iex"))
    if source == "csv":
        out = load_csv(symbols, data_cfg.get("csv_dir", "data"))
        if start is not None or end is not None:
            out = {k: v.loc[pd.Timestamp(start) if start else None:
                            pd.Timestamp(end) if end else None] for k, v in out.items()}
        return out
    raise ValueError(f"Unknown data source: {source!r} (use yfinance, alpaca or csv)")
