#!/usr/bin/env python3
"""
RSI + 52-Week Range trading algorithm.

Scoring rules
-------------
1) Relative Strength Index (14-day, Wilder smoothing)
     RSI < 25  -> +2 Buy        (RSI < 40 -> +1 Buy)
     RSI > 75  -> +2 Sell       (RSI > 60 -> +1 Sell)
   Tiers are not cumulative: RSI of 20 scores +2 Buy, not +3.

2) 52-week range position   (52w low = 0%, 52w high = 100%)
     position < 25%  -> +1 Buy
     position > 75%  -> +1 Sell

Decision
--------
     Buy  score >= 1 -> BUY
     Sell score >= 1 -> SELL
   If both scores are >= 1 on the same day (e.g. RSI 35 while price sits at
   80% of the range), the larger score wins; a tie is HOLD.

Usage
-----
   python rsi_range_strategy.py prices.csv            # signals + backtest from CSV
   python rsi_range_strategy.py AAPL                  # download with yfinance (if installed)
   python rsi_range_strategy.py --demo                # run on synthetic data

The CSV needs a Date column and a Close column; High/Low columns are used for
the 52-week range when present.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

# ---- Parameters -----------------------------------------------------------
RSI_PERIOD = 14
WEEKS_52 = 252            # trading days in 52 weeks

RSI_BUY_1, RSI_BUY_2 = 40, 25
RSI_SELL_1, RSI_SELL_2 = 60, 75
RANGE_BUY, RANGE_SELL = 0.25, 0.75


# ---- Indicators -----------------------------------------------------------
def rsi(close: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's Relative Strength Index."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    return out.where(avg_loss != 0, 100.0).where(avg_gain.notna())


def range_position_52w(df: pd.DataFrame, window: int = WEEKS_52) -> pd.DataFrame:
    """Where today's close sits in the 52-week range (0 = low, 1 = high)."""
    high_src = df["High"] if "High" in df else df["Close"]
    low_src = df["Low"] if "Low" in df else df["Close"]
    hi = high_src.rolling(window, min_periods=window).max()
    lo = low_src.rolling(window, min_periods=window).min()
    span = (hi - lo).replace(0, np.nan)
    return pd.DataFrame({"High52": hi, "Low52": lo, "RangePct": (df["Close"] - lo) / span})


# ---- Scoring --------------------------------------------------------------
def score_rsi(value: float) -> tuple[int, int]:
    """Return (buy_points, sell_points) for an RSI reading."""
    if np.isnan(value):
        return 0, 0
    if value < RSI_BUY_2:
        return 2, 0
    if value < RSI_BUY_1:
        return 1, 0
    if value > RSI_SELL_2:
        return 0, 2
    if value > RSI_SELL_1:
        return 0, 1
    return 0, 0


def score_range(pct: float) -> tuple[int, int]:
    """Return (buy_points, sell_points) for a 52-week range position."""
    if np.isnan(pct):
        return 0, 0
    if pct < RANGE_BUY:
        return 1, 0
    if pct > RANGE_SELL:
        return 0, 1
    return 0, 0


def decide(buy: int, sell: int) -> str:
    if buy >= 1 and sell >= 1:
        return "BUY" if buy > sell else "SELL" if sell > buy else "HOLD"
    if buy >= 1:
        return "BUY"
    if sell >= 1:
        return "SELL"
    return "HOLD"


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["RSI"] = rsi(out["Close"])
    out = out.join(range_position_52w(out))

    rsi_pts = out["RSI"].apply(score_rsi)
    rng_pts = out["RangePct"].apply(score_range)
    out["BuyScore"] = [a[0] + b[0] for a, b in zip(rsi_pts, rng_pts)]
    out["SellScore"] = [a[1] + b[1] for a, b in zip(rsi_pts, rng_pts)]

    ready = out["RSI"].notna() & out["RangePct"].notna()
    out["Signal"] = [
        decide(b, s) if ok else "WAIT"
        for b, s, ok in zip(out["BuyScore"], out["SellScore"], ready)
    ]
    return out


# ---- Backtest -------------------------------------------------------------
def backtest(sig: pd.DataFrame, cash: float = 10_000.0) -> dict:
    """Long-only: go all-in on BUY when flat, exit fully on SELL.
    Trades execute at the next day's close to avoid look-ahead bias."""
    shares, start_cash, trades = 0.0, cash, []
    signals = sig["Signal"].shift(1)          # act the day after the signal
    for date, price, s in zip(sig.index, sig["Close"], signals):
        if s == "BUY" and shares == 0:
            shares, cash = cash / price, 0.0
            trades.append((date, "BUY", price))
        elif s == "SELL" and shares > 0:
            cash, shares = shares * price, 0.0
            trades.append((date, "SELL", price))

    final = cash + shares * sig["Close"].iloc[-1]
    ready = sig[sig["Signal"] != "WAIT"]
    bh = ready["Close"].iloc[-1] / ready["Close"].iloc[0] - 1 if len(ready) else np.nan
    return {
        "start_value": start_cash,
        "final_value": final,
        "strategy_return": final / start_cash - 1,
        "buy_and_hold_return": bh,
        "trades": trades,
    }


# ---- Data loading ---------------------------------------------------------
def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().title() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()


def load_ticker(ticker: str, years: int = 3) -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("yfinance not installed: run `pip install yfinance`, or pass a CSV file.")
    df = yf.download(ticker, period=f"{years}y", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["High", "Low", "Close"]].dropna()


def demo_data(days: int = 1000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, days)))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=days)
    noise = np.abs(rng.normal(0, 0.008, days))
    return pd.DataFrame({"High": close * (1 + noise), "Low": close * (1 - noise), "Close": close}, index=idx)


# ---- CLI ------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="RSI + 52-week range trading signals")
    p.add_argument("source", nargs="?", help="CSV file path or ticker symbol")
    p.add_argument("--demo", action="store_true", help="use synthetic price data")
    p.add_argument("--cash", type=float, default=10_000.0)
    p.add_argument("--save", help="write the full signal table to this CSV")
    a = p.parse_args()

    if a.demo or not a.source:
        df, name = demo_data(), "DEMO (synthetic)"
    elif a.source.lower().endswith(".csv"):
        df, name = load_csv(a.source), a.source
    else:
        df, name = load_ticker(a.source), a.source.upper()

    if len(df) <= WEEKS_52:
        sys.exit(f"Need more than {WEEKS_52} days of data; got {len(df)}.")

    sig = generate_signals(df)
    last = sig.iloc[-1]
    print(f"\n=== {name} — latest reading ({sig.index[-1].date()}) ===")
    print(f"Close         : {last.Close:,.2f}")
    print(f"RSI(14)       : {last.RSI:.1f}")
    print(f"52w Low/High  : {last.Low52:,.2f} / {last.High52:,.2f}")
    print(f"Range position: {last.RangePct:.0%}")
    print(f"Buy score     : {last.BuyScore}   Sell score: {last.SellScore}")
    print(f"SIGNAL        : {last.Signal}")

    res = backtest(sig, a.cash)
    print("\n=== Backtest (long-only, next-day execution) ===")
    print(f"Trades        : {len(res['trades'])}")
    for d, side, px in res["trades"][-10:]:
        print(f"  {d.date()}  {side:<4} @ {px:,.2f}")
    print(f"Final value   : {res['final_value']:,.2f}  (from {res['start_value']:,.2f})")
    print(f"Strategy      : {res['strategy_return']:+.1%}")
    print(f"Buy & hold    : {res['buy_and_hold_return']:+.1%}")

    if a.save:
        sig.to_csv(a.save)
        print(f"\nSignal table saved to {a.save}")


if __name__ == "__main__":
    main()
