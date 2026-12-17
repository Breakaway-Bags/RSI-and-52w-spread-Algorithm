"""Scoring rules and BUY / SELL / HOLD signals.

RSI:    < rsi_buy_2 -> +2 Buy, < rsi_buy_1 -> +1 Buy,
        > rsi_sell_2 -> +2 Sell, > rsi_sell_1 -> +1 Sell   (tiers do not add up)
Range:  < range_buy -> +1 Buy, > range_sell -> +1 Sell   (52w low = 0, high = 1)
Decide: buy score >= min_buy_score -> BUY; sell score >= min_sell_score -> SELL;
        both -> the higher score wins, a tie is HOLD.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import StrategyParams
from .indicators import range_position, rsi


def score_rsi(values, p: StrategyParams) -> tuple[np.ndarray, np.ndarray]:
    r = np.asarray(values, dtype=float)
    buy = np.select([r < p.rsi_buy_2, r < p.rsi_buy_1], [2, 1], 0)
    sell = np.select([r > p.rsi_sell_2, r > p.rsi_sell_1], [2, 1], 0)
    return buy, sell  # NaN compares False everywhere, so it scores 0


def score_range(values, p: StrategyParams) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    return (x < p.range_buy).astype(int), (x > p.range_sell).astype(int)


def decide(buy, sell, p: StrategyParams) -> np.ndarray:
    buy, sell = np.asarray(buy), np.asarray(sell)
    b, s = buy >= p.min_buy_score, sell >= p.min_sell_score
    out = np.full(buy.shape, "HOLD", dtype=object)
    out[b & ~s] = "BUY"
    out[s & ~b] = "SELL"
    out[b & s & (buy > sell)] = "BUY"
    out[b & s & (sell > buy)] = "SELL"
    return out


def decide_one(buy: int, sell: int, p: StrategyParams) -> str:
    return str(decide(np.array([buy]), np.array([sell]), p)[0])


def generate_signals(df: pd.DataFrame, p: StrategyParams) -> pd.DataFrame:
    """Add RSI, 52-week range, scores and Signal columns to a price table.
    Uses only data up to each row's date, so there is no look-ahead."""
    out = df.copy()
    out["RSI"] = rsi(out["Close"], p.rsi_period)
    out = out.join(range_position(out, p.range_window, p.range_source))
    r, pct = out["RSI"].to_numpy(), out["RangePct"].to_numpy()
    rb, rs = score_rsi(r, p)
    gb, gs = score_range(pct, p)
    out["BuyScore"] = rb + gb
    out["SellScore"] = rs + gs
    ready = ~np.isnan(r) & ~np.isnan(pct)
    out["Signal"] = np.where(ready, decide(out["BuyScore"], out["SellScore"], p), "WAIT")
    return out
