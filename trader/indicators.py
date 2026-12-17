"""Technical indicators: Wilder's RSI and position within the 52-week range."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi_value(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    return 100.0 - 100.0 / (1.0 + avg_gain / avg_loss)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI: seeded with a simple average of the first `period` moves,
    then smoothed. Matches the RSI shown by most charting platforms."""
    c = close.to_numpy(dtype=float)
    out = np.full(len(c), np.nan)
    if len(c) <= period:
        return pd.Series(out, index=close.index, name="RSI")
    d = np.diff(c)
    gains, losses = np.clip(d, 0, None), np.clip(-d, 0, None)
    avg_gain, avg_loss = gains[:period].mean(), losses[:period].mean()
    out[period] = _rsi_value(avg_gain, avg_loss)
    for i in range(period + 1, len(c)):
        avg_gain = (avg_gain * (period - 1) + gains[i - 1]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i - 1]) / period
        out[i] = _rsi_value(avg_gain, avg_loss)
    return pd.Series(out, index=close.index, name="RSI")


def range_position(df: pd.DataFrame, window: int = 252, source: str = "high_low") -> pd.DataFrame:
    """Where the close sits in the trailing range: 0 = 52-week low, 1 = 52-week high."""
    use_hl = source == "high_low" and "High" in df and "Low" in df
    high_src = df["High"] if use_hl else df["Close"]
    low_src = df["Low"] if use_hl else df["Close"]
    hi = high_src.rolling(window, min_periods=window).max()
    lo = low_src.rolling(window, min_periods=window).min()
    span = (hi - lo).replace(0, np.nan)
    pct = ((df["Close"] - lo) / span).clip(0, 1)
    return pd.DataFrame({"High52": hi, "Low52": lo, "RangePct": pct})
