import numpy as np
import pandas as pd
import pytest

from trader.config import StrategyParams
from trader.indicators import range_position, rsi
from trader.strategy import decide_one, generate_signals, score_range, score_rsi

P = StrategyParams()


def test_rsi_rising_is_100_falling_is_0_and_warmup_is_nan():
    up = pd.Series(np.arange(1, 40, dtype=float))
    r = rsi(up, 14)
    assert r.iloc[:14].isna().all()
    assert (r.iloc[14:] == 100).all()
    assert (rsi(up[::-1].reset_index(drop=True), 14).iloc[14:] == 0).all()


def test_rsi_matches_hand_calculated_wilder():
    # 15 closes: 14 moves -> first RSI value is a plain average of gains/losses
    closes = pd.Series([10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 12], dtype=float)
    gains = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1]
    losses = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0]
    expected = 100 - 100 / (1 + (sum(gains) / 14) / (sum(losses) / 14))
    assert rsi(closes, 14).iloc[14] == pytest.approx(expected)


def test_rsi_stays_between_0_and_100():
    rng = np.random.default_rng(1)
    r = rsi(pd.Series(100 + rng.normal(0, 1, 500).cumsum()), 14).dropna()
    assert r.between(0, 100).all()


def test_range_position_low_is_0_high_is_1():
    close = pd.Series([5.0, 1.0, 9.0, 3.0])
    df = pd.DataFrame({"Close": close})
    pos = range_position(df, window=4, source="close")["RangePct"]
    assert pos.iloc[-1] == pytest.approx((3 - 1) / (9 - 1))
    df2 = pd.DataFrame({"Close": [2.0, 4.0, 6.0, 1.0]})
    assert range_position(df2, 4, "close")["RangePct"].iloc[-1] == 0
    df3 = pd.DataFrame({"Close": [2.0, 4.0, 6.0, 8.0]})
    assert range_position(df3, 4, "close")["RangePct"].iloc[-1] == 1


@pytest.mark.parametrize("value,expected", [
    (10, (2, 0)), (24.9, (2, 0)), (25, (1, 0)), (39.9, (1, 0)), (40, (0, 0)),
    (50, (0, 0)), (60, (0, 0)), (60.1, (0, 1)), (75, (0, 1)), (75.1, (0, 2)), (np.nan, (0, 0)),
])
def test_rsi_scores(value, expected):
    b, s = score_rsi([value], P)
    assert (int(b[0]), int(s[0])) == expected


@pytest.mark.parametrize("value,expected", [
    (0.0, (1, 0)), (0.249, (1, 0)), (0.25, (0, 0)), (0.5, (0, 0)), (0.75, (0, 0)), (0.76, (0, 1)), (1.0, (0, 1)),
])
def test_range_scores(value, expected):
    b, s = score_range([value], P)
    assert (int(b[0]), int(s[0])) == expected


@pytest.mark.parametrize("buy,sell,expected", [
    (0, 0, "HOLD"), (1, 0, "BUY"), (3, 0, "BUY"), (0, 1, "SELL"), (0, 2, "SELL"),
    (1, 1, "HOLD"), (2, 1, "BUY"), (1, 2, "SELL"),
])
def test_decide(buy, sell, expected):
    assert decide_one(buy, sell, P) == expected


def test_decide_with_higher_minimum_score():
    p = StrategyParams(min_buy_score=2, min_sell_score=2)
    assert decide_one(1, 0, p) == "HOLD"
    assert decide_one(2, 0, p) == "BUY"
    assert decide_one(2, 1, p) == "BUY"   # sell 1 is below its minimum, so no conflict


def test_bad_thresholds_rejected():
    with pytest.raises(ValueError):
        StrategyParams(rsi_buy_1=20, rsi_buy_2=25)
    with pytest.raises(ValueError):
        StrategyParams(range_buy=0.8, range_sell=0.7)


def test_signals_wait_during_warmup_then_have_no_lookahead():
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2020-01-01", periods=400)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400))), index=idx)
    df = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close})
    full = generate_signals(df, P)
    assert (full["Signal"].iloc[:251] == "WAIT").all()
    assert (full["Signal"].iloc[252:] != "WAIT").all()
    # Signals up to day 300 must not change when later data is removed
    cut = generate_signals(df.iloc[:300], P)
    pd.testing.assert_series_equal(full["Signal"].iloc[:300], cut["Signal"])
