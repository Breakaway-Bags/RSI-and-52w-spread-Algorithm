import numpy as np
import pandas as pd
import pytest

from trader.backtest import run_backtest
from trader.config import Costs, RiskParams, StrategyParams
from trader.portfolio import Position, plan_orders

RISK = RiskParams(position_size_pct=0.10, max_positions=2, stop_loss_pct=0.10, max_daily_loss_pct=0.03)


def row(close, signal, buy=0, sell=0, rsi_value=50.0):
    return {"Close": close, "Signal": signal, "BuyScore": buy, "SellScore": sell, "RSI": rsi_value}


def test_sell_on_signal_and_on_stop_loss():
    snap = {"A": row(100, "SELL", sell=1), "B": row(89, "HOLD"), "C": row(95, "HOLD")}
    pos = {"A": Position(10, 90), "B": Position(5, 100), "C": Position(3, 100)}
    orders, _ = plan_orders(snap, pos, 10_000, 0, RISK)
    got = {(o.symbol, o.side, o.qty, o.reason) for o in orders}
    assert got == {("A", "sell", 10, "signal"), ("B", "sell", 5, "stop_loss")}  # C is down 5% only


def test_buy_sizing_ranking_and_max_positions():
    snap = {
        "A": row(50, "BUY", buy=1, rsi_value=35),
        "B": row(20, "BUY", buy=3, rsi_value=20),
        "C": row(10, "BUY", buy=1, rsi_value=30),
    }
    orders, msgs = plan_orders(snap, {}, 100_000, 100_000, RISK)
    assert [o.symbol for o in orders] == ["B", "C"]       # best score, then lowest RSI; max 2
    assert [o.qty for o in orders] == [500, 1000]         # 10% of 100k = $10k each


def test_buy_limited_by_cash_and_skips_held_and_blocked():
    snap = {"A": row(100, "BUY", buy=1), "B": row(100, "BUY", buy=1), "C": row(100, "BUY", buy=2)}
    orders, _ = plan_orders(snap, {"A": Position(1, 100)}, 100_000, 2_550,
                            RiskParams(position_size_pct=0.10, max_positions=5), blocked=frozenset({"C"}))
    assert [(o.symbol, o.qty) for o in orders] == [("B", 25)]


def test_daily_loss_guard_blocks_buys_but_not_sells():
    snap = {"A": row(100, "SELL", sell=1), "B": row(10, "BUY", buy=2)}
    orders, msgs = plan_orders(snap, {"A": Position(1, 100)}, 10_000, 10_000, RISK, day_return=-0.05)
    assert [o.side for o in orders] == ["sell"]
    assert "no new positions" in msgs[0]


def test_selling_frees_a_slot():
    snap = {"A": row(100, "SELL", sell=1), "B": row(10, "BUY", buy=1)}
    pos = {"A": Position(1, 100), "X": Position(1, 100)}
    orders, _ = plan_orders(snap, pos, 10_000, 10_000, RISK)
    assert {o.symbol for o in orders} == {"A", "B"}


def _crash_then_recover():
    """Steady rise, sharp drop (forces a BUY), then a strong rally (forces a SELL)."""
    up = np.linspace(100, 150, 300)
    down = np.linspace(150, 100, 15)[1:]
    rally = np.linspace(100, 170, 40)[1:]
    close = np.concatenate([up, down, rally])
    idx = pd.bdate_range("2020-01-01", periods=len(close))
    opn = close * 1.002  # open differs from close so the fill price is checkable
    return pd.DataFrame({"Open": opn, "High": np.maximum(opn, close) * 1.001,
                         "Low": np.minimum(opn, close) * 0.999, "Close": close}, index=idx)


def test_backtest_fills_at_next_open_with_slippage_and_round_trip():
    df = _crash_then_recover()
    sp = StrategyParams()
    rp = RiskParams(position_size_pct=0.5, max_positions=1, stop_loss_pct=0, max_daily_loss_pct=1,
                    allow_short=False)
    costs = Costs(commission_per_trade=1.0, slippage_bps=10)
    res = run_backtest({"X": df}, sp, rp, costs, 10_000)
    from trader.strategy import generate_signals
    sig = generate_signals(df, sp)
    first_buy = sig.index[sig["Signal"] == "BUY"][0]
    t = res.trades.iloc[0]
    next_day = sig.index[sig.index.get_loc(first_buy) + 1]
    assert t["entry_date"] == next_day
    assert t["entry_price"] == pytest.approx(df.loc[next_day, "Open"] * 1.001)
    # exit = next open after the first SELL signal following entry
    first_sell = sig.index[(sig.index >= t["entry_date"]) & (sig["Signal"] == "SELL")][0]
    assert t["direction"] == "long"
    exit_day = sig.index[sig.index.get_loc(first_sell) + 1]
    assert t["exit_date"] == exit_day and t["reason"] == "signal"
    assert t["exit_price"] == pytest.approx(df.loc[exit_day, "Open"] * 0.999)
    expected_pnl = t["qty"] * t["exit_price"] - 1 - (t["qty"] * t["entry_price"] + 1)
    assert t["pnl"] == pytest.approx(expected_pnl)
    # cash + positions always add up; final equity reflects the round-trip P&L
    assert res.metrics["final_equity"] == pytest.approx(10_000 + res.trades["pnl"].sum()
                                                        + sum(p.qty * df["Close"].iloc[-1] - p.cost
                                                              for p in res.open_positions.values()))


def test_backtest_without_signals_keeps_cash():
    idx = pd.bdate_range("2020-01-01", periods=300)
    close = pd.Series(100 + np.sin(np.arange(300) / 3), index=idx)  # stays mid-range, RSI ~50
    df = pd.DataFrame({"Open": close, "High": close + 5, "Low": close - 5, "Close": close})
    res = run_backtest({"X": df}, StrategyParams(rsi_buy_1=30, rsi_buy_2=20, rsi_sell_1=70, rsi_sell_2=80),
                       RISK, Costs(), 5_000)
    assert res.metrics["trades"] == 0
    assert res.metrics["final_equity"] == pytest.approx(5_000)


def test_backtest_stop_loss_exits_next_open():
    df = _crash_then_recover()
    rp = RiskParams(position_size_pct=0.5, max_positions=1, stop_loss_pct=0.02, max_daily_loss_pct=1)
    res = run_backtest({"X": df}, StrategyParams(), rp, Costs(slippage_bps=0), 10_000)
    assert (res.trades["reason"] == "stop_loss").any()
    sl = res.trades[res.trades["reason"] == "stop_loss"].iloc[0]
    assert sl["exit_price"] == pytest.approx(df.loc[sl["exit_date"], "Open"])


# ---- Short selling, take-profit and no-leverage rules -----------------------
from trader.portfolio import CLOSE_LONG, CLOSE_SHORT, OPEN_LONG, OPEN_SHORT, Order  # noqa: E402

RR = RiskParams(position_size_pct=0.01, max_positions=100, stop_loss_pct=0.10, reward_risk_ratio=1.5)


def test_sell_signal_opens_short_when_flat_and_allowed():
    snap = {"A": row(100, "SELL", sell=2, rsi_value=80), "B": row(50, "SELL", sell=1, rsi_value=65)}
    orders, _ = plan_orders(snap, {}, 100_000, 100_000, RR)
    assert [(o.symbol, o.action, o.qty, o.side) for o in orders] == [
        ("A", OPEN_SHORT, 10, "sell"), ("B", OPEN_SHORT, 20, "sell")]  # 1% of 100k = $1,000


def test_no_short_when_disabled_or_not_shortable():
    snap = {"A": row(100, "SELL", sell=1)}
    off = RiskParams(position_size_pct=0.01, max_positions=100, allow_short=False)
    assert plan_orders(snap, {}, 100_000, 100_000, off)[0] == []
    orders, msgs = plan_orders(snap, {}, 100_000, 100_000, RR, shortable={"ZZZ"})
    assert orders == [] and "can't short" in msgs[0]


@pytest.mark.parametrize("entry,close,signal,expected", [
    (100, 90.0, "HOLD", "stop_loss"),     # long: down exactly 10%
    (100, 90.1, "HOLD", None),
    (100, 115.0, "HOLD", "take_profit"),  # long: up 1.5 x 10% = 15%
    (100, 114.0, "HOLD", None),
    (100, 105.0, "SELL", "signal"),
])
def test_long_exits(entry, close, signal, expected):
    orders, _ = plan_orders({"A": row(close, signal, sell=1)}, {"A": Position(5, entry)}, 1e5, 1e5, RR)
    got = orders[0].reason if orders and orders[0].action == CLOSE_LONG else None
    assert got == expected


@pytest.mark.parametrize("entry,close,signal,expected", [
    (100, 110.0, "HOLD", "stop_loss"),    # short: price up 10%
    (100, 85.0, "HOLD", "take_profit"),   # short: price down 15%
    (100, 86.0, "HOLD", None),
    (100, 95.0, "BUY", "signal"),
])
def test_short_exits(entry, close, signal, expected):
    orders, _ = plan_orders({"A": row(close, signal, buy=1)}, {"A": Position(-5, entry)}, 1e5, 1e5, RR)
    closing = [o for o in orders if o.symbol == "A"]
    assert (closing[0].reason if closing else None) == expected
    if closing:
        assert closing[0].action == CLOSE_SHORT and closing[0].side == "buy" and closing[0].qty == 5


def test_closed_symbol_is_not_reopened_the_same_day():
    # long hits SELL -> close it; don't also open a short in the same run
    orders, _ = plan_orders({"A": row(100, "SELL", sell=2)}, {"A": Position(5, 90)}, 1e5, 1e5, RR)
    assert [o.action for o in orders] == [CLOSE_LONG]


def test_longs_and_shorts_ranked_together_by_score():
    snap = {"L": row(10, "BUY", buy=2, rsi_value=30), "S": row(10, "SELL", sell=3, rsi_value=80),
            "M": row(10, "BUY", buy=1, rsi_value=35)}
    orders, msgs = plan_orders(snap, {}, 100_000, 100_000,
                               RiskParams(position_size_pct=0.01, max_positions=2))
    assert [o.symbol for o in orders] == ["S", "L"] and "max_positions" in msgs[0]


def test_leverage_settings_rejected():
    with pytest.raises(ValueError):
        RiskParams(position_size_pct=0.05, max_positions=100)


def _spike_then_fall():
    """Steady fall, sharp spike (forces a SELL -> short), then a slide (forces a BUY -> cover)."""
    down = np.linspace(150, 100, 300)
    up = np.linspace(100, 150, 15)[1:]
    slide = np.linspace(150, 90, 40)[1:]
    close = np.concatenate([down, up, slide])
    idx = pd.bdate_range("2020-01-01", periods=len(close))
    opn = close * 0.998
    return pd.DataFrame({"Open": opn, "High": np.maximum(opn, close) * 1.001,
                         "Low": np.minimum(opn, close) * 0.999, "Close": close}, index=idx)


def test_backtest_short_round_trip():
    df = _spike_then_fall()
    rp = RiskParams(position_size_pct=0.5, max_positions=1, stop_loss_pct=0, max_daily_loss_pct=1)
    res = run_backtest({"X": df}, StrategyParams(), rp, Costs(commission_per_trade=1, slippage_bps=10), 10_000)
    shorts = res.trades[res.trades["direction"] == "short"]
    assert len(shorts)
    t = shorts.iloc[0]
    assert t["entry_price"] == pytest.approx(df.loc[t["entry_date"], "Open"] * 0.999)  # sell: worse = lower
    assert t["exit_price"] == pytest.approx(df.loc[t["exit_date"], "Open"] * 1.001)    # buy back: higher
    received = t["qty"] * t["entry_price"] - 1
    paid = t["qty"] * t["exit_price"] + 1
    assert t["pnl"] == pytest.approx(received - paid)
    assert (t["pnl"] > 0) == (t["exit_price"] < t["entry_price"])


def test_borrow_fee_lowers_short_results():
    df = _spike_then_fall()
    rp = RiskParams(position_size_pct=0.5, max_positions=1, stop_loss_pct=0, max_daily_loss_pct=1)
    free = run_backtest({"X": df}, StrategyParams(), rp, Costs(), 10_000)
    fee = run_backtest({"X": df}, StrategyParams(), rp, Costs(short_borrow_fee_pct=0.5), 10_000)
    assert fee.metrics["final_equity"] < free.metrics["final_equity"]


def test_backtest_never_uses_leverage():
    rng = np.random.default_rng(5)
    idx = pd.bdate_range("2018-01-01", periods=700)
    data = {}
    for i in range(30):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.025, 700)))
        data[f"S{i}"] = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c}, index=idx)
    rp = RiskParams(position_size_pct=0.10, max_positions=10)
    res = run_backtest(data, StrategyParams(), rp, Costs(slippage_bps=0), 100_000)
    assert res.metrics["short_trades"] > 0 and res.metrics["long_trades"] > 0
    assert res.metrics["exposure"] <= 1.05  # gross positions stay at or under equity (small gap moves allowed)
