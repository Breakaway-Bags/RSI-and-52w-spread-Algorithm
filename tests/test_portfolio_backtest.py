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
    orders, _ = plan_orders(snap, {"A": Position(1, 100)}, 100_000, 2_550, RiskParams(max_positions=5),
                            blocked=frozenset({"C"}))
    assert [(o.symbol, o.qty) for o in orders] == [("B", 25)]


def test_daily_loss_guard_blocks_buys_but_not_sells():
    snap = {"A": row(100, "SELL", sell=1), "B": row(10, "BUY", buy=2)}
    orders, msgs = plan_orders(snap, {"A": Position(1, 100)}, 10_000, 10_000, RISK, day_return=-0.05)
    assert [o.side for o in orders] == ["sell"]
    assert "no new buys" in msgs[0]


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
    rp = RiskParams(position_size_pct=0.5, max_positions=1, stop_loss_pct=0, max_daily_loss_pct=1)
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
