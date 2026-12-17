"""Portfolio backtest that follows the same rules as live trading.

Each day, after the close: compute signals, then plan orders with
portfolio.plan_orders (same function the live trader uses). Orders fill at
the NEXT day's open, worsened by slippage, minus commission. Stops are checked
on the close and exit at the next open, as they would live.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import Costs, RiskParams, StrategyParams
from .portfolio import Position, plan_orders
from .strategy import generate_signals


@dataclass
class BacktestResult:
    equity: pd.Series
    trades: pd.DataFrame
    open_positions: dict
    metrics: dict


def compute_metrics(equity: pd.Series, trades: pd.DataFrame, invested: pd.Series) -> dict:
    eq = equity.dropna()
    if len(eq) < 2:
        return {}
    rets = eq.pct_change().dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    total = eq.iloc[-1] / eq.iloc[0] - 1
    std = rets.std()
    closed = trades if len(trades) else pd.DataFrame(columns=["pnl", "return", "days_held"])
    return {
        "start": eq.index[0].date(),
        "end": eq.index[-1].date(),
        "final_equity": float(eq.iloc[-1]),
        "total_return": float(total),
        "cagr": float((1 + total) ** (1 / years) - 1) if total > -1 else -1.0,
        "max_drawdown": float((eq / eq.cummax() - 1).min()),
        "sharpe": float(rets.mean() / std * math.sqrt(252)) if std > 0 else 0.0,
        "trades": int(len(closed)),
        "win_rate": float((closed["pnl"] > 0).mean()) if len(closed) else float("nan"),
        "avg_trade_return": float(closed["return"].mean()) if len(closed) else float("nan"),
        "avg_days_held": float(closed["days_held"].mean()) if len(closed) else float("nan"),
        "stop_loss_exits": int((closed.get("reason") == "stop_loss").sum()) if len(closed) else 0,
        "exposure": float((invested / equity).mean()),  # avg share of equity in stocks
    }


def run_backtest(
    data: dict[str, pd.DataFrame],
    sp: StrategyParams,
    rp: RiskParams,
    costs: Costs,
    starting_cash: float = 100_000.0,
    start=None,
    end=None,
    signals: dict[str, pd.DataFrame] | None = None,
) -> BacktestResult:
    sigs = signals or {s: generate_signals(df, sp) for s, df in data.items() if len(df)}
    if not sigs:
        raise ValueError("No price data to backtest.")
    rows = {s: df.to_dict("index") for s, df in sigs.items()}
    all_dates = sorted(set().union(*(df.index for df in sigs.values())))
    if start is None:  # skip the 52-week warm-up when no trading is possible
        ready = [df.index[df["Signal"] != "WAIT"] for df in sigs.values()]
        ready = [r[0] for r in ready if len(r)]
        start = min(ready) if ready else all_dates[0]
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else None
    dates = [d for d in all_dates if d >= start and (end is None or d <= end)]
    if not dates:
        raise ValueError("No trading days in the chosen period.")

    slip = costs.slippage_bps / 10_000
    comm = costs.commission_per_trade
    cash = float(starting_cash)
    positions: dict[str, Position] = {}
    pending = []
    last_close: dict[str, float] = {}
    trades, eq_rows, inv_rows = [], [], []
    prev_equity = None

    for d in dates:
        # 1. Fill yesterday's orders at today's open (sells first, freeing cash)
        carry = []
        for o in sorted(pending, key=lambda o: o.side != "sell"):
            bar = rows[o.symbol].get(d)
            if bar is None:
                carry.append(o)
                continue
            px = bar.get("Open")
            px = bar["Close"] if px is None or (isinstance(px, float) and math.isnan(px)) else px
            if o.side == "sell":
                pos = positions.pop(o.symbol, None)
                if pos is None:
                    continue
                fill = px * (1 - slip)
                proceeds = pos.qty * fill - comm
                cash += proceeds
                trades.append({
                    "symbol": o.symbol, "entry_date": pos.entry_date, "exit_date": d,
                    "qty": pos.qty, "entry_price": pos.entry_price, "exit_price": fill,
                    "pnl": proceeds - pos.cost, "return": proceeds / pos.cost - 1,
                    "days_held": (d - pos.entry_date).days, "reason": o.reason,
                })
            else:
                fill = px * (1 + slip)
                qty = min(o.qty, int(math.floor((cash - comm) / fill)))
                if qty < 1 or o.symbol in positions:
                    continue
                cost = qty * fill + comm
                cash -= cost
                positions[o.symbol] = Position(qty, fill, d, cost)
        pending = carry

        # 2. Mark to market at today's close
        snapshot = {}
        for s, r in rows.items():
            bar = r.get(d)
            if bar is not None:
                last_close[s] = bar["Close"]
                snapshot[s] = bar
        invested = sum(p.qty * last_close.get(s, p.entry_price) for s, p in positions.items())
        equity = cash + invested
        eq_rows.append((d, equity))
        inv_rows.append((d, invested))
        day_ret = equity / prev_equity - 1 if prev_equity else None
        prev_equity = equity

        # 3. Decide tomorrow's orders using today's close
        new_orders, _ = plan_orders(snapshot, positions, equity, cash, rp, day_ret,
                                    blocked=frozenset(o.symbol for o in pending))
        pending.extend(new_orders)

    equity_s = pd.Series(dict(eq_rows), name="equity")
    invested_s = pd.Series(dict(inv_rows), name="invested")
    trades_df = pd.DataFrame(trades)
    return BacktestResult(equity_s, trades_df, positions,
                          compute_metrics(equity_s, trades_df, invested_s))


def buy_and_hold(df: pd.DataFrame, start, end=None) -> float:
    c = df["Close"].loc[pd.Timestamp(start): pd.Timestamp(end) if end is not None else None]
    return float(c.iloc[-1] / c.iloc[0] - 1) if len(c) > 1 else float("nan")


DEFAULT_GRID = {
    "rsi_buy_1": [30, 35, 40],
    "rsi_sell_1": [60, 65, 70],
    "min_score": [1, 2],
}


def optimize(
    data: dict[str, pd.DataFrame],
    base: StrategyParams,
    rp: RiskParams,
    costs: Costs,
    starting_cash: float,
    split_date,
    grid: dict | None = None,
) -> pd.DataFrame:
    """Try every setting combination on the TRAIN period (before split_date),
    then report how each one did on the untouched TEST period (from split_date).
    Rank by train Sharpe: pick settings on train results only, then check that
    test results hold up. A big drop from train to test means over-fitting."""
    grid = grid or DEFAULT_GRID
    split = pd.Timestamp(split_date)
    keys = list(grid)
    results = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        kw = dict(zip(keys, combo))
        ms = kw.pop("min_score", None)
        if ms is not None:
            kw["min_buy_score"] = kw["min_sell_score"] = ms
        try:
            sp = replace(base, **kw)
        except ValueError:
            continue  # invalid threshold combination
        sigs = {s: generate_signals(df, sp) for s, df in data.items() if len(df)}
        train = run_backtest(data, sp, rp, costs, starting_cash, end=split - pd.Timedelta(days=1), signals=sigs)
        test = run_backtest(data, sp, rp, costs, starting_cash, start=split, signals=sigs)
        row = dict(zip(keys, combo))
        for tag, res in (("train", train), ("test", test)):
            m = res.metrics
            row[f"{tag}_return"] = m.get("total_return", np.nan)
            row[f"{tag}_cagr"] = m.get("cagr", np.nan)
            row[f"{tag}_sharpe"] = m.get("sharpe", np.nan)
            row[f"{tag}_max_dd"] = m.get("max_drawdown", np.nan)
            row[f"{tag}_trades"] = m.get("trades", 0)
        results.append(row)
    return pd.DataFrame(results).sort_values("train_sharpe", ascending=False).reset_index(drop=True)
