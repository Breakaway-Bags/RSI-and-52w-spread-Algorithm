#!/usr/bin/env python3
"""RSI + 52-week spread trading system — command line.

  python main.py update-universe                 refresh universe.csv (S&P 500 + Nasdaq-100)
  python main.py signals                         today's signals for the watchlist
  python main.py backtest [--start] [--end]      test the rules on history
  python main.py optimize --split 2022-01-01     tune on data before the split, check after
  python main.py trade --mode dry_run|paper|live the daily trading run

Add --source demo|yfinance|alpaca|csv to override where prices come from.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta

import pandas as pd

from trader.backtest import buy_and_hold, optimize, run_backtest
from trader.config import load_config, load_dotenv
from trader.data import load_prices
from trader.live import MODES, run_trading
from trader.strategy import generate_signals


def _rate(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:.0%}"


def _pct(x):
    return "n/a" if x is None or pd.isna(x) else f"{x:+.1%}"


def cmd_signals(cfg, args):
    source = args.source or cfg.data["live_source"]
    prices = load_prices(source, cfg.watchlist, date.today() - timedelta(days=730), data_cfg=cfg.data)
    rows, missing = [], []
    for sym in cfg.watchlist:
        if sym not in prices:
            missing.append(sym)
            continue
        r = generate_signals(prices[sym], cfg.strategy).iloc[-1]
        rows.append({"Symbol": sym, "Date": r.name.date(), "Close": round(r.Close, 2),
                     "RSI": round(r.RSI, 1), "Range%": f"{r.RangePct:.0%}",
                     "Buy": r.BuyScore, "Sell": r.SellScore, "Signal": r.Signal})
    df = pd.DataFrame(rows)
    print(f"{len(df)} symbols: " + ", ".join(f"{k} {v}" for k, v in df["Signal"].value_counts().items()))
    shown = df if args.all else df[df["Signal"].isin(["BUY", "SELL"])]
    strength = shown[["Buy", "Sell"]].max(axis=1)
    extreme = (shown["RSI"] - 50).abs()
    shown = shown.assign(_s=-strength, _e=-extreme).sort_values(["Signal", "_s", "_e"])
    print(shown.drop(columns=["_s", "_e"]).to_string(index=False))
    if missing:
        print(f"No data for {len(missing)}: {', '.join(missing)}")


def _load_history(cfg, args, extra=()):
    source = args.source or cfg.data["backtest_source"]
    syms = list(cfg.watchlist) + [s for s in extra if s]
    return load_prices(source, syms, cfg.data["history_start"], data_cfg=cfg.data)


def cmd_backtest(cfg, args):
    prices = _load_history(cfg, args, [cfg.benchmark])
    bench = prices.pop(cfg.benchmark, None) if cfg.benchmark and cfg.benchmark not in cfg.watchlist else None
    data = {s: prices[s] for s in cfg.watchlist if s in prices}
    res = run_backtest(data, cfg.strategy, cfg.risk, cfg.costs, cfg.starting_cash, args.start, args.end)
    m = res.metrics
    print(f"\n=== Backtest {m['start']} -> {m['end']}  ({len(data)} symbols) ===")
    print(f"Final equity    : ${m['final_equity']:,.0f}  (from ${cfg.starting_cash:,.0f})")
    print(f"Total return    : {_pct(m['total_return'])}   CAGR: {_pct(m['cagr'])}")
    print(f"Max drawdown    : {_pct(m['max_drawdown'])}   Sharpe: {m['sharpe']:.2f}")
    print(f"Trades          : {m['trades']}   Win rate: {m['win_rate']:.0%}   "
          f"Avg trade: {_pct(m['avg_trade_return'])}   Avg days held: {m['avg_days_held']:.0f}")
    print(f"  Long          : {m['long_trades']} trades, win rate {_rate(m['long_win_rate'])}")
    print(f"  Short         : {m['short_trades']} trades, win rate {_rate(m['short_win_rate'])}")
    print(f"Exits           : {m['stop_loss_exits']} stop-loss, {m['take_profit_exits']} take-profit, "
          f"{m['trades'] - m['stop_loss_exits'] - m['take_profit_exits']} signal")
    print(f"Avg % invested  : {m['exposure']:.0%} (longs + shorts)")
    ew = [buy_and_hold(df, m["start"], m["end"]) for df in data.values()]
    print(f"Buy & hold, equal weight watchlist: {_pct(sum(ew) / len(ew))}")
    if bench is not None:
        print(f"Buy & hold {cfg.benchmark}: {_pct(buy_and_hold(bench, m['start'], m['end']))}")
    if args.save_trades and len(res.trades):
        res.trades.to_csv(args.save_trades, index=False)
        print(f"Trades saved to {args.save_trades}")
    if res.open_positions:
        longs = sum(1 for p in res.open_positions.values() if not p.is_short)
        print(f"Still open at end: {longs} long, {len(res.open_positions) - longs} short")


def cmd_optimize(cfg, args):
    prices = _load_history(cfg, args)
    data = {s: prices[s] for s in cfg.watchlist if s in prices}
    table = optimize(data, cfg.strategy, cfg.risk, cfg.costs, cfg.starting_cash, args.split)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        fmt = table.copy()
        for c in fmt.columns:
            if c == "stop_loss_pct":
                fmt[c] = fmt[c].map(lambda v: f"{v:.0%}")
            elif c.endswith(("_return", "_cagr", "_max_dd")):
                fmt[c] = fmt[c].map(_pct)
            elif c.endswith("_sharpe"):
                fmt[c] = fmt[c].map(lambda v: f"{v:.2f}")
        print(f"\nTrain: before {args.split}   Test: from {args.split}   (ranked by train Sharpe)\n")
        print(fmt.to_string(index=False))
    print("\nPick settings by TRAIN results only, then check TEST holds up. Copy the chosen"
          "\nvalues into config.yaml (min_score sets both min_buy_score and min_sell_score).")


def cmd_update_universe(args):
    from trader.universe import update_universe
    update_universe(args.out)


def cmd_trade(cfg, args):
    if args.source:
        cfg.data["live_source"] = args.source
    report = run_trading(cfg, args.mode, force=args.force)
    if any(o.get("status") == "error" for o in report["orders"]):
        sys.exit(1)


def main(argv=None):
    p = argparse.ArgumentParser(description="RSI + 52-week spread trading system")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--source", choices=["demo", "yfinance", "alpaca", "csv"],
                   help="override the price data source")
    sub = p.add_subparsers(dest="cmd", required=True)
    sg = sub.add_parser("signals", help="today's BUY/SELL signals for the watchlist")
    sg.add_argument("--all", action="store_true", help="also list HOLD and WAIT symbols")
    u = sub.add_parser("update-universe", help="download current S&P 500 + Nasdaq-100 members")
    u.add_argument("--out", default="universe.csv")
    b = sub.add_parser("backtest", help="test the rules on history")
    b.add_argument("--start")
    b.add_argument("--end")
    b.add_argument("--save-trades", help="write every trade to this CSV")
    o = sub.add_parser("optimize", help="tune thresholds on a train period, check on a test period")
    o.add_argument("--split", required=True, help="first date of the test period, e.g. 2022-01-01")
    t = sub.add_parser("trade", help="the daily trading run")
    t.add_argument("--mode", choices=MODES, default="dry_run")
    t.add_argument("--force", action="store_true", help="trade even if today's data is missing")
    args = p.parse_args(argv)

    load_dotenv()
    if args.cmd == "update-universe":
        return cmd_update_universe(args)
    cfg = load_config(args.config)
    {"signals": cmd_signals, "backtest": cmd_backtest,
     "optimize": cmd_optimize, "trade": cmd_trade}[args.cmd](cfg, args)


if __name__ == "__main__":
    main()
