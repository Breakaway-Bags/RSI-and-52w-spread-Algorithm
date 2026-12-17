"""The daily trading run. Meant to run once each weekday AFTER the market closes.

1. Download recent daily prices for the watchlist.
2. Stop if today has no new bar (weekend, holiday, or data not ready yet).
3. Compute today's signals.
4. Read the account, positions and open orders from the broker.
5. Plan orders with the same rules as the backtest (portfolio.plan_orders).
6. Submit market orders that fill at the next open (or just print them in dry_run).
7. Write a log file and send an alert.
"""
from __future__ import annotations

import csv
import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from .broker import make_broker
from .config import Config
from .data import load_prices
from .notify import notify
from .portfolio import plan_orders
from .strategy import generate_signals

MODES = ("dry_run", "paper", "live")


def _jsonable(v):
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return v.isoformat()
    if hasattr(v, "item"):
        return v.item()
    return v


def run_trading(cfg: Config, mode: str = "dry_run", force: bool = False,
                broker=None, prices=None, today: date | None = None) -> dict:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "live" and os.environ.get("ALLOW_LIVE_TRADING") != "yes":
        raise SystemExit("Refusing live trading: set ALLOW_LIVE_TRADING=yes to confirm real-money orders.")

    today = today or datetime.now(ZoneInfo("America/New_York")).date()
    report: dict = {"mode": mode, "run_date": today.isoformat(), "orders": [], "messages": []}

    # 1-3. Data and signals
    if prices is None:
        start = today - timedelta(days=730)   # ~500 trading days: enough for the 52-week window
        prices = load_prices(cfg.data["live_source"], cfg.watchlist, start, data_cfg=cfg.data)
    missing = [s for s in cfg.watchlist if s not in prices or prices[s].empty]
    if missing:
        report["messages"].append(f"No data for: {', '.join(missing)}")
    sigs = {s: generate_signals(df, cfg.strategy) for s, df in prices.items()
            if s in cfg.watchlist and not df.empty}
    if not sigs:
        report["messages"].append("No price data at all: nothing to do.")
        return _finish(cfg, report)
    last_date = max(df.index[-1] for df in sigs.values())
    report["data_date"] = last_date.date().isoformat()
    if last_date.date() != today and not force:
        report["messages"].append(
            f"Latest data is from {last_date.date()}, not today ({today}): market closed or data "
            "not ready. No orders. (Use --force to trade on the latest data anyway.)")
        return _finish(cfg, report)

    snapshot = {}
    for s, df in sigs.items():
        if df.index[-1] != last_date:
            report["messages"].append(f"{s}: no bar for {last_date.date()}, skipped today.")
            continue
        snapshot[s] = df.iloc[-1].to_dict()
    report["signals"] = {
        s: {k: _jsonable(r[k]) for k in ("Close", "RSI", "RangePct", "BuyScore", "SellScore", "Signal")}
        for s, r in snapshot.items()
    }

    # 4. Broker state
    broker = broker or make_broker(mode, cfg.dry_run_cash)
    acct = broker.account()
    report["account"] = {"equity": acct.equity, "cash": acct.cash, "buying_power": acct.buying_power}
    if acct.blocked:
        report["messages"].append("Broker account is blocked from trading: no orders.")
        return _finish(cfg, report)
    all_positions = broker.positions()
    positions = {s: p for s, p in all_positions.items() if s in cfg.watchlist}
    open_syms = broker.open_order_symbols()
    report["positions"] = {s: {"qty": p.qty, "entry_price": p.entry_price} for s, p in positions.items()}

    # 5. Plan. No leverage: new positions may use equity minus what is already invested
    # (longs and shorts both count), and never more than the broker's buying power.
    gross = sum(abs(p.qty) * float(snapshot.get(s, {}).get("Close", p.entry_price))
                for s, p in all_positions.items())
    available = max(0.0, min(acct.equity - gross, acct.buying_power))
    report["available_for_new_positions"] = round(available, 2)
    shortable = None
    if cfg.risk.allow_short:
        if not acct.shorting_enabled:
            report["messages"].append("Short selling is off on this account (Alpaca needs a margin "
                                      "account with $2,000+ equity): short signals skipped.")
            shortable = set()
        else:
            shortable = broker.shortable_symbols()
    day_ret = acct.equity / acct.last_equity - 1 if acct.last_equity > 0 else None
    orders, msgs = plan_orders(snapshot, positions, acct.equity, available, cfg.risk, day_ret,
                               blocked=frozenset(open_syms), shortable=shortable)
    report["messages"].extend(msgs)

    # 6. Submit
    for o in orders:
        coid = f"rsi52w-{last_date:%Y%m%d}-{o.symbol}-{o.action}"
        result = broker.submit(o, coid)
        report["orders"].append({
            "symbol": o.symbol, "action": o.action, "side": o.side, "qty": o.qty, "reason": o.reason,
            "ref_price": o.price, "score": o.score, **result,
        })
    return _finish(cfg, report)


def _finish(cfg: Config, report: dict) -> dict:
    # 7. Log + alert
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (log_dir / f"run-{report['run_date']}-{stamp}.json").write_text(json.dumps(report, indent=2, default=str))
    if report["orders"]:
        path = log_dir / "orders.csv"
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["run_date", "mode", "symbol", "action", "side", "qty", "reason",
                                              "ref_price", "score", "status", "id", "error"],
                               extrasaction="ignore")
            if new:
                w.writeheader()
            for o in report["orders"]:
                w.writerow({"run_date": report["run_date"], "mode": report["mode"], **o})

    lines = [f"Mode: {report['mode']}   Data date: {report.get('data_date', '-')}"]
    if "account" in report:
        a = report["account"]
        lines.append(f"Equity: ${a['equity']:,.2f}   Cash: ${a['cash']:,.2f}")
    for o in report["orders"]:
        lines.append(f"{o['action'].upper().replace('_', ' '):11} {o['qty']:>6} {o['symbol']:<6} ~${o['ref_price']:,.2f} "
                     f"({o['reason']}, score {o['score']}) -> {o['status']}"
                     + (f": {o['error']}" if o.get("error") else ""))
    if not report["orders"]:
        lines.append("No orders today.")
    lines += report["messages"]
    errors = [o for o in report["orders"] if o.get("status") == "error"]
    subject = f"RSI-52w {report['mode']}: {len(report['orders'])} order(s)" + (" — ERRORS" if errors else "")
    notify(subject, "\n".join(lines))
    report["summary"] = "\n".join(lines)
    return report
