"""Order planning shared by the backtest and live trading, so both follow the same rules.

Given today's signals, current holdings, equity and cash, decide which orders
to place for the next market open:
  1. Sell any holding whose signal is SELL or whose close hit the stop-loss.
  2. If the account is down more than max_daily_loss_pct today, buy nothing.
  3. Otherwise buy BUY-signal symbols not already held, strongest score first
     (then lowest RSI), up to max_positions, each sized at position_size_pct of
     equity, whole shares only, never spending more than available cash.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import RiskParams


@dataclass
class Position:
    qty: float
    entry_price: float
    entry_date: object = None
    cost: float = 0.0  # total paid incl. costs (backtest only)


@dataclass
class Order:
    symbol: str
    side: str            # "buy" | "sell"
    qty: int
    reason: str          # "signal" | "stop_loss"
    price: float         # reference close used for sizing
    score: int = 0
    notes: list[str] = field(default_factory=list)


def plan_orders(
    snapshot: dict[str, dict],
    positions: dict[str, Position],
    equity: float,
    cash: float,
    risk: RiskParams,
    day_return: float | None = None,
    blocked: set[str] | frozenset = frozenset(),
) -> tuple[list[Order], list[str]]:
    """Return (orders, messages). snapshot maps symbol -> today's row with
    Close, RSI, BuyScore, SellScore, Signal. `blocked` = symbols that already
    have an open order at the broker; they are left alone."""
    orders: list[Order] = []
    msgs: list[str] = []

    # 1. Exits
    for sym, pos in positions.items():
        row = snapshot.get(sym)
        if row is None or sym in blocked:
            continue
        close = float(row["Close"])
        stop = risk.stop_loss_pct > 0 and close <= pos.entry_price * (1 - risk.stop_loss_pct)
        if stop:
            reason = "stop_loss"
        elif row["Signal"] == "SELL":
            reason = "signal"
        else:
            continue
        qty = int(math.floor(pos.qty))
        if qty >= 1:
            orders.append(Order(sym, "sell", qty, reason, close, int(row["SellScore"])))

    # 2. Daily loss guard
    if day_return is not None and day_return <= -risk.max_daily_loss_pct:
        msgs.append(
            f"Account down {day_return:.1%} today (limit {risk.max_daily_loss_pct:.0%}): no new buys."
        )
        return orders, msgs

    # 3. Entries
    occupied = set(positions) | set(blocked)
    slots = risk.max_positions - len(occupied) + len(orders)
    candidates = [
        (sym, row) for sym, row in snapshot.items()
        if row["Signal"] == "BUY" and sym not in occupied
    ]
    candidates.sort(key=lambda kv: (-int(kv[1]["BuyScore"]), float(kv[1]["RSI"])))
    if candidates and slots <= 0:
        msgs.append(f"{len(candidates)} buy signal(s) skipped: already at max_positions ({risk.max_positions}).")
    budget = max(0.0, cash)
    target = equity * risk.position_size_pct
    for sym, row in candidates[: max(0, slots)]:
        price = float(row["Close"])
        qty = int(math.floor(min(target, budget) / price)) if price > 0 else 0
        if qty < 1:
            msgs.append(f"{sym}: buy signal skipped, not enough cash for one share.")
            continue
        budget -= qty * price
        orders.append(Order(sym, "buy", qty, "signal", price, int(row["BuyScore"])))
    return orders, msgs
