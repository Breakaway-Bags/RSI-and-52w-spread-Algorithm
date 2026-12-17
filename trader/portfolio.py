"""Order planning shared by the backtest and live trading, so both follow the same rules.

Positions: qty > 0 is long, qty < 0 is short.

Given today's signals, current holdings, equity and buying capacity, decide which
orders to place for the next market open:
  1. Exits. Long: SELL signal, stop-loss (close fell stop_loss_pct below entry) or
     take-profit (close rose stop_loss_pct x reward_risk_ratio above entry).
     Short: the mirror image (BUY signal, price rose to the stop, fell to the target).
  2. If the account is down more than max_daily_loss_pct today, open nothing new.
  3. Entries. BUY signal -> open long; SELL signal -> open short (if allow_short and
     the symbol can be shorted). Strongest score first, then most extreme RSI, up to
     max_positions, each sized at position_size_pct of equity, whole shares only,
     never more than the available buying capacity (no leverage).
  A symbol closed today is not reopened the same day.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import RiskParams

OPEN_LONG, CLOSE_LONG = "open_long", "close_long"
OPEN_SHORT, CLOSE_SHORT = "open_short", "close_short"


@dataclass
class Position:
    qty: float               # negative = short
    entry_price: float
    entry_date: object = None
    cost: float = 0.0         # backtest only: cash paid (long) or received (short)

    @property
    def is_short(self) -> bool:
        return self.qty < 0


@dataclass
class Order:
    symbol: str
    action: str          # open_long | close_long | open_short | close_short
    qty: int             # always positive
    reason: str          # signal | stop_loss | take_profit
    price: float         # reference close used for sizing
    score: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def side(self) -> str:
        """Broker side: buy or sell."""
        return "buy" if self.action in (OPEN_LONG, CLOSE_SHORT) else "sell"

    @property
    def opens(self) -> bool:
        return self.action in (OPEN_LONG, OPEN_SHORT)


def exit_reason(pos: Position, row: dict, risk: RiskParams) -> str | None:
    move = float(row["Close"]) / pos.entry_price - 1   # +0.10 = price up 10%
    gain = -move if pos.is_short else move             # positive = position is making money
    sl = risk.stop_loss_pct
    tp = sl * risk.reward_risk_ratio if sl > 0 and risk.reward_risk_ratio > 0 else 0.0
    eps = 1e-9  # so a move of exactly 10% counts as 10% despite rounding
    if sl > 0 and gain <= -sl + eps:
        return "stop_loss"
    if tp > 0 and gain >= tp - eps:
        return "take_profit"
    if row["Signal"] == ("BUY" if pos.is_short else "SELL"):
        return "signal"
    return None


def plan_orders(
    snapshot: dict[str, dict],
    positions: dict[str, Position],
    equity: float,
    available: float,
    risk: RiskParams,
    day_return: float | None = None,
    blocked: set[str] | frozenset = frozenset(),
    shortable: set[str] | None = None,
) -> tuple[list[Order], list[str]]:
    """Return (orders, messages).

    snapshot  : symbol -> today's row with Close, RSI, BuyScore, SellScore, Signal
    available : money that may be put into NEW positions (equity minus what is already
                invested, capped by the broker's buying power)
    blocked   : symbols with an open order at the broker; left alone today
    shortable : symbols the broker lets you short; None means all of them
    """
    orders: list[Order] = []
    msgs: list[str] = []

    # 1. Exits
    for sym, pos in positions.items():
        row = snapshot.get(sym)
        if row is None or sym in blocked:
            continue
        reason = exit_reason(pos, row, risk)
        qty = int(math.floor(abs(pos.qty)))
        if reason and qty >= 1:
            action = CLOSE_SHORT if pos.is_short else CLOSE_LONG
            score = int(row["BuyScore"] if pos.is_short else row["SellScore"])
            orders.append(Order(sym, action, qty, reason, float(row["Close"]), score))

    # 2. Daily loss guard
    if day_return is not None and day_return <= -risk.max_daily_loss_pct:
        msgs.append(f"Account down {day_return:.1%} today (limit {risk.max_daily_loss_pct:.0%}): "
                    "no new positions.")
        return orders, msgs

    # 3. Entries
    occupied = set(positions) | set(blocked)
    slots = risk.max_positions - len(occupied) + len(orders)
    candidates = []
    no_short = 0
    for sym, row in snapshot.items():
        if sym in occupied:
            continue
        if row["Signal"] == "BUY":
            candidates.append((-int(row["BuyScore"]), float(row["RSI"]), sym, OPEN_LONG, row))
        elif row["Signal"] == "SELL" and risk.allow_short:
            if shortable is not None and sym not in shortable:
                no_short += 1
                continue
            candidates.append((-int(row["SellScore"]), 100 - float(row["RSI"]), sym, OPEN_SHORT, row))
    candidates.sort(key=lambda c: (c[0], c[1], c[2]))
    if no_short:
        msgs.append(f"{no_short} short signal(s) skipped: the broker can't short those symbols.")
    if len(candidates) > max(0, slots):
        msgs.append(f"{len(candidates) - max(0, slots)} entry signal(s) skipped: "
                    f"at max_positions ({risk.max_positions}).")
    budget = max(0.0, available)
    target = equity * risk.position_size_pct
    too_pricey = 0
    for neg_score, _, sym, action, row in candidates[: max(0, slots)]:
        price = float(row["Close"])
        qty = int(math.floor(min(target, budget) / price)) if price > 0 else 0
        if qty < 1:
            too_pricey += 1
            continue
        budget -= qty * price
        orders.append(Order(sym, action, qty, "signal", price, -neg_score))
    if too_pricey:
        msgs.append(f"{too_pricey} entry signal(s) skipped: one share costs more than the "
                    f"position size (${target:,.0f}) or the money left.")
    return orders, msgs
