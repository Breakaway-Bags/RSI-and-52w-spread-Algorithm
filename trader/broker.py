"""Broker connections.

AlpacaBroker  - real Alpaca account (paper or live) through its REST API.
DryRunBroker  - reads a real Alpaca paper account if keys exist, but never sends orders.
OfflineBroker - no keys needed: a pretend empty account, orders are only printed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import requests

from .portfolio import Order, Position


class BrokerError(RuntimeError):
    pass


@dataclass
class Account:
    equity: float
    last_equity: float
    cash: float
    buying_power: float
    blocked: bool = False
    shorting_enabled: bool = True


class AlpacaBroker:
    PAPER_URL = "https://paper-api.alpaca.markets"
    LIVE_URL = "https://api.alpaca.markets"

    def __init__(self, key: str, secret: str, live: bool = False,
                 session: requests.Session | None = None):
        self.base = self.LIVE_URL if live else self.PAPER_URL
        self.live = live
        self.s = session or requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    @classmethod
    def from_env(cls, live: bool = False) -> "AlpacaBroker":
        key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
        if not key or not secret:
            raise SystemExit("ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY must be set.")
        return cls(key, secret, live=live)

    def _req(self, method: str, path: str, **kw):
        r = self.s.request(method, self.base + path, timeout=30, **kw)
        if r.status_code >= 400:
            raise BrokerError(f"Alpaca {method} {path} -> {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    def account(self) -> Account:
        a = self._req("GET", "/v2/account")
        return Account(
            equity=float(a["equity"]),
            last_equity=float(a.get("last_equity") or a["equity"]),
            cash=float(a["cash"]),
            buying_power=float(a["buying_power"]),
            blocked=bool(a.get("trading_blocked") or a.get("account_blocked")),
            shorting_enabled=bool(a.get("shorting_enabled", False)),
        )

    def positions(self) -> dict[str, Position]:
        out = {}
        for p in self._req("GET", "/v2/positions") or []:
            qty = abs(float(p["qty"]))
            if p.get("side") == "short" or float(p["qty"]) < 0:
                qty = -qty
            if qty != 0:
                out[p["symbol"]] = Position(qty, float(p["avg_entry_price"]))
        return out

    def shortable_symbols(self) -> set[str]:
        """Symbols Alpaca will let you short right now (shortable and easy to borrow)."""
        assets = self._req("GET", "/v2/assets", params={"status": "active", "asset_class": "us_equity"})
        return {a["symbol"] for a in assets or [] if a.get("shortable") and a.get("easy_to_borrow")}

    def open_order_symbols(self) -> set[str]:
        return {o["symbol"] for o in self._req("GET", "/v2/orders", params={"status": "open"}) or []}

    def submit(self, order: Order, client_order_id: str) -> dict:
        body = {
            "symbol": order.symbol,
            "qty": str(order.qty),
            "side": order.side,
            "type": "market",
            "time_in_force": "day",   # placed after the close -> fills at the next open
            "client_order_id": client_order_id,
        }
        try:
            res = self._req("POST", "/v2/orders", json=body)
            return {"status": "submitted", "id": res.get("id"), "broker_status": res.get("status")}
        except BrokerError as e:
            if "client_order_id must be unique" in str(e):
                return {"status": "duplicate_skipped"}  # already sent today (re-run)
            return {"status": "error", "error": str(e)}


class DryRunBroker:
    """Reads the real (paper) account, but only records orders."""

    def __init__(self, inner: AlpacaBroker):
        self.inner = inner
        self.live = False

    def account(self):
        return self.inner.account()

    def positions(self):
        return self.inner.positions()

    def open_order_symbols(self):
        return self.inner.open_order_symbols()

    def shortable_symbols(self):
        return self.inner.shortable_symbols()

    def submit(self, order: Order, client_order_id: str) -> dict:
        return {"status": "dry_run"}


class OfflineBroker:
    """No broker at all: an empty pretend account."""

    live = False
    shorting_enabled = True

    def __init__(self, cash: float):
        self.cash = cash

    def account(self):
        return Account(self.cash, self.cash, self.cash, self.cash)

    def positions(self):
        return {}

    def open_order_symbols(self):
        return set()

    def shortable_symbols(self):
        return None  # unknown without a broker: assume all

    def submit(self, order: Order, client_order_id: str) -> dict:
        return {"status": "dry_run"}


def make_broker(mode: str, dry_run_cash: float):
    has_keys = bool(os.environ.get("ALPACA_API_KEY_ID") and os.environ.get("ALPACA_API_SECRET_KEY"))
    if mode == "dry_run":
        return DryRunBroker(AlpacaBroker.from_env()) if has_keys else OfflineBroker(dry_run_cash)
    if mode == "paper":
        return AlpacaBroker.from_env(live=False)
    if mode == "live":
        return AlpacaBroker.from_env(live=True)
    raise ValueError(f"Unknown mode {mode!r}")
