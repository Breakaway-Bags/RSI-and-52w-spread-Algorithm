import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from trader.broker import Account, AlpacaBroker
from trader.config import Config, Costs, RiskParams, StrategyParams
from trader.live import run_trading
from trader.portfolio import Order, Position


def make_cfg(tmp_path, watchlist=("AAA", "BBB")):
    return Config(watchlist=list(watchlist), benchmark=None, data={"live_source": "demo"},
                  strategy=StrategyParams(), risk=RiskParams(position_size_pct=0.10, max_positions=5), costs=Costs(),
                  starting_cash=100_000, dry_run_cash=100_000, log_dir=str(tmp_path / "logs"))


def prices_ending(day: date, falling: bool):
    idx = pd.bdate_range(end=pd.Timestamp(day), periods=320)
    base = np.linspace(100, 150, 320)
    if falling:  # sharp drop at the end -> low RSI, low in range -> BUY
        base[-15:] = np.linspace(150, 95, 15)
    else:        # strong rise at the end -> high RSI, top of range -> SELL
        base[-15:] = np.linspace(150, 200, 15)
    return pd.DataFrame({"Open": base, "High": base * 1.01, "Low": base * 0.99, "Close": base}, index=idx)


class FakeBroker:
    live = False

    def __init__(self, positions=None, equity=100_000, last_equity=100_000, open_syms=()):
        self._pos = positions or {}
        self.acct = Account(equity, last_equity, equity, equity)
        self._open = set(open_syms)
        self.shortable = None
        self.sent = []

    def account(self):
        return self.acct

    def positions(self):
        return self._pos

    def open_order_symbols(self):
        return self._open

    def shortable_symbols(self):
        return self.shortable

    def submit(self, order, coid):
        self.sent.append((order, coid))
        return {"status": "submitted", "id": "x"}


TODAY = date(2026, 12, 16)  # a Wednesday


def test_live_run_buys_and_sells(tmp_path):
    cfg = make_cfg(tmp_path)
    prices = {"AAA": prices_ending(TODAY, falling=True), "BBB": prices_ending(TODAY, falling=False)}
    broker = FakeBroker(positions={"BBB": Position(10, 120), "ZZZ": Position(5, 10)})
    rep = run_trading(cfg, "paper", broker=broker, prices=prices, today=TODAY)
    sides = {(o.symbol, o.side) for o, _ in broker.sent}
    assert sides == {("AAA", "buy"), ("BBB", "sell")}   # ZZZ is not on the watchlist: untouched
    buy = next(o for o, _ in broker.sent if o.side == "buy")
    assert buy.qty == int(10_000 // prices["AAA"]["Close"].iloc[-1])
    assert all(coid.startswith("rsi52w-20261216-") for _, coid in broker.sent)
    logs = list((tmp_path / "logs").glob("run-*.json"))
    assert logs and json.loads(logs[0].read_text())["orders"]
    assert (tmp_path / "logs" / "orders.csv").exists()


def test_no_orders_when_today_has_no_data(tmp_path):
    cfg = make_cfg(tmp_path)
    prices = {"AAA": prices_ending(date(2026, 12, 15), falling=True)}
    broker = FakeBroker()
    rep = run_trading(cfg, "paper", broker=broker, prices=prices, today=TODAY)
    assert broker.sent == [] and "No orders" in rep["messages"][-1]


def test_open_orders_are_not_duplicated(tmp_path):
    cfg = make_cfg(tmp_path)
    prices = {"AAA": prices_ending(TODAY, falling=True)}
    broker = FakeBroker(open_syms={"AAA"})
    run_trading(cfg, "paper", broker=broker, prices=prices, today=TODAY)
    assert broker.sent == []


def test_live_mode_needs_explicit_confirmation(tmp_path, monkeypatch):
    monkeypatch.delenv("ALLOW_LIVE_TRADING", raising=False)
    with pytest.raises(SystemExit):
        run_trading(make_cfg(tmp_path), "live", broker=FakeBroker(), prices={}, today=TODAY)


# ---- AlpacaBroker against a fake HTTP session -------------------------------
class FakeResp:
    def __init__(self, status, body):
        self.status_code, self._body = status, body
        self.text = json.dumps(body)
        self.content = self.text.encode()

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.headers, self.calls, self.responses = {}, [], responses

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        return self.responses[(method, url.split(".markets")[1])]


def test_alpaca_broker_reads_account_positions_and_submits():
    s = FakeSession({
        ("GET", "/v2/account"): FakeResp(200, {"equity": "1000", "last_equity": "990", "cash": "400",
                                               "buying_power": "800", "trading_blocked": False}),
        ("GET", "/v2/positions"): FakeResp(200, [
            {"symbol": "AAA", "qty": "3", "avg_entry_price": "50", "side": "long"},
            {"symbol": "SHRT", "qty": "-2", "avg_entry_price": "9", "side": "short"}]),
        ("POST", "/v2/orders"): FakeResp(200, {"id": "abc", "status": "accepted"}),
    })
    b = AlpacaBroker("k", "s", live=False, session=s)
    assert b.base == AlpacaBroker.PAPER_URL
    a = b.account()
    assert (a.equity, a.last_equity, a.cash, a.buying_power, a.blocked) == (1000, 990, 400, 800, False)
    pos = b.positions()
    assert pos["AAA"].qty == 3 and pos["SHRT"].qty == -2 and pos["SHRT"].is_short
    res = b.submit(Order("AAA", "open_long", 3, "signal", 50.0), "rsi52w-x")
    assert res == {"status": "submitted", "id": "abc", "broker_status": "accepted"}
    body = s.calls[-1][2]["json"]
    assert body == {"symbol": "AAA", "qty": "3", "side": "buy", "type": "market",
                    "time_in_force": "day", "client_order_id": "rsi52w-x"}
    assert s.headers["APCA-API-KEY-ID"] == "k"


def test_alpaca_duplicate_order_is_skipped_not_an_error():
    s = FakeSession({("POST", "/v2/orders"): FakeResp(422, {"message": "client_order_id must be unique"})})
    res = AlpacaBroker("k", "s", session=s).submit(Order("AAA", "open_long", 1, "signal", 1.0), "dup")
    assert res["status"] == "duplicate_skipped"


def test_live_url_used_for_live():
    assert AlpacaBroker("k", "s", live=True, session=FakeSession({})).base == AlpacaBroker.LIVE_URL


def test_shorts_skipped_when_account_cannot_short(tmp_path):
    cfg = make_cfg(tmp_path, watchlist=("BBB",))
    broker = FakeBroker()
    broker.acct.shorting_enabled = False
    rep = run_trading(cfg, "paper", broker=broker, prices={"BBB": prices_ending(TODAY, falling=False)},
                      today=TODAY)
    assert broker.sent == [] and any("Short selling is off" in m for m in rep["messages"])


def test_live_run_opens_short_and_respects_no_leverage(tmp_path):
    cfg = make_cfg(tmp_path, watchlist=("BBB", "AAA"))
    # already 100% invested in a non-watchlist stock -> no money for new positions
    full = FakeBroker(positions={"ZZZ": Position(1000, 100)})
    run_trading(cfg, "paper", broker=full, prices={"BBB": prices_ending(TODAY, falling=False)}, today=TODAY)
    assert full.sent == []
    broker = FakeBroker()
    run_trading(cfg, "paper", broker=broker, prices={"BBB": prices_ending(TODAY, falling=False)}, today=TODAY)
    (o, coid), = broker.sent
    assert (o.symbol, o.action, o.side) == ("BBB", "open_short", "sell") and coid.endswith("open_short")


def test_alpaca_shortable_symbols_filter():
    s = FakeSession({("GET", "/v2/assets"): FakeResp(200, [
        {"symbol": "A", "shortable": True, "easy_to_borrow": True},
        {"symbol": "B", "shortable": True, "easy_to_borrow": False},
        {"symbol": "C", "shortable": False, "easy_to_borrow": False}])})
    assert AlpacaBroker("k", "s", session=s).shortable_symbols() == {"A"}
