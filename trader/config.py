"""Settings: loads config.yaml into typed objects, and .env into the environment."""
from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class StrategyParams:
    rsi_period: int = 14
    range_window: int = 252
    range_source: str = "high_low"
    rsi_buy_1: float = 40
    rsi_buy_2: float = 25
    rsi_sell_1: float = 60
    rsi_sell_2: float = 75
    range_buy: float = 0.25
    range_sell: float = 0.75
    min_buy_score: int = 1
    min_sell_score: int = 1

    def __post_init__(self) -> None:
        if not (self.rsi_buy_2 < self.rsi_buy_1 <= self.rsi_sell_1 < self.rsi_sell_2):
            raise ValueError("need rsi_buy_2 < rsi_buy_1 <= rsi_sell_1 < rsi_sell_2")
        if not (0 <= self.range_buy < self.range_sell <= 1):
            raise ValueError("need 0 <= range_buy < range_sell <= 1")
        if self.range_source not in ("high_low", "close"):
            raise ValueError("range_source must be 'high_low' or 'close'")
        if self.min_buy_score < 1 or self.min_sell_score < 1:
            raise ValueError("min_buy_score and min_sell_score must be at least 1")


@dataclass
class RiskParams:
    position_size_pct: float = 0.10
    max_positions: int = 5
    stop_loss_pct: float = 0.10
    max_daily_loss_pct: float = 0.03

    def __post_init__(self) -> None:
        if not 0 < self.position_size_pct <= 1:
            raise ValueError("position_size_pct must be between 0 and 1")
        if self.max_positions < 1:
            raise ValueError("max_positions must be at least 1")


@dataclass
class Costs:
    commission_per_trade: float = 0.0
    slippage_bps: float = 5.0


@dataclass
class Config:
    watchlist: list[str]
    benchmark: str | None
    data: dict
    strategy: StrategyParams
    risk: RiskParams
    costs: Costs
    starting_cash: float
    dry_run_cash: float
    log_dir: str


def _build(cls, values: dict | None):
    values = values or {}
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {sorted(unknown)}")
    return cls(**values)


def load_config(path: str | Path = "config.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    bt = raw.get("backtest", {}) or {}
    tr = raw.get("trading", {}) or {}
    data = {
        "backtest_source": "yfinance",
        "live_source": "alpaca",
        "csv_dir": "data",
        "alpaca_feed": "iex",
        "history_start": "2015-01-01",
        **(raw.get("data") or {}),
    }
    watchlist = [str(s).upper() for s in raw.get("watchlist") or []]
    if not watchlist:
        raise ValueError("config.yaml: watchlist is empty")
    return Config(
        watchlist=watchlist,
        benchmark=(str(raw["benchmark"]).upper() if raw.get("benchmark") else None),
        data=data,
        strategy=_build(StrategyParams, raw.get("strategy")),
        risk=_build(RiskParams, raw.get("risk")),
        costs=Costs(
            commission_per_trade=float(bt.get("commission_per_trade", 0.0)),
            slippage_bps=float(bt.get("slippage_bps", 5.0)),
        ),
        starting_cash=float(bt.get("starting_cash", 100_000)),
        dry_run_cash=float(tr.get("dry_run_cash", 100_000)),
        log_dir=str(tr.get("log_dir", "logs")),
    )


def load_dotenv(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from .env into os.environ (existing values win)."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
