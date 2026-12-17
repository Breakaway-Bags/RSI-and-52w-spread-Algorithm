import pandas as pd
import pytest

from trader.config import resolve_watchlist
from trader.universe import combine, parse_ndx_html, parse_sp500_html


def _html(header, rows):
    body = "".join(f"<tr><td>{a}</td><td>{b}</td></tr>" for a, b in rows)
    return f"<table><tr><th>{header[0]}</th><th>{header[1]}</th></tr>{body}</table>"


def test_parse_wikipedia_tables_and_normalize_symbols():
    sp = [(f"S{i}", f"Co {i}") for i in range(500)] + [("BRK.B", "Berkshire"), ("BF-B", "Brown-Forman")]
    small = _html(("Symbol", "Security"), [("X", "x")])  # other tables on the page are ignored
    df = parse_sp500_html(small + _html(("Symbol", "Security"), sp))
    assert len(df) == 502 and {"BRK.B", "BF.B"} <= set(df["symbol"])
    ndx = [(f"N{i}", f"Nas {i}") for i in range(101)]
    df2 = parse_ndx_html(_html(("Company", "Ticker"), [(b, a) for a, b in ndx]))
    assert len(df2) == 101 and df2["symbol"].iloc[0] == "N0" and df2["name"].iloc[0] == "Nas 0"


def test_combine_dedupes_and_tags_indexes():
    out = combine({"SP500": pd.DataFrame({"symbol": ["AAPL", "JPM"], "name": ["Apple", "JPM"]}),
                   "NASDAQ100": pd.DataFrame({"symbol": ["AAPL", "ASML"], "name": ["Apple", "ASML"]})})
    assert list(out["symbol"]) == ["AAPL", "ASML", "JPM"]
    assert out.set_index("symbol").loc["AAPL", "indexes"] == "SP500;NASDAQ100"


def test_watchlist_from_file_with_extra_and_exclude(tmp_path):
    (tmp_path / "u.csv").write_text("symbol,name,indexes\nAAPL,Apple,SP500\nMSFT,Microsoft,SP500\n")
    wl = resolve_watchlist({"watchlist": "u.csv", "extra_symbols": ["spy", "AAPL"],
                            "exclude_symbols": ["MSFT"]}, tmp_path)
    assert wl == ["AAPL", "SPY"]


def test_missing_universe_file_explains_fix(tmp_path):
    with pytest.raises(SystemExit, match="update-universe"):
        resolve_watchlist({"watchlist": "nope.csv"}, tmp_path)
