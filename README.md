# RSI + 52-Week Spread Trading Algorithm

A trading signal generator that scores each day on two inputs:

| Input | Condition | Points |
|---|---|---|
| RSI (14-day, Wilder) | < 25 | +2 Buy |
| | < 40 | +1 Buy |
| | > 75 | +2 Sell |
| | > 60 | +1 Sell |
| 52-week spread (low = 0%, high = 100%) | < 25% | +1 Buy |
| | > 75% | +1 Sell |

**Decision:** Buy score >= 1 → BUY. Sell score >= 1 → SELL.
If both score on the same day, the higher score wins; a tie is HOLD.
RSI tiers are not cumulative (RSI 20 = +2 Buy, not +3).

The script also runs a long-only backtest (all-in on BUY, full exit on SELL,
executed the day after each signal) and compares it to buy-and-hold.

## Usage

```bash
python3 rsi_range_strategy.py prices.csv      # CSV with Date, Close (+ High, Low optional)
pip install yfinance && python3 rsi_range_strategy.py AAPL
python3 rsi_range_strategy.py --demo          # synthetic data
python3 rsi_range_strategy.py AAPL --save signals.csv
```

Requires Python 3 with `pandas` and `numpy`. Needs more than 252 trading days
of history. Thresholds are constants at the top of the script.
