# RSI + 52-Week Spread Trading System

Scores each stock on its Relative Strength Index and where its price sits in
its 52-week range, then backtests the rules or trades them automatically
through Alpaca (simulated paper money first, real money only when you say so).

## The rules

| Input | Condition | Points |
|---|---|---|
| RSI (14-day, Wilder) | < 25 | +2 Buy |
| | < 40 | +1 Buy |
| | > 75 | +2 Sell |
| | > 60 | +1 Sell |
| 52-week spread (low = 0%, high = 100%) | < 25% | +1 Buy |
| | > 75% | +1 Sell |

- Buy score ≥ `min_buy_score` (default 1) → **BUY**; sell score ≥ `min_sell_score` → **SELL**.
- If both qualify on the same day, the higher score wins; a tie is HOLD.
- RSI tiers don't add up: RSI 20 is +2 Buy, not +3.

Every threshold is in [`config.yaml`](config.yaml).

## How it trades

Once a day, after the US market closes:
1. Download daily prices for the watchlist and compute signals.
2. **Sell** any held position with a SELL signal, or whose close is `stop_loss_pct` below its entry price.
3. If the account fell more than `max_daily_loss_pct` today, buy nothing.
4. **Buy** BUY-signal stocks not already held: strongest score first, then lowest RSI,
   up to `max_positions`, each worth `position_size_pct` of the account, whole shares only.
5. Orders are market orders that fill at the **next morning's open**.
6. Write a log and send an alert (Slack and/or email).

The backtest uses the exact same order rules (`trader/portfolio.py`), with the
next-open fills, slippage and commissions included.

Long only: a SELL signal closes a position you hold; it never sells short.
Positions in stocks that aren't on the watchlist are never touched.

## Commands

```bash
pip install -r requirements.txt

python main.py signals                          # today's signals for the watchlist
python main.py backtest                         # whole history (from data.history_start)
python main.py backtest --start 2020-01-01 --save-trades trades.csv
python main.py optimize --split 2022-01-01      # tune before 2022, check from 2022 on
python main.py trade --mode dry_run             # plan today's orders, send nothing
python main.py trade --mode paper               # send orders to your Alpaca paper account
python main.py trade --mode live                # real money (needs ALLOW_LIVE_TRADING=yes)

python main.py --source demo backtest           # synthetic prices: no internet or keys needed
python -m pytest                                # run the tests
```

`--source` overrides where prices come from: `yfinance` (free, no key; default
for backtests), `alpaca` (default for trading; needs keys), `csv` (files like
`data/AAPL.csv` with Date, Open, High, Low, Close columns), or `demo`.

## Setup: what you need to do

### 1. Make your choices in `config.yaml`
- `watchlist`: the stocks to trade (the current list is only a placeholder).
- `risk`: position size, maximum positions, stop-loss and daily loss limit.
- `strategy`: thresholds, and `min_buy_score` / `min_sell_score` (raise to 2 for fewer, stronger signals).

### 2. Check that the rules work, on your computer
```bash
git clone https://github.com/Breakaway-Bags/RSI-and-52w-spread-Algorithm.git
cd RSI-and-52w-spread-Algorithm
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py backtest
python main.py optimize --split 2022-01-01
```
Compare against the buy-and-hold figures it prints. Choose settings by the
**train** columns only, then check that the **test** columns hold up. Put the
values you choose into `config.yaml`. If nothing beats buy-and-hold after
costs, change the rules before going further.

### 3. Open an Alpaca account and create paper-trading keys
1. Sign up at https://alpaca.markets (free; paper trading needs no deposit).
2. In the dashboard, switch to **Paper Trading** → **API Keys** → **Generate**.
3. Copy `.env.example` to `.env` and paste both keys in. `.env` is git-ignored: never commit it.
4. Test: `python main.py signals` and `python main.py trade --mode dry_run`.

### 4. Turn on the daily automatic run (GitHub Actions)
In the GitHub repo → **Settings** → **Secrets and variables** → **Actions**:
- **Secrets** tab: add `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY` (paper keys).
  Optional alerts: `SLACK_WEBHOOK_URL`, or `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`,
  `SMTP_PASSWORD`, `NOTIFY_EMAIL_TO` (for Gmail use `smtp.gmail.com`, port 587 and an app password).
- **Variables** tab: add `TRADING_MODE` = `paper` and `TRADING_ENABLED` = `true`.

Then **Actions** → **Daily trading run** → **Run workflow** → mode `dry_run` to try it once.
After that it runs by itself every weekday at 21:30 UTC. Each run's log is
saved under the run's **Artifacts** for 90 days. To pause, set `TRADING_ENABLED` to `false`.

### 5. Paper trade for 1–3 months
Compare paper results with the backtest in the Alpaca dashboard. Large
differences mean something is wrong: fix it before using real money.

### 6. Go live (only when paper trading matches expectations)
1. Fund a live Alpaca account and create **live** API keys.
2. Replace the two `ALPACA_*` secrets with the live keys.
3. Set variables `TRADING_MODE` = `live` and `ALLOW_LIVE_TRADING` = `yes`.
4. Start with a small amount and reduce `position_size_pct` if needed.

## Things to know
- **Stops are checked once a day** on the close, and exit at the next open. A stock can gap down
  far past the stop overnight.
- **After a stop-loss, the same stock can be bought again** the next day if it still has a BUY signal.
- **The free Alpaca data feed (IEX)** covers only part of US trading, so its prices can differ slightly
  from yfinance and charting sites. Set `data.live_source: yfinance` to use the same data as the backtest.
- **Accounts under $25,000:** US pattern-day-trader rules limit day trades. This system holds
  positions overnight, so it normally doesn't day trade.
- **Taxes:** frequent trading creates short-term capital gains. Check with a tax professional.
- **This is not financial advice.** Past backtest results don't guarantee future returns.

## Files

| Path | What it does |
|---|---|
| `config.yaml` | All settings |
| `main.py` | Command line |
| `trader/indicators.py` | RSI and 52-week range |
| `trader/strategy.py` | Scoring rules and signals |
| `trader/portfolio.py` | Order rules: sizing, stops, limits (shared by backtest and live) |
| `trader/backtest.py` | Backtest, performance figures, train/test optimizer |
| `trader/data.py` | Price data: yfinance, Alpaca, CSV, demo |
| `trader/broker.py` | Alpaca orders and account |
| `trader/live.py` | The daily trading run |
| `trader/notify.py` | Slack and email alerts |
| `.github/workflows/trade.yml` | Scheduled daily run |
| `.github/workflows/tests.yml` | Runs the tests on every push |
