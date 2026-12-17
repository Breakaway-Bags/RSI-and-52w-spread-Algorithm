# RSI + 52-Week Spread Trading System

Scans the S&P 500 + Nasdaq-100 (about 515 stocks, plus the SPY and QQQ ETFs),
scores each on its Relative Strength Index and where its price sits in its
52-week range, and goes long or short. It backtests the rules, or trades them
automatically through Alpaca (simulated paper money first, real money only
when you say so).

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
2. **Close positions:**
   - Long: on a SELL signal, at the **stop-loss** (price down `stop_loss_pct` = 5%),
     or at the **take-profit** (price up 1.5 × the stop distance = 7.5%).
   - Short: the mirror image: on a BUY signal, price up 5% (stop) or down 7.5% (target).
3. If the account fell more than `max_daily_loss_pct` today, open nothing new.
4. **Open positions:** BUY signal → buy (long); SELL signal → sell short (if `allow_short`
   and Alpaca can borrow the shares). Strongest score first, then most extreme RSI,
   up to `max_positions`, each worth **1% of the account** (`position_size_pct`), whole shares only.
   No leverage: longs plus shorts never add up to more than the account value.
   A stock closed today isn't reopened the same day.
5. Orders are market orders that fill at the **next morning's open**.
6. Write a log and send an alert (Slack and/or email).

The backtest uses the exact same order rules (`trader/portfolio.py`), with the
next-open fills, slippage, commissions and a short-borrowing fee included.

Positions in stocks that aren't on the watchlist are never touched, but they do
count toward the no-leverage limit.

## Commands

```bash
pip install -r requirements.txt

python main.py update-universe                  # refresh universe.csv from Wikipedia
python main.py signals                          # today's BUY/SELL signals (--all for every stock)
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

### 1. Check the settings in `config.yaml`
- Already set from your choices: S&P 500 + Nasdaq-100 + SPY/QQQ, short selling on,
  1% per position, 5% stop-loss with a 7.5% take-profit (1.5:1).
- Stop-loss 5% (`stop_loss_pct`), so the take-profit is 7.5%. `optimize` also tests a 10% stop for comparison.
- `strategy`: thresholds, and `min_buy_score` / `min_sell_score` (raise to 2 for fewer, stronger signals).
- **Account size:** with 1% positions and whole shares, a $10,000 account has $100 per position
  and can't buy any stock priced above $100. About $50,000+ is needed to trade most of the list.

### 2. Check that the rules work, on your computer
```bash
git clone https://github.com/Breakaway-Bags/RSI-and-52w-spread-Algorithm.git
cd RSI-and-52w-spread-Algorithm
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py update-universe
python main.py backtest
python main.py optimize --split 2022-01-01
```
The first backtest downloads 10 years of prices for ~520 stocks (a few minutes).
`optimize` runs 16 setting combinations and takes roughly 10–20 minutes.
Compare against the buy-and-hold figures it prints. Choose settings by the
**train** columns only, then check that the **test** columns hold up. Put the
values you choose into `config.yaml`. If nothing beats buy-and-hold after
costs, change the rules before going further.

### 3. Open an Alpaca account and create paper-trading keys
Short selling needs a **margin account with at least $2,000 equity** (Alpaca's rule;
the paper account has it by default). Only stocks Alpaca marks as easy to borrow get shorted.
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
- **After a stop-loss, the same stock can be bought (or shorted) again** the next day if the signal is still there.
- **Shorting risks more than it can gain:** a short's loss has no ceiling if the price keeps rising,
  and a stop checked once a day can't stop a big overnight jump.
- **Shorting costs:** borrowing fees (the backtest assumes 0.5% a year), and short sellers pay the
  dividends of the stocks they short. Price data is adjusted for dividends, which roughly covers this in backtests.
- **The stock list changes:** `universe.csv` is refreshed monthly by the *Update stock universe* workflow.
  Backtests use today's members for all past years, which flatters results a little
  (stocks that dropped out of the index aren't included).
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
| `universe.csv` | S&P 500 + Nasdaq-100 members |
| `trader/universe.py` | Downloads the member lists |
| `main.py` | Command line |
| `trader/indicators.py` | RSI and 52-week range |
| `trader/strategy.py` | Scoring rules and signals |
| `trader/portfolio.py` | Order rules: long/short, sizing, stop-loss, take-profit, limits (shared by backtest and live) |
| `trader/backtest.py` | Backtest, performance figures, train/test optimizer |
| `trader/data.py` | Price data: yfinance, Alpaca, CSV, demo |
| `trader/broker.py` | Alpaca orders and account |
| `trader/live.py` | The daily trading run |
| `trader/notify.py` | Slack and email alerts |
| `.github/workflows/trade.yml` | Scheduled daily run |
| `.github/workflows/tests.yml` | Runs the tests on every push |
| `.github/workflows/update-universe.yml` | Refreshes `universe.csv` monthly |
