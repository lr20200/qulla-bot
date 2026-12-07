# Qulla Bot

A program that follows Kristjan Kullamägi's (Qullamaggie's) published trading rules. It scans US stocks every evening, watches for his three setups during the day, paper-trades them on Alpaca, and sends you every entry and exit on Telegram.

It trades **fake money** (Alpaca paper) until you decide otherwise.

**No Python? Run it on GitHub instead:** follow `GITHUB_SETUP.md`. Everything there is done in a browser.

## What it does each trading day (New York time)

| Time | Job | What happens |
| --- | --- | --- |
| 09:00 | Morning brief | Market filter status, today's watchlist, open positions |
| 09:35 | Opening range | Arms breakouts at max(pivot, 5-min opening range high) and parabolic shorts at the 5-min opening range low. Skips breakouts that report earnings before the next open |
| 09:46 | Episodic pivots | Finds stocks gapping 10%+ on heavy volume (flags ones that just reported earnings) and arms them at the opening range high, or at a new high of day if already extended |
| 09:36 to 5 min before close | Every minute | Buys/shorts when a trigger hits, with the stop at the low (or high) of the day. Skips if that stop is wider than 1 ADR. Closes at market if a broker stop failed to fire |
| 10 min before close | End of day | Sells 1/3 after day 3-5 if in profit and moves the stop to breakeven; sells everything on a close below the 10-day average. Uses market orders (Alpaca paper fills close-auction orders only partly); half days are handled |
| 16:30 | Evening scan | Market filter, momentum leaders, new breakout and parabolic watchlists |

## Setup (about 15 minutes)

1. **Python 3.10+**, then in this folder:
   ```
   pip install -r requirements.txt
   ```
2. **Try it with no accounts:**
   ```
   python -m qulla demo
   ```
   This runs a scan, a simulated trading day and a backtest on a fake market.
3. **Alpaca paper account (free):** sign up at alpaca.markets, open *Paper Trading*, create API keys.
4. **Telegram bot (free):** in Telegram, message `@BotFather`, send `/newbot`, copy the token. Open your new bot and press *Start*.
5. Copy `.env.example` to `.env` and paste the Alpaca keys and Telegram token. Then:
   ```
   python -m qulla telegram-id      # prints your chat id; paste it into .env
   python -m qulla telegram-test    # you should get a message
   ```
6. **First real scan** (the first run downloads ~1 year of history for every US stock and takes several minutes):
   ```
   python -m qulla scan
   ```
7. **Run it every day:** leave this running on a computer that stays on during market hours:
   ```
   python -m qulla run
   ```

## Other commands

```
python -m qulla status                     # positions, equity, closed-trade stats
python -m qulla backtest --start 2024-01-01 --minute   # replays every entry on real 1-minute bars
python -m qulla replay --start 2026-09-01             # rehearses the live bot on past days, minute by minute
python -m qulla once evening_scan          # run any single job now
python -m pytest -q                        # rule tests
```

## Settings

Everything is in `config.yaml`, with a comment on each number saying whether it is his rule or our approximation. Most important:

- `mode`: `paper` (default), `alerts` (no broker, tracks a virtual account and tells you what to do), `live` (real orders; also needs `allow_live: true`).
- `account.risk_per_trade_pct`: 0.5 (his usual). Max position 30% of the account.
- `exits.trail_ma`: 10 (his beginner rule), 20, or `auto`.

## Honest limits

- His real edge includes judgement built over 10+ years. Code approximates "tight" and "orderly" with numbers.
- Expect a 25-35% win rate and long losing streaks. That is normal for this style.
- **Run `backtest --minute` before trusting anything.** Daily bars can't tell whether a tight low-of-day stop survives the rest of the day, and on 9 years of real daily data the answer swings from +128%/yr (optimistic) to a large loss (harsh). Only real 1-minute bars settle it; `--minute` replays every entry exactly as the live bot would, using Alpaca's free minute data.
- Free Alpaca data uses the IEX feed intraday: prices are fine, volumes are a slice of the market. The EP volume check compares IEX to IEX, so the ratio stays fair.
- Earnings dates come from Nasdaq's free public calendar. If it is unreachable, the bot says so and trades without that filter.
- EP quality checks are price and volume only; it cannot judge earnings growth or the size of the beat like he does.
- Not implemented: his VWAP-fail and first-red-candle short entries, the long bounce after a parabolic crash, and adding margin in strong markets.
- This is software, not financial advice.
