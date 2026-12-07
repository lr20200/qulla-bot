# Running Qulla Bot on GitHub (no Python needed)

Everything below is done in a web browser. About 20 minutes.

GitHub runs the bot for you every weekday: it starts before the open, trades until the close, runs the evening scan, and sends everything to Telegram. Your own computer can be off.

## Before you start: three free accounts

1. **GitHub**: sign up at github.com.
2. **Alpaca paper trading**: sign up at alpaca.markets. In the dashboard switch to *Paper Trading*, then *API Keys* > *Generate New Keys*. Copy the **Key** and the **Secret** (the secret is shown once).
3. **Telegram bot**: in Telegram, open `@BotFather`, send `/newbot`, pick a name, and copy the **token** it gives you.

## Step 1: Find your Telegram chat ID (in a browser)

1. Open your new bot in Telegram, press **Start**, and send it any message, e.g. `hi`.
2. In a browser, open this address with your token pasted in (keep the word `bot` in front):
   `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates`
3. Find `"chat":{"id":` followed by a number. That number is your **chat ID**.
   - Empty page (`"result":[]`)? Send the bot another message and refresh.

## Step 2: Create the repository

1. Go to **github.com/new**.
2. Name: `qulla-bot`. Choose **Public** (GitHub Actions are free and unlimited on public repositories; a private one runs out of free minutes in about a week of trading days).
3. Click **Create repository**.

A public repository shows the code and the run logs. Your keys stay hidden in Secrets (step 4), and the bot keeps trades and positions out of the logs. They only go to Telegram.

## Step 3: Upload the files

1. Unzip `qullabot.zip` on your computer.
2. On the new repository page, click **uploading an existing file**.
3. Open the unzipped `qullabot` folder, select **everything inside it**, and drag it onto the page.
   - The `.github` folder is hidden by default. Show it first: on a Mac press **Cmd + Shift + .** in Finder; on Windows, File Explorer > **View** > **Show** > **Hidden items**.
4. Click **Commit changes**.
5. Check that the repository now shows a `.github` folder. If it doesn't, see "If the .github folder didn't upload" below.

## Step 4: Add your four secrets

1. In the repository: **Settings** > **Secrets and variables** > **Actions** > **New repository secret**.
2. Add these four, one at a time (names must match exactly):

| Name | Value |
| --- | --- |
| `ALPACA_API_KEY` | your Alpaca paper Key |
| `ALPACA_SECRET_KEY` | your Alpaca paper Secret |
| `TELEGRAM_BOT_TOKEN` | the token from BotFather |
| `TELEGRAM_CHAT_ID` | the number from step 1 |

## Step 5: Turn on Actions and test

1. Open the **Actions** tab. If GitHub asks, click **I understand my workflows, go ahead and enable them**.
2. Click **Manual tasks** (left side) > **Run workflow** > task `telegram-test` > **Run workflow**.
3. After about a minute it should show a green tick, and Telegram gets a test message.

## Step 6: Run the first scan

1. **Manual tasks** > **Run workflow** > task `scan`.
2. The first scan downloads about a year of history for every US stock, so it takes 10-20 minutes. Later scans take a few minutes.
3. You get the market filter status and the watchlist on Telegram.

From now on, **Trading day** runs by itself every weekday. You don't need to do anything else.

## Day to day

- **Telegram** is where everything shows up: morning brief, entries, exits, evening scan.
- **Status**: Manual tasks > `status` sends open positions and results to Telegram.
- **Backtest (do this first)**: Manual tasks > `backtest`, start date e.g. `2024-01-01`. It replays every entry on real 1-minute bars; the summary arrives on Telegram, and the full report is under **backtest-report** at the bottom of the run's page. The first run downloads minute bars and can take 1-3 hours; later runs reuse them.
- **Replay**: Manual tasks > `replay` rehearses the live bot on the last 60 trading days (or from the start date you give) and sends the result to Telegram.
- **Change a setting**: open `config.yaml` in the repository, click the pencil icon, edit, **Commit changes**. It applies from the next run.
- **Stop the bot**: Actions > Trading day > **...** > **Disable workflow**.

## Good to know

- **Start times**: GitHub can start scheduled runs late when it's busy. The bot starts at 9:00 New York time in summer and 8:00 in winter to leave a buffer. If a run still starts late, the bot tells you on Telegram and arms that day's setups as soon as it starts.
- **60-day rule**: GitHub pauses scheduled workflows in a public repository after 60 days with no changes. It emails you first. Click **Enable workflow** on the Actions tab, or make any small edit to the repository now and then.
- **Memory**: the bot's memory (positions, plans, price history) is saved between runs. If it is ever lost, the bot rebuilds its open positions from Alpaca and tells you.

## Giving it to a friend

The friend gets their own copy, with their own Alpaca and Telegram accounts:

1. In your repository: **Settings** > **General** > tick **Template repository**.
2. Your friend opens your repository page and clicks **Use this template** > **Create a new repository** (Public).
3. They do steps 4-6 above with their own keys.

If they only want your alerts, not their own bot: create a Telegram group with your friend and the bot, find the group's chat ID with step 1 (it starts with `-`), and use that as `TELEGRAM_CHAT_ID`.

## If the .github folder didn't upload

Create the two files by hand:

1. In the repository: **Add file** > **Create new file**.
2. In the name box, type `.github/workflows/trading-day.yml`. The slashes create the folders.
3. Open `trading-day.yml` from the unzipped folder in a text editor, copy everything, paste it in, and click **Commit changes**.
4. Repeat for `.github/workflows/manual.yml`.
