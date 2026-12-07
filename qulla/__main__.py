"""Command line: python -m qulla <command>

  demo            run everything on a fake market (no keys needed)
  scan            tonight's scan: regime + breakout/parabolic watchlists
  run             run automatically every trading day (leave it running)
  once JOB        run one job now: premarket_brief | open_setup | ep_scan | poll | eod_manage | evening_scan
  backtest        test the rules on years of real daily data (--minute: replay entries on real 1-minute bars)
  replay          rehearse the live engine on past days, minute by minute (--start, --end)
  status          open positions, equity and closed-trade stats
  telegram-test   send a test message
  telegram-id     find your Telegram chat id
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import date, timedelta

from .config import load_config


def build(cfg, provider=None, dry=False):
    from .broker import AlpacaBroker, VirtualBroker
    from .engine import Engine
    from .notify import Notifier
    if provider is None:
        from .data import AlpacaData
        provider = AlpacaData(cfg)
    from .earnings import EarningsCalendar
    notifier = Notifier(cfg, dry=dry)
    eng = Engine(cfg, provider, None, notifier, earnings=EarningsCalendar(cfg["paths"]["cache"]))
    if cfg["mode"] in ("paper", "live") and not dry:
        eng.broker = AlpacaBroker(cfg)
    else:
        eng.broker = VirtualBroker(eng.state, cfg["account"]["virtual_starting_equity"])
    return eng


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qulla", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command")
    ap.add_argument("job", nargs="?")
    ap.add_argument("--config")
    ap.add_argument("--dry", action="store_true", help="no orders, no Telegram")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--setups", default="breakout,ep,parabolic")
    ap.add_argument("--max-symbols", type=int, default=0, help="backtest on the N most liquid symbols")
    ap.add_argument("--minute", action="store_true", help="backtest: replay every entry on real 1-minute bars")
    ap.add_argument("--until", default=None, help="run: stop at this New York time (HH:MM), for GitHub Actions")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        cfg["notify"]["console"] = False   # GitHub logs of a public repo are public: keep trades out of them
    cmd = args.command

    if cmd == "demo":
        from .demo import run_demo
        run_demo(cfg)
    elif cmd == "scan":
        eng = build(cfg, dry=args.dry)
        eng.evening_scan()
    elif cmd == "run":
        from .scheduler import run_daemon
        run_daemon(build(cfg, dry=args.dry), until=args.until)
    elif cmd == "once":
        if args.job not in ("premarket_brief", "open_setup", "ep_scan", "poll", "eod_manage", "evening_scan"):
            sys.exit("once needs a job name: premarket_brief | open_setup | ep_scan | poll | eod_manage | evening_scan")
        eng = build(cfg, dry=args.dry)
        getattr(eng, args.job)()
        eng.save()
    elif cmd == "status":
        eng = build(cfg)                      # read-only: shows the real paper account
        if os.environ.get("GITHUB_ACTIONS") == "true":
            eng.notify.send(eng.status_text())    # to Telegram, not the public log
        else:
            print(eng.status_text())
    elif cmd == "backtest":
        import pickle
        from pathlib import Path
        from .backtest import run_both, save_report
        from .data import AlpacaData
        prov = AlpacaData(cfg)
        end = date.fromisoformat(args.end) if args.end else date.today()
        start = date.fromisoformat(args.start) if args.start else end - timedelta(days=365 * 3)
        cache = Path(cfg["paths"]["cache"]) / f"backtest_{start}_{end}.pkl"
        if cache.exists():
            frames = pickle.loads(cache.read_bytes())
        else:
            syms = prov.universe()
            print(f"Downloading {len(syms)} symbols of daily history (several minutes, cached afterwards)...")
            frames = prov.daily_bars(syms + [cfg["regime"]["index"]], start - timedelta(days=400), end)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps(frames))
        if args.max_symbols:
            liq = sorted(((float((f["close"] * f["volume"]).tail(60).mean()), s) for s, f in frames.items()
                          if s != cfg["regime"]["index"]), reverse=True)
            keep = {s for _, s in liq[: args.max_symbols]} | {cfg["regime"]["index"]}
            frames = {s: f for s, f in frames.items() if s in keep}
        setups = tuple(args.setups.split(","))
        both = run_both(frames, cfg, start, end, setups=setups)
        if args.minute:
            from .backtest import run_backtest
            from .intraday import AlpacaMinutes
            print("Replaying entries on real 1-minute bars (first run downloads them; cached afterwards)...")
            both["minute"] = run_backtest(frames, cfg, start, end, setups=setups,
                                          minutes=AlpacaMinutes(prov, cfg["paths"]["cache"], cfg["data"]["daily_feed"]))
        for kind, res in both.items():
            out = save_report(res, f"{cfg['paths']['reports']}/backtest_{start}_{end}/{kind}",
                              f"Qullamaggie rules ({kind}), {start} to {end}")
            print(f"\n{kind.upper()} (report: {out})")
            print(json.dumps(res["stats"], indent=2))
        print("\nDaily-bar runs bracket the truth; the 'minute' run (real 1-minute bars) is the one to trust. "
              "Survivorship bias: only stocks listed today are included, which flatters every number.")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            from .notify import Notifier
            Notifier(cfg).send("BACKTEST " + ", ".join(
                f"{k}: {r['stats'].get('cagr_pct')}%/yr, max DD {r['stats'].get('max_drawdown_pct')}%, "
                f"{r['stats'].get('trades')} trades, {r['stats'].get('expectancy_r')}R avg" for k, r in both.items()))
    elif cmd == "replay":
        from .data import AlpacaData
        from .intraday import AlpacaMinutes
        from .replay import run_replay
        prov = AlpacaData(cfg)
        end = date.fromisoformat(args.end) if args.end else date.today() - timedelta(days=1)
        start = date.fromisoformat(args.start) if args.start else end - timedelta(days=60)
        syms = prov.universe()
        print(f"Downloading daily history for {len(syms)} symbols...")
        frames = prov.daily_bars(syms + [cfg["regime"]["index"]], start - timedelta(days=500), end)
        eng = run_replay(frames, cfg, start, end, AlpacaMinutes(prov, cfg["paths"]["cache"], cfg["data"]["daily_feed"]),
                         progress=True)
        tr = eng.trade_results()
        eq = eng.replay_equity
        msg = (f"REPLAY {start} to {end}: {len(tr)} closed trades, "
               f"win rate {sum(t['r'] > 0 for t in tr) / max(len(tr), 1):.0%}, total {sum(t['r'] for t in tr):+.1f}R, "
               f"equity ${eq.iloc[-1]:,.0f} (from $100,000)")
        print(msg)
        for c in eng.state["closed"]:
            print(f"  {c['entry_date']} -> {c['exit_date']}  {c['symbol']:6} {c['setup']:16} {c['reason']:18} {c['r']:+.2f}R")
        if os.environ.get("GITHUB_ACTIONS") == "true":
            from .notify import Notifier
            Notifier(cfg).send(msg)
    elif cmd == "telegram-test":
        from .notify import Notifier
        n = Notifier(cfg)
        if not n.telegram:
            sys.exit("Telegram not configured: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env")
        n.send("Qulla bot test message: Telegram alerts are working.")
    elif cmd == "telegram-id":
        from .notify import find_chat_id
        find_chat_id()
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
