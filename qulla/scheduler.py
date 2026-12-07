"""Runs the engine on New York market time, every trading day, until stopped."""
from __future__ import annotations

import logging
import time
import traceback
from datetime import datetime, timedelta

from .engine import ET, Engine, _hm

log = logging.getLogger("qulla")


def _at(now: datetime, hhmm: str) -> datetime:
    h, m = _hm(hhmm)
    return now.replace(hour=h, minute=m, second=0, microsecond=0)


def day_plan(cfg, now: datetime, close: datetime) -> dict:
    """Job times for one session. End-of-day work is tied to the real close (13:00 on half days)."""
    sc = cfg["schedule"]
    ep = _at(now, "09:30") + timedelta(minutes=cfg["episodic_pivot"]["first_minutes"] + 1)
    eod = close - timedelta(minutes=sc["eod_minutes_before_close"])
    return {
        "jobs": [("premarket_brief", _at(now, sc["premarket_brief"]), close),
                 ("open_setup", _at(now, sc["open_setup"]), close),
                 ("ep_scan", ep, ep + timedelta(minutes=60)),
                 ("eod_manage", eod, close),
                 ("evening_scan", max(_at(now, sc["evening_scan"]), close + timedelta(minutes=30)),
                  now.replace(hour=23, minute=59, second=59))],
        "poll_start": _at(now, cfg["entry"]["window_start"]),
        "poll_end": close - timedelta(minutes=cfg["entry"]["stop_entries_minutes_before_close"]),
    }


def run_daemon(engine: Engine, until: str | None = None) -> None:
    """Runs forever, or (on GitHub) until `until` New York time, then saves and exits."""
    cfg = engine.cfg
    closes: dict = {}
    last_alert: dict = {}
    last_poll = 0.0
    start = datetime.now(ET)
    if until:
        if engine.data.session_close(start.date()) is None:
            print("Market closed today - nothing to do.")
            return
        if start >= _at(start, until):
            print(f"Already past {until} New York time - nothing to do.")
            return
        late = _at(start, cfg["schedule"]["open_setup"]) + timedelta(minutes=10)
        if start > late and engine.state["jobs_done"].get("open_setup") != str(start.date()):
            engine.notify.send(f"Heads up: the bot started late ({start:%H:%M} New York time), probably a GitHub "
                               f"scheduling delay. It will arm today's setups now.", silent=True)
    else:
        engine.notify.send(f"Qulla bot started ({cfg['mode']} mode, broker: {engine.broker.name}).", silent=True)
    while True:
        try:
            now = datetime.now(ET)
            if until and now >= _at(now, until):
                engine.save()
                print(f"Reached {until} New York time - state saved, exiting.")
                return
            d = now.date()
            if d not in closes:
                closes[d] = engine.data.session_close(d)
            close = closes[d]
            if close is not None:
                plan = day_plan(cfg, now, close)
                done = engine.state["jobs_done"]
                for name, start, end in plan["jobs"]:
                    if done.get(name) != str(d) and start <= now < end:
                        log.info("running %s", name)
                        done[name] = str(d)
                        engine.save()
                        getattr(engine, name)()
                if plan["poll_start"] <= now <= plan["poll_end"] and time.time() - last_poll >= cfg["schedule"]["poll_seconds"]:
                    if done.get("open_setup") != str(d):   # started late: arm first
                        done["open_setup"] = str(d)
                        engine.open_setup()
                    last_poll = time.time()
                    engine.poll()
            time.sleep(10)
        except KeyboardInterrupt:
            engine.notify.send("Qulla bot stopped.", silent=True)
            raise
        except Exception as e:
            log.error("error: %s", e)
            key = str(e)[:120]
            if time.time() - last_alert.get(key, 0) > 1800:      # one message per problem per 30 minutes
                last_alert[key] = time.time()
                engine.notify.send(f"Bot error (it keeps running): {e}\n{traceback.format_exc()[-600:]}", silent=True)
            time.sleep(30)
