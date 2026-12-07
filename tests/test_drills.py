"""Failure drills: what happens when the outside world misbehaves mid-day."""
import json
from datetime import datetime, timedelta

import pytest

from qulla.broker import VirtualBroker
from qulla.config import load_config
from qulla.data import ET, SyntheticData, make_intraday_path
from qulla.demo import FakeClock
from qulla.engine import Engine
from qulla.notify import Notifier


@pytest.fixture()
def setup(tmp_path):
    cfg = load_config(overrides={"notify": {"telegram": False, "console": False}, "mode": "alerts"})
    cfg["paths"]["state"] = str(tmp_path / "state.json")
    data = SyntheticData(n_symbols=60, days=400, seed=3)
    clock = FakeClock(datetime.combine(data.dates[-1].date(), datetime.min.time(), ET).replace(hour=16, minute=30))
    eng = Engine(cfg, data, None, Notifier(cfg, dry=True), state={}, clock=clock)
    eng.broker = VirtualBroker(eng.state, 100_000)
    eng.evening_scan()
    day = clock.t.date() + timedelta(days=3)
    pv = next(b for b in eng.state["scan"]["breakouts"] if b["symbol"] == "BRKOUT")["pivot"]
    data.set_intraday("BRKOUT", make_intraday_path(pv * 0.99, pv * 1.06, pv * 0.98, pv * 1.05, 2e6, day))
    return cfg, data, clock, eng, day


def run_until(eng, data, clock, day, hhmm, start="09:35"):
    h, m = map(int, start.split(":"))
    clock.t = data.now = datetime.combine(day, datetime.min.time(), ET).replace(hour=h, minute=m)
    if start == "09:35":
        eng.open_setup()
    while clock.t.strftime("%H:%M") < hhmm:
        clock.t += timedelta(minutes=1)
        data.now = clock.t
        eng.poll()


def test_rejected_order_is_reported_once_and_not_retried(setup):
    cfg, data, clock, eng, day = setup
    calls = {"n": 0}

    def reject(*a, **k):
        calls["n"] += 1
        raise RuntimeError("asset not shortable / insufficient buying power")
    eng.broker.enter = reject
    run_until(eng, data, clock, day, "15:00")
    assert calls["n"] == 1
    assert eng.state["plans"]["BRKOUT"]["status"] == "rejected"
    assert sum("rejected" in m for m in eng.notify.sent) == 1


def test_failed_stop_is_retried_and_position_still_protected(setup):
    cfg, data, clock, eng, day = setup
    real = eng.broker.place_stop
    fails = {"n": 0}

    def flaky(*a, **k):
        if fails["n"] < 3:
            fails["n"] += 1
            raise ConnectionError("timeout")
        return real(*a, **k)
    eng.broker.place_stop = flaky
    run_until(eng, data, clock, day, "15:00")
    assert "BRKOUT" in eng.state["positions"]
    assert eng.broker.open_stop_orders("BRKOUT"), "stop must exist after retries"
    assert any("stop order failed" in m for m in eng.notify.sent)


def test_restart_mid_day_resumes_from_saved_state(setup):
    cfg, data, clock, eng, day = setup
    run_until(eng, data, clock, day, "10:00")
    eng.save()
    saved = json.loads(open(cfg["paths"]["state"]).read())
    eng2 = Engine(cfg, data, None, Notifier(cfg, dry=True), state=saved, clock=clock)
    eng2.broker = VirtualBroker(eng2.state, 100_000)
    run_until(eng2, data, clock, day, "15:00", start="10:00")
    assert "BRKOUT" in eng2.state["positions"] or any(c["symbol"] == "BRKOUT" for c in eng2.state["closed"])


def test_data_outage_does_not_crash_a_poll(setup):
    cfg, data, clock, eng, day = setup
    real = data.snapshots
    data.snapshots = lambda *a, **k: {}
    run_until(eng, data, clock, day, "10:30")          # an hour of empty data: no trades, no crash
    assert not eng.state["positions"]
    data.snapshots = real
    run_until(eng, data, clock, day, "15:00", start="10:30")
    assert "BRKOUT" in eng.state["positions"] or eng.state["plans"]["BRKOUT"]["status"] != "armed"


def test_missing_index_data_raises_catchable_error(setup):
    cfg, data, clock, eng, day = setup
    data.panel.pop("QQQ")
    with pytest.raises(RuntimeError):
        eng.evening_scan()


def test_halted_stock_is_skipped_quietly(setup):
    cfg, data, clock, eng, day = setup
    data.today_intraday.pop("BRKOUT", None)             # no prices at all today (halted)
    run_until(eng, data, clock, day, "12:00")
    assert "BRKOUT" not in eng.state["plans"] and not eng.state["positions"]   # no opening range: never armed


def test_telegram_failure_never_raises(monkeypatch, tmp_path):
    import requests
    cfg = load_config(overrides={"notify": {"telegram": True, "console": False}})
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x"); monkeypatch.setenv("TELEGRAM_CHAT_ID", "1")
    monkeypatch.setattr("time.sleep", lambda s: None)
    def down(*a, **k):
        raise requests.ConnectionError("telegram down")
    monkeypatch.setattr(requests, "post", down)
    Notifier(cfg).send("hello")     # must not raise
