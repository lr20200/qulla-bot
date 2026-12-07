"""End-to-end demo on a FAKE market: scan, a simulated trading day, and a backtest.
Nothing here says anything about real-market performance; it shows the machinery works."""
from __future__ import annotations

import copy
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

from .backtest import run_backtest, save_report
from .broker import VirtualBroker
from .data import ET, SyntheticData, make_intraday_path
from .engine import Engine
from .notify import Notifier


class FakeClock:
    def __init__(self, t: datetime):
        self.t = t

    def __call__(self):
        return self.t


def run_demo(cfg) -> dict:
    cfg = copy.deepcopy(cfg)
    tmp = Path(tempfile.mkdtemp(prefix="qulla_demo_"))
    cfg["paths"]["state"] = str(tmp / "state.json")
    cfg["notify"]["telegram"] = False
    cfg["mode"] = "alerts"
    print("=" * 70)
    print("DEMO on a synthetic market (fake prices). No keys, no orders.")
    print("=" * 70)

    data = SyntheticData(n_symbols=250, days=700, seed=11)
    scan_day = data.dates[-1].date()
    clock = FakeClock(datetime.combine(scan_day, datetime.min.time(), ET).replace(hour=16, minute=30))
    eng = Engine(cfg, data, None, Notifier(cfg, dry=True), state={}, clock=clock)
    eng.broker = VirtualBroker(eng.state, cfg["account"]["virtual_starting_equity"])

    # 1. evening scan
    eng.evening_scan()

    # 2. next trading day, simulated minute by minute
    day = scan_day + timedelta(days=3 if scan_day.weekday() == 4 else 1)
    sc = eng.state["scan"]
    for b in sc["breakouts"][:3]:
        pv = b["pivot"]
        data.set_intraday(b["symbol"], make_intraday_path(pv * 0.99, pv * 1.07, pv * 0.975, pv * 1.06, 2e6, day))
    for p in sc["parabolics"][:2]:
        o = p["last_close"] * 1.02
        data.set_intraday(p["symbol"], make_intraday_path(o, o * 1.04, o * 0.85, o * 0.87, 5e6, day, up_first=True))
    t = datetime.combine(day, datetime.min.time(), ET).replace(hour=9, minute=35)
    clock.t, data.now = t, t
    eng.open_setup()
    while clock.t.hour < 16:
        clock.t += timedelta(minutes=1)
        data.now = clock.t
        if clock.t.strftime("%H:%M") == "15:44":
            eng.eod_manage()
        if "09:36" <= clock.t.strftime("%H:%M") <= "15:55":
            eng.poll()
    print(eng.status_text())

    # 3. backtest on the fake history
    res = run_backtest(data.panel, cfg, setups=("breakout", "parabolic"))
    save_report(res, tmp / "backtest", "Synthetic market - machinery check only")
    st = res["stats"]
    print(f"\nBacktest machinery check: {st.get('trades', 0)} simulated trades on FAKE prices, report written.")
    print("The fake market's profit or loss means nothing. Run `python -m qulla backtest` for real data.")
    print(f"\nDemo files: {tmp}")
    return {"engine": eng, "backtest": res, "dir": tmp}
