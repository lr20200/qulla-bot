"""Rehearsal: runs the real live engine through past trading days, minute by minute.

Every job runs at its real time (9:35 opening range, 9:46 EPs, a poll every minute,
end-of-day exits, the evening scan) against historical data, with a virtual broker.
Use it to see exactly what the bot would have done, and to check that the live
engine and the backtest agree.

  python -m qulla replay --start 2026-06-01 --end 2026-09-30     (real Alpaca minute bars)
"""
from __future__ import annotations

import copy
import logging
from datetime import date, datetime

import pandas as pd

from .broker import VirtualBroker
from .data import ET
from .engine import Engine
from .notify import Notifier

log = logging.getLogger("qulla")


class ReplayData:
    """Market data as it looked at `self.now`: no peeking past the current minute."""

    def __init__(self, frames: dict[str, pd.DataFrame], minutes, index_sym: str = "QQQ"):
        self.f = frames
        self.m = minutes
        self.cal = frames[index_sym].index
        self.index_sym = index_sym
        self.now: datetime | None = None
        self._bars: dict = {}
        self.focus: set | None = None       # symbols with minute data today (None = all)

    # ---- what is known now
    def _known_until(self) -> pd.Timestamp:
        today = pd.Timestamp(self.now.date())
        return today if (self.now.hour, self.now.minute) >= (16, 15) else today - pd.Timedelta(days=1)

    def universe(self):
        return [s for s in self.f if s != self.index_sym]

    def daily_panel_cached(self, symbols, days, feed=None):
        k = self._known_until()
        out = {}
        for s in symbols:
            d = self.f.get(s)
            if d is not None:
                d = d[d.index <= k]
                if len(d):
                    out[s] = d.iloc[-int(days * 1.2):]
        return out

    def daily_bars(self, symbols, start, end=None, feed=None):
        k = self._known_until()
        hi = min(pd.Timestamp(end), k) if end is not None else k
        return {s: self.f[s][(self.f[s].index >= pd.Timestamp(start)) & (self.f[s].index <= hi)]
                for s in symbols if s in self.f}

    def _day_bars(self, s, day: date):
        key = (s, day)
        if key not in self._bars:
            d = self.f.get(s)
            ts = pd.Timestamp(day)
            if d is None or ts not in d.index:
                self._bars[key] = None
            else:
                row = d.loc[ts, ["open", "high", "low", "close", "volume"]].to_numpy(float)
                self._bars[key] = self.m.get(s, ts, row)
        return self._bars[key]

    def _done_minutes(self) -> int:
        open_ = self.now.replace(hour=9, minute=30, second=0, microsecond=0)
        return int(max(0, min(390, (self.now - open_).total_seconds() // 60)))

    def intraday_bars(self, symbols, start, end=None, minutes=1, feed=None):
        day = start.date()
        t0 = datetime.combine(day, datetime.min.time(), ET).replace(hour=9, minute=30)
        upto = self._done_minutes() if day == self.now.date() else 390
        out = {}
        for s in symbols:
            b = self._day_bars(s, day)
            if b is None:
                continue
            idx = pd.date_range(t0, periods=390, freq="1min")
            df = pd.DataFrame(b, index=idx, columns=["open", "high", "low", "close", "volume"]).iloc[:upto]
            df = df[(df.index >= start) & ((df.index < end) if end is not None else True)]
            if len(df):
                out[s] = df
        return out

    def snapshots(self, symbols, feed=None):
        day = self.now.date()
        j = self._done_minutes()
        if j == 0:
            return {}
        out = {}
        ts = pd.Timestamp(day)
        for s in symbols:
            if self.focus is not None and s not in self.focus:
                d = self.f.get(s)        # not in play today: the open is all the morning gap check needs
                if d is not None and ts in d.index:
                    o = float(d.at[ts, "open"])
                    out[s] = {"price": o, "open": o, "high": o, "low": o, "volume": 0.0, "prev_close": None,
                              "time": self.now, "bar_open": o, "bar_high": o, "bar_low": o}
                continue
            b = self._day_bars(s, day)
            if b is None:
                continue
            d = self.f[s]
            prev = d[d.index < pd.Timestamp(day)]
            b = b[:j]
            out[s] = {"price": float(b[-1, 3]), "open": float(b[0, 0]), "high": float(b[:, 1].max()),
                      "low": float(b[:, 2].min()), "volume": float(b[:, 4].sum()),
                      "prev_close": float(prev["close"].iloc[-1]) if len(prev) else None, "time": self.now,
                      "bar_open": float(b[-1, 0]), "bar_high": float(b[-1, 1]), "bar_low": float(b[-1, 2])}
        return out

    def news_headlines(self, symbols, since):
        return {}

    def asset_info(self, symbols):
        return {s: {"shortable": True, "easy_to_borrow": True} for s in symbols}

    def trading_days(self, start, end):
        return [d.date() for d in self.cal if start <= d.date() <= end]

    def session_close(self, d):
        return datetime.combine(d, datetime.min.time(), ET).replace(hour=16) if pd.Timestamp(d) in self.cal else None


def run_replay(frames, cfg, start, end, minutes, starting_equity: float = 100_000, progress=False) -> Engine:
    """Runs the live engine day by day, minute by minute. Returns the engine (state, trades)."""
    cfg = copy.deepcopy(cfg)
    cfg["mode"] = "alerts"
    cfg["notify"]["telegram"] = False
    cfg["notify"]["console"] = False
    data = ReplayData(frames, minutes, cfg["regime"]["index"])
    days = [d.date() for d in data.cal if pd.Timestamp(start) <= d <= pd.Timestamp(end)]
    clock = {"t": None}
    eng = Engine(cfg, data, None, Notifier(cfg, dry=True), state={}, clock=lambda: clock["t"])
    eng.broker = VirtualBroker(eng.state, starting_equity)
    eng.save = lambda: None                      # replay keeps state in memory

    def at(d, hh, mm):
        clock["t"] = data.now = datetime.combine(d, datetime.min.time(), ET).replace(hour=hh, minute=mm)

    first_prev = eng.prev_trading_day(days[0])
    at(first_prev, 16, 30)
    eng.evening_scan()
    eod = 16 * 60 - cfg["schedule"]["eod_minutes_before_close"]
    stop_new = 16 * 60 - cfg["entry"]["stop_entries_minutes_before_close"]
    ep_minute = 9 * 60 + 30 + cfg["episodic_pivot"]["first_minutes"] + 1
    equity = []
    gap_min = cfg["episodic_pivot"]["min_gap_pct"]
    for n, d in enumerate(days):
        at(d, 9, 35)
        sc = eng.state.get("scan") or {}
        focus = {b["symbol"] for b in sc.get("breakouts", [])} | {p["symbol"] for p in sc.get("parabolics", [])}
        focus |= set(eng.state["positions"])
        ts = pd.Timestamp(d)
        for s, info in (sc.get("liquid") or {}).items():
            f = frames.get(s)
            if f is not None and ts in f.index and info["prev_close"] and \
                    (f.at[ts, "open"] / info["prev_close"] - 1) * 100 >= gap_min:
                focus.add(s)
        data.focus = focus
        if hasattr(minutes, "prefetch"):
            minutes.prefetch(sorted(focus), ts)
        eng.open_setup()
        for m in range(9 * 60 + 36, 16 * 60):
            at(d, m // 60, m % 60)
            if m == ep_minute:
                eng.ep_scan()
            if m == eod:
                eng.eod_manage()
            if m <= stop_new or eng.state["positions"]:
                eng.poll()
        at(d, 16, 30)
        eng.evening_scan()
        px = {s: float(frames[s].loc[pd.Timestamp(d), "close"]) for s in eng.broker.s["positions"]
              if pd.Timestamp(d) in frames[s].index}
        equity.append((pd.Timestamp(d), eng.broker.equity(px)))
        if progress and n % 20 == 0:
            log.info("replayed %s  equity %.0f  open %d  closed %d", d, equity[-1][1],
                     len(eng.state["positions"]), len(eng.state["closed"]))
    eng.replay_equity = pd.Series(dict(equity))
    return eng
