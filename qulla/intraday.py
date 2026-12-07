"""Minute-by-minute entry simulation: the live engine's rules replayed on 1-minute bars.

Daily bars can't say whether the day's low came before or after an entry, which
decides whether a tight low-of-day stop survives. This module answers it with
minute bars, using exactly the live rules:
  - opening range = first N minutes; breakout trigger = max(pivot, ORH)
  - EP: checked at 9:30 + 15 min; if already above the 5-min high, wait for a new high of day
  - parabolic short trigger = opening range low
  - the bot polls once a minute: it fills at the close of the first minute beyond the trigger
  - stop = low (high) of day at that moment; skipped if wider than 1 ADR
  - stopped out the same day if any later minute crosses the stop

Minute sources: `AlpacaMinutes` (real bars, for your own runs) and `RandomPathMinutes`
(paths drawn through each real day's open/high/low/close, for testing without intraday data).
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("qulla")


@dataclass
class Entry:
    minute: int          # minutes after 9:30 when it filled
    fill: float
    stop: float
    stopped: bool        # stop hit later the same day
    exit: float | None   # same-day exit price if stopped


def simulate_entry(bars: np.ndarray, kind: str, adr: float, cfg, pivot: float | None = None,
                   avg_day_volume: float | None = None) -> Entry | None:
    """bars: (minutes, 5) array of open, high, low, close, volume for the regular session."""
    if bars is None or len(bars) < 30:
        return None
    o, h, l, c, v = bars.T
    n = cfg["entry"]["opening_range_minutes"]
    orh, orl = h[:n].max(), l[:n].min()
    side = -1 if kind == "parabolic" else 1
    start = n
    if kind == "breakout":
        trigger = max(pivot, orh)
    elif kind == "ep":
        m = cfg["episodic_pivot"]["first_minutes"]
        if avg_day_volume:                                   # real volume: his heavy-early-volume rule
            if v[:m].sum() < cfg["episodic_pivot"]["min_volume_vs_avg_day"] * avg_day_volume:
                return None
        start = m + 1
        trigger = h[:start].max() if c[m] > orh else orh     # already extended: wait for a new high
    else:
        trigger = orl
    max_w = cfg["entry"]["max_stop_adr_multiple"] * adr / 100
    for j in range(start, len(bars)):
        if side > 0 and c[j] >= trigger:
            lod = l[: j + 1].min()
            fill = c[j]
            if lod <= 0 or fill / lod - 1 > max_w:
                return None                                  # stop wider than ADR: his rule says skip
            stop = lod - 0.01
            later = np.flatnonzero(l[j + 1:] <= stop)
            if len(later):
                k = j + 1 + later[0]
                return Entry(j, fill, stop, True, min(o[k], stop))
            return Entry(j, fill, stop, False, None)
        if side < 0 and c[j] <= trigger:
            hod = h[: j + 1].max()
            fill = c[j]
            if hod / fill - 1 > max_w:
                return None
            stop = hod + 0.01
            later = np.flatnonzero(h[j + 1:] >= stop)
            if len(later):
                k = j + 1 + later[0]
                return Entry(j, fill, stop, True, max(o[k], stop))
            return Entry(j, fill, stop, False, None)
    return None


class RandomPathMinutes:
    """390 one-minute bars per day on a random path that matches the real day's open, high, low and
    close. Volatility is U-shaped (busiest at the open and close, as in real markets), so the day's
    high and low land where they typically do. The path has no intraday momentum: this is the
    "no intraday edge" baseline, not a substitute for real minute bars."""
    real_volume = False

    def __init__(self, seed: int = 0, ticks_per_minute: int = 4):
        self.seed = seed
        self.tpm = ticks_per_minute
        T = 390 * ticks_per_minute
        t = np.arange(T) / ticks_per_minute
        var = 1 + 4 * np.exp(-t / 30) + 2 * np.exp(-(390 - t) / 30)     # U-shaped variance
        self.sd = np.sqrt(var / var.mean())
        self.prof = (1 + 2.5 * np.exp(-np.arange(390) / 25) + 1.2 * np.exp(-(389 - np.arange(390)) / 25))

    def prefetch(self, symbols, day):
        pass

    def get(self, symbol: str, day, row) -> np.ndarray | None:
        o, h, l, c, v = row
        if not (h >= max(o, c) and l <= min(o, c) and l > 0) or h <= l:
            return None
        import zlib
        self.rng = np.random.default_rng([self.seed, zlib.crc32(str(symbol).encode()),
                                          int(pd.Timestamp(day).toordinal()) if day is not None else 0])
        T = len(self.sd)
        w = np.concatenate([[0.0], np.cumsum(self.rng.normal(0, 1, T - 1) * self.sd[1:])])
        x = w - np.arange(T) / (T - 1) * w[-1]                       # bridge: starts and ends at 0
        x = np.log(o) + (np.log(c) - np.log(o)) * np.arange(T) / (T - 1) + x
        top, bot = np.log(max(o, c)), np.log(min(o, c))
        hi, lo = x.max(), x.min()
        up, dn = x > top, x < bot
        if hi > top:
            x[up] = top + (x[up] - top) * (np.log(h) - top) / (hi - top)   # stretch so the high is the real high
        else:
            x[int(self.rng.integers(1, T - 1))] = np.log(h)
        if lo < bot:
            x[dn] = bot + (x[dn] - bot) * (bot - np.log(l)) / (bot - lo)
        else:
            x[int(self.rng.integers(1, T - 1))] = np.log(l)
        p = np.exp(x)
        p[0], p[-1] = o, c
        ticks = p.reshape(390, self.tpm)
        opens = np.r_[o, ticks[:-1, -1]]
        return np.column_stack([opens, np.maximum(ticks.max(1), opens), np.minimum(ticks.min(1), opens),
                                ticks[:, -1], v * self.prof / self.prof.sum()])


def to_minute_grid(b: pd.DataFrame | None, t0) -> np.ndarray | None:
    """Puts bars on a full 390-minute grid; minutes with no trades repeat the last price, volume 0."""
    if b is None or b.empty:
        return None
    off = ((b.index - t0).total_seconds() // 60).astype(int)
    keep = (off >= 0) & (off < 390)
    b, off = b[keep], off[keep]
    if b.empty:
        return None
    g = pd.DataFrame(index=range(390), columns=["open", "high", "low", "close", "volume"], dtype=float)
    g.loc[off, :] = b[["open", "high", "low", "close", "volume"]].to_numpy(float)
    c = g["close"].ffill().bfill()
    for col in ("open", "high", "low"):
        g[col] = g[col].fillna(c)
    g["close"], g["volume"] = c, g["volume"].fillna(0)
    return g.to_numpy(float)


class AlpacaMinutes:
    """Real 1-minute bars from Alpaca, fetched once per day for all candidates and cached on disk."""
    real_volume = True

    def __init__(self, provider, cache_dir: str | Path, feed: str = "sip"):
        self.p, self.feed = provider, feed
        self.dir = Path(cache_dir) / "minutes"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.mem: dict = {}

    def _path(self, day):
        return self.dir / f"{pd.Timestamp(day).date()}.pkl"

    def prefetch(self, symbols, day):
        key = pd.Timestamp(day).date()
        path = self._path(day)
        have = self.mem.get(key)
        if have is None and path.exists():
            have = pickle.loads(path.read_bytes())
        have = have or {}
        need = [s for s in symbols if s not in have]
        if need:
            from .data import ET
            t0 = datetime.combine(key, datetime.min.time(), ET).replace(hour=9, minute=30)
            bars = self.p.intraday_bars(need, t0, t0 + timedelta(minutes=390), minutes=1, feed=self.feed)
            for s in need:
                have[s] = to_minute_grid(bars.get(s), t0)
            path.write_bytes(pickle.dumps(have))
        self.mem = {key: have}

    def get(self, symbol, day, row):
        return (self.mem.get(pd.Timestamp(day).date()) or {}).get(symbol)
