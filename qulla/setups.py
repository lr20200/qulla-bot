"""His three setups and the market filter, as pure functions on daily arrays.

`a` is a dict of numpy arrays for ONE symbol (open, high, low, close, volume,
sma10, sma20, sma50, adr20, avg_vol50, avg_dvol20); `i` is the index of the
last completed day. Every function only looks at data up to and including `i`,
so the same code runs the live scan and the backtest.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .indicators import consecutive_up_closes


def _ok(x) -> bool:
    return x is not None and not (isinstance(x, float) and math.isnan(x))


# --------------------------------------------------------------------------- regime
@dataclass
class Regime:
    status: str          # GREEN, CAUTION, RED
    size_multiplier: float
    fast: float
    slow: float
    fast_rising: bool
    slow_rising: bool
    index: str

    def line(self) -> str:
        arrow = lambda b: "rising" if b else "falling"
        return (f"{self.index}: {self.status} | 10d {self.fast:.2f} ({arrow(self.fast_rising)}) vs "
                f"20d {self.slow:.2f} ({arrow(self.slow_rising)}) | long size x{self.size_multiplier:g}")


def market_regime(close: pd.Series, cfg, index: str = "QQQ", upto: int | None = None) -> Regime:
    """10-day SMA above 20-day SMA with both rising = GREEN (his uptrend definition)."""
    rc = cfg["regime"]
    c = close.to_numpy(dtype=float)
    i = len(c) - 1 if upto is None else upto
    n_f, n_s, lb = rc["fast"], rc["slow"], rc["rising_lookback"]
    if i < n_s + lb:
        return Regime("RED", 0.0, float("nan"), float("nan"), False, False, index)
    f = lambda n, j: float(np.mean(c[j - n + 1: j + 1]))
    fast, slow = f(n_f, i), f(n_s, i)
    fast_r = bool(fast > f(n_f, i - lb))
    slow_r = bool(slow > f(n_s, i - lb))
    if fast > slow and fast_r and slow_r:
        return Regime("GREEN", 1.0, fast, slow, fast_r, slow_r, index)
    if fast > slow:
        return Regime("CAUTION", float(rc["caution_size_multiplier"]), fast, slow, fast_r, slow_r, index)
    return Regime("RED", 0.0 if rc["red_blocks_longs"] else 0.5, fast, slow, fast_r, slow_r, index)


# --------------------------------------------------------------------------- breakout
@dataclass
class BreakoutSetup:
    symbol: str
    date: str
    pivot: float            # buy trigger = max(pivot, opening range high)
    last_close: float
    adr: float
    prior_move_pct: float
    consolidation_days: int
    pullback_pct: float
    tightness: float        # recent bar range / ADR (lower = tighter)
    rs_rank: float          # best momentum percentile (100 = strongest)
    score: int              # 0-5 "stars"
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def detect_breakout(a: dict, i: int, cfg, symbol: str = "", date: str = "",
                    rs_rank: float = 0.0, why: dict | None = None) -> BreakoutSetup | None:
    """Returns the setup, or None. Pass a dict as `why` to count which rule rejected it."""
    b = cfg["breakout"]

    def no(reason):
        if why is not None:
            why[reason] = why.get(reason, 0) + 1
        return None
    high, low, close = a["high"], a["low"], a["close"]
    adr = a["adr20"][i]
    if not _ok(adr) or i < max(60, b["consolidation_max_days"] + 5):
        return no("not enough data")
    if adr < cfg["universe"]["min_adr_pct"]:
        return no("ADR too low")

    # 1. the peak that starts the consolidation, 5-45 days ago
    maxd, mind = b["consolidation_max_days"], b["consolidation_min_days"]
    win = high[i - maxd: i + 1]
    p = i - maxd + int(np.argmax(win))
    cons_days = i - p
    if cons_days < mind:
        return no("no pause yet (peak too recent)")
    peak = high[p]

    # 2. the prior move into that peak: 30%+ within the prior 1-3 months
    lb = b["prior_move_lookback_days"]
    base_low = float(np.min(low[max(0, p - lb): p + 1]))
    move = peak / base_low - 1.0
    if move * 100 < b["prior_move_min_pct"]:
        return no("prior move < 30%")

    # 3. orderly pullback: keeps at least half of the move, higher lows
    cons_low = float(np.min(low[p + 1: i + 1]))
    if cons_low < peak - b["max_retrace_of_move"] * (peak - base_low):
        return no("pullback too deep")
    if b["require_higher_lows"] and cons_days >= 4:
        half = p + 1 + cons_days // 2
        first_low = float(np.min(low[p + 1: half]))
        second_low = float(np.min(low[half: i + 1]))
        if second_low <= first_low:
            return no("no higher lows")

    # 4. tightening range
    td = b["tight_days"]
    bar_rng = (high[i - td + 1: i + 1] / low[i - td + 1: i + 1] - 1.0) * 100
    tightness = float(np.mean(bar_rng)) / adr
    if tightness > b["tight_bar_ratio"]:
        return no("bars not tight")
    box = (np.max(high[i - td + 1: i + 1]) / np.min(low[i - td + 1: i + 1]) - 1.0) * 100
    if box > b["tight_box_max_adr"] * adr:
        return no("range not tight")

    # 5. surfing rising moving averages
    s10, s20, s50 = a["sma10"], a["sma20"], a["sma50"]
    if not (_ok(s10[i]) and _ok(s20[i]) and _ok(s50[i])):
        return no("not enough data")
    if close[i] < s50[i]:
        return no("below 50-day")
    if s20[i] <= s20[i - 5]:
        return no("20-day not rising")
    if b["require_10_above_20"] and s10[i] <= s20[i]:
        return no("10-day below 20-day")
    tol = b["surf_tolerance_adr"] * adr / 100.0
    recent_low = float(np.min(low[i - td + 1: i + 1]))
    near_ma = min(abs(recent_low / s10[i] - 1.0), abs(recent_low / s20[i] - 1.0))
    if near_ma > tol and recent_low > s10[i]:
        return no("extended above averages")

    # 6. breakout level close to price
    pivot = float(np.max(high[i - b["pivot_lookback_days"] + 1: i + 1]))
    if (pivot / close[i] - 1.0) * 100 > b["max_distance_to_pivot_adr"] * adr:
        return no("too far below pivot")

    # stars: extra quality signs he talks about
    notes, score = [], 0
    if move >= 0.6:
        score += 1; notes.append("big prior move")
    if tightness <= 0.6:
        score += 1; notes.append("very tight")
    if rs_rank >= 99:
        score += 1; notes.append("top 1% momentum")
    if adr >= 8:
        score += 1; notes.append("high ADR")
    av50 = a.get("avg_vol50")
    if av50 is not None and _ok(av50[i]) and np.mean(a["volume"][i - td + 1: i + 1]) < 0.7 * av50[i]:
        score += 1; notes.append("volume dry-up")

    return BreakoutSetup(symbol, date, round(pivot, 4), float(close[i]), round(float(adr), 2),
                         round(move * 100, 1), int(cons_days),
                         round((cons_low / peak - 1) * 100, 1), round(tightness, 2),
                         round(rs_rank, 1), score, notes)


# --------------------------------------------------------------------------- parabolic short
@dataclass
class ParabolicSetup:
    symbol: str
    date: str
    last_close: float
    gain_pct: float
    up_days: int
    large_cap: bool
    sma10: float
    sma20: float
    adr: float
    extension_vs_sma10_pct: float

    def to_dict(self):
        return asdict(self)


def detect_parabolic(a: dict, i: int, cfg, symbol: str = "", date: str = "") -> ParabolicSetup | None:
    p = cfg["parabolic_short"]
    close, low = a["close"], a["low"]
    if i < 25 or not _ok(a["sma20"][i]):
        return None
    up = consecutive_up_closes(close, i)
    if up < p["min_up_days"]:
        return None
    lb = p["gain_lookback_days"]
    gain = (close[i] / float(np.min(low[i - lb + 1: i + 1])) - 1.0) * 100
    dvol = a["avg_dvol20"][i]
    large = _ok(dvol) and dvol >= p["large_cap_dollar_volume"]
    need = p["large_cap_min_gain_pct"] if large else p["small_cap_min_gain_pct"]
    if gain < need:
        return None
    return ParabolicSetup(symbol, date, float(close[i]), round(gain, 1), int(up), bool(large),
                          round(float(a["sma10"][i]), 4), round(float(a["sma20"][i]), 4),
                          round(float(a["adr20"][i]), 2),
                          round((close[i] / a["sma10"][i] - 1) * 100, 1))


# --------------------------------------------------------------------------- episodic pivot
@dataclass
class EPCandidate:
    symbol: str
    prev_close: float
    open: float
    gap_pct: float
    volume_vs_avg_day: float | None
    prior_runup_pct: float | None
    score: int
    headline: str = ""

    def to_dict(self):
        return asdict(self)


def evaluate_ep(symbol: str, prev_close: float, open_px: float, early_volume: float | None,
                avg_day_volume: float | None, prior_runup_pct: float | None, cfg,
                headline: str = "") -> EPCandidate | None:
    """Gap >= 10% with heavy early volume, preferably after no big prior rally."""
    e = cfg["episodic_pivot"]
    if not prev_close or not open_px or prev_close <= 0:
        return None
    gap = (open_px / prev_close - 1.0) * 100
    if gap < e["min_gap_pct"]:
        return None
    vr = None
    if early_volume is not None and avg_day_volume:
        vr = early_volume / avg_day_volume
        if vr < e["min_volume_vs_avg_day"]:
            return None
    if prior_runup_pct is not None and prior_runup_pct > e["max_prior_runup_pct"]:
        return None
    score = 0
    if gap >= 20: score += 1
    if vr is not None and vr >= 0.5: score += 1
    if vr is not None and vr >= 1.0: score += 1
    if prior_runup_pct is not None and prior_runup_pct < 20: score += 1   # neglected
    if headline: score += 1
    return EPCandidate(symbol, float(prev_close), float(open_px), round(gap, 1),
                       None if vr is None else round(vr, 2),
                       None if prior_runup_pct is None else round(prior_runup_pct, 1), score, headline)


# --------------------------------------------------------------------------- entry checks
def long_entry_ok(trigger: float, low_of_day: float, adr_pct: float, cfg) -> tuple[bool, str]:
    """His stop rule: stop = low of day, and skip if that is wider than 1 ADR."""
    if low_of_day <= 0 or trigger <= low_of_day:
        return False, "invalid stop"
    width = (trigger / low_of_day - 1.0) * 100
    lim = cfg["entry"]["max_stop_adr_multiple"] * adr_pct
    if width > lim:
        return False, f"stop {width:.1f}% wider than ADR {adr_pct:.1f}%"
    return True, f"stop {width:.1f}% (ADR {adr_pct:.1f}%)"


def short_entry_ok(trigger: float, high_of_day: float, adr_pct: float, cfg) -> tuple[bool, str]:
    if high_of_day <= trigger:
        return False, "invalid stop"
    width = (high_of_day / trigger - 1.0) * 100
    lim = cfg["entry"]["max_stop_adr_multiple"] * adr_pct
    if width > lim:
        return False, f"stop {width:.1f}% wider than ADR {adr_pct:.1f}%"
    return True, f"stop {width:.1f}% (ADR {adr_pct:.1f}%)"
