"""Checks that the code does what his rules say. Run: python -m pytest -q"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from qulla.broker import VirtualBroker
from qulla.config import load_config
from qulla.data import ET, SyntheticData, make_intraday_path
from qulla.demo import FakeClock
from qulla.engine import Engine
from helpers import add_daily_indicators, adr_pct, to_arrays
from qulla.notify import Notifier
from qulla.risk import position_size
from qulla.setups import detect_breakout, detect_parabolic, evaluate_ep, long_entry_ok, market_regime


@pytest.fixture()
def cfg(tmp_path):
    c = load_config(overrides={"notify": {"telegram": False, "console": False}, "mode": "alerts"})
    c["paths"]["state"] = str(tmp_path / "state.json")
    return c


def frame(closes, rng=0.06, vol=1e6):
    c = np.asarray(closes, float)
    idx = pd.bdate_range("2024-01-01", periods=len(c))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * (1 + rng / 2), "low": np.minimum(o, c) * (1 - rng / 2),
                         "close": c, "volume": np.full(len(c), vol)}, index=idx)


# ------------------------------------------------------------------ indicators
def test_adr_is_average_high_over_low():
    h = pd.Series([110.0] * 20)
    l = pd.Series([100.0] * 20)
    assert adr_pct(h, l, 20).iloc[-1] == pytest.approx(10.0)


# ------------------------------------------------------------------ market filter
def test_regime_green_when_10_above_20_both_rising(cfg):
    up = pd.Series(np.linspace(100, 130, 60))
    assert market_regime(up, cfg).status == "GREEN"
    down = pd.Series(np.linspace(130, 100, 60))
    r = market_regime(down, cfg)
    assert r.status == "RED" and r.size_multiplier == 0


def test_regime_caution_when_10_above_20_but_10_falling(cfg):
    s = list(np.linspace(100, 130, 55)) + [128, 126, 124, 123, 122]
    r = market_regime(pd.Series(s), cfg)
    assert r.status == "CAUTION" and r.size_multiplier == 0.5


# ------------------------------------------------------------------ sizing
def test_position_size_risks_half_percent(cfg):
    qty, info = position_size(100_000, 50.0, 48.0, cfg)   # $2 risk/share, $500 budget
    assert qty == 250 and info["dollar_risk"] == 500


def test_position_capped_at_30_percent(cfg):
    qty, info = position_size(100_000, 100.0, 99.9, cfg)  # tiny stop would mean a huge position
    assert qty == 300 and info["capped_by"] == "30% position cap"


def test_no_size_in_red_market(cfg):
    qty, _ = position_size(100_000, 50, 48, cfg, size_multiplier=0)
    assert qty == 0


# ------------------------------------------------------------------ setups
def textbook_breakout():
    base = list(np.linspace(20, 21, 80))
    run = list(np.geomspace(21, 40, 16)[1:])                     # +90% in 15 days
    pause = [39.0, 38.0, 37.5, 37.8, 38.2, 38.0, 38.4, 38.6, 38.9, 39.1, 39.2, 39.4]
    df = frame(base + run + pause, rng=0.07)
    # tighten the last 5 bars (contracting range)
    for k in range(-5, 0):
        c = df["close"].iloc[k]
        df.iloc[k, df.columns.get_loc("high")] = c * 1.015
        df.iloc[k, df.columns.get_loc("low")] = c * 0.985
    return df


def test_detects_textbook_breakout(cfg):
    df = add_daily_indicators(textbook_breakout())
    a = to_arrays(df)
    st = detect_breakout(a, len(df) - 1, cfg, "TEST", "", 99.5)
    assert st is not None
    assert st.prior_move_pct >= 30 and 5 <= st.consolidation_days <= 45
    assert st.pivot >= df["close"].iloc[-1]


def test_rejects_stock_without_prior_move(cfg):
    df = add_daily_indicators(frame(np.linspace(20, 22, 150), rng=0.07))
    assert detect_breakout(to_arrays(df), len(df) - 1, cfg) is None


def test_rejects_low_adr_stock(cfg):
    df = textbook_breakout()
    df["high"] = df["close"] * 1.01
    df["low"] = df["close"] * 0.99
    df = add_daily_indicators(df)
    assert detect_breakout(to_arrays(df), len(df) - 1, cfg) is None


def test_parabolic_needs_three_up_days_and_big_gain(cfg):
    closes = list(np.linspace(10, 10.5, 60)) + [12, 15, 19, 24, 31, 40, 47]   # small cap +350%
    df = add_daily_indicators(frame(closes, vol=2e5))
    st = detect_parabolic(to_arrays(df), len(df) - 1, cfg)
    assert st is not None and st.up_days >= 3 and not st.large_cap
    closes2 = closes[:-1] + [39]                                              # last day red
    df2 = add_daily_indicators(frame(closes2, vol=2e5))
    assert detect_parabolic(to_arrays(df2), len(df2) - 1, cfg) is None


def test_episodic_pivot_rules(cfg):
    assert evaluate_ep("X", 10, 11.5, 300_000, 1_000_000, 5, cfg) is not None      # +15% gap, 30% of a day
    assert evaluate_ep("X", 10, 10.8, 300_000, 1_000_000, 5, cfg) is None          # gap only 8%
    assert evaluate_ep("X", 10, 11.5, 100_000, 1_000_000, 5, cfg) is None          # volume too light
    assert evaluate_ep("X", 10, 11.5, 300_000, 1_000_000, 150, cfg) is None        # already ran 150%


def test_stop_wider_than_adr_is_skipped(cfg):
    assert long_entry_ok(100, 96, 5.0, cfg)[0] is True
    assert long_entry_ok(100, 94, 5.0, cfg)[0] is False


# ------------------------------------------------------------------ the trading day
def make_engine(cfg):
    data = SyntheticData(n_symbols=60, days=400, seed=3)
    clock = FakeClock(datetime.combine(data.dates[-1].date(), datetime.min.time(), ET).replace(hour=16, minute=30))
    eng = Engine(cfg, data, None, Notifier(cfg, dry=True), state={}, clock=clock)
    eng.broker = VirtualBroker(eng.state, 100_000)
    return eng, data, clock


def run_day(eng, data, clock, day, eod=True):
    clock.t = data.now = datetime.combine(day, datetime.min.time(), ET).replace(hour=9, minute=35)
    eng.open_setup()
    while clock.t.strftime("%H:%M") < "15:56":
        clock.t += timedelta(minutes=1)
        data.now = clock.t
        if eod and clock.t.strftime("%H:%M") == "15:44":
            eng.eod_manage()
        eng.poll()


def test_full_day_breakout_entry_with_low_of_day_stop(cfg):
    eng, data, clock = make_engine(cfg)
    eng.evening_scan()
    b = next(x for x in eng.state["scan"]["breakouts"] if x["symbol"] == "BRKOUT")
    pv = b["pivot"]
    day = clock.t.date() + timedelta(days=3)
    data.set_intraday("BRKOUT", make_intraday_path(pv * 0.99, pv * 1.06, pv * 0.98, pv * 1.05, 2e6, day))
    run_day(eng, data, clock, day)
    pos = eng.state["positions"]["BRKOUT"]
    assert pos["entry_price"] >= pv
    assert pos["stop"] == pytest.approx(pv * 0.98 - 0.01, rel=1e-3)   # low of day
    risk = (pos["entry_price"] - pos["stop"]) * pos["qty"]
    assert risk <= 100_000 * 0.005 * 1.01


def test_stop_out_is_recorded(cfg):
    eng, data, clock = make_engine(cfg)
    eng.evening_scan()
    pv = next(x for x in eng.state["scan"]["breakouts"] if x["symbol"] == "BRKOUT")["pivot"]
    day = clock.t.date() + timedelta(days=3)
    # rallies through the pivot, then collapses below the morning low
    bars = make_intraday_path(pv * 0.995, pv * 1.03, pv * 0.97, pv * 0.96, 2e6, day, up_first=True)
    data.set_intraday("BRKOUT", bars)
    run_day(eng, data, clock, day, eod=False)
    assert "BRKOUT" not in eng.state["positions"]
    assert eng.state["closed"][-1]["reason"] == "stop" and eng.state["closed"][-1]["r"] < 0


def test_partial_then_trailing_exit(cfg):
    eng, data, clock = make_engine(cfg)
    day = data.dates[-1].date()
    clock.t = datetime.combine(day, datetime.min.time(), ET).replace(hour=15, minute=44)
    eng.broker.enter("BRKOUT", "long", 300, 100, ref_price=100)
    eng.broker.place_stop("BRKOUT", "long", 300, 95)
    eng.state["positions"]["BRKOUT"] = {"setup": "breakout", "side": "long", "entry_date": "2026-01-01",
                                        "entry_price": 100.0, "initial_stop": 95.0, "stop": 95.0, "qty": 300,
                                        "initial_qty": 300, "partial_done": False, "cover1_done": False,
                                        "adr": 6, "trail_ma": 10, "targets": None, "closes": [100 + k for k in range(25)]}
    eng.days_held = lambda d: 3
    data.set_intraday("BRKOUT", make_intraday_path(120, 126, 119, 125, 1e6, day))
    data.now = clock.t
    eng.eod_manage()
    pos = eng.state["positions"]["BRKOUT"]
    assert pos["partial_done"] and pos["qty"] == 201 and pos["stop"] == 100.0   # 1/3 sold, stop to breakeven
    # a later day closes below the 10-day average -> sell the rest
    eng.days_held = lambda d: 8
    data.set_intraday("BRKOUT", make_intraday_path(112, 113, 104, 105, 1e6, day))
    eng.eod_manage()
    assert "BRKOUT" not in eng.state["positions"]
    assert eng.state["closed"][-1]["reason"].startswith("close below 10d")


def test_red_market_blocks_breakouts(cfg):
    eng, data, clock = make_engine(cfg)
    eng.evening_scan()
    eng.state["scan"]["regime"]["size_multiplier"] = 0.0
    clock.t = datetime.combine(clock.t.date() + timedelta(days=3), datetime.min.time(), ET).replace(hour=9, minute=35)
    data.now = clock.t
    for p in eng.state["scan"]["parabolics"]:
        data.set_intraday(p["symbol"], make_intraday_path(p["last_close"], p["last_close"] * 1.02,
                                                          p["last_close"] * 0.9, p["last_close"] * 0.92, 1e6, clock.t.date()))
    eng.open_setup()
    assert eng.state["plans"], "parabolic shorts are still allowed in a red market"
    assert not any(p["side"] == "long" for p in eng.state["plans"].values())
