"""Tests for the review fixes: earnings, broken stops, partial fills, splits, half days, stale scans."""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from qulla.backtest import run_both
from qulla.broker import VirtualBroker
from qulla.config import load_config
from qulla.data import ET, SyntheticData, drop_unfinished_day, is_common_stock, make_intraday_path, split_mismatch
from qulla.demo import FakeClock
from qulla.earnings import EarningsCalendar
from qulla.engine import Engine
from qulla.notify import Notifier
from qulla.scheduler import day_plan


@pytest.fixture()
def cfg(tmp_path):
    c = load_config(overrides={"notify": {"telegram": False, "console": False}, "mode": "alerts"})
    c["paths"]["state"] = str(tmp_path / "state.json")
    c["paths"]["cache"] = str(tmp_path / "cache")
    return c


def engine(cfg, earnings=None):
    data = SyntheticData(n_symbols=60, days=400, seed=3)
    clock = FakeClock(datetime.combine(data.dates[-1].date(), datetime.min.time(), ET).replace(hour=16, minute=30))
    eng = Engine(cfg, data, None, Notifier(cfg, dry=True), state={}, clock=clock, earnings=earnings)
    eng.broker = VirtualBroker(eng.state, 100_000)
    return eng, data, clock


def at(clock, data, d, hhmm):
    h, m = map(int, hhmm.split(":"))
    clock.t = data.now = datetime.combine(d, datetime.min.time(), ET).replace(hour=h, minute=m)


def hold(eng, sym="BRKOUT", qty=300, entry=100.0, stop=95.0, side="long"):
    eng.broker.enter(sym, side, qty, entry, ref_price=entry)
    eng.broker.place_stop(sym, side, qty, stop)
    eng.state["positions"][sym] = {"setup": "breakout", "side": side, "entry_date": "2026-01-01",
                                   "entry_price": entry, "initial_stop": stop, "stop": stop, "qty": qty,
                                   "initial_qty": qty, "partial_done": False, "cover1_done": False, "adr": 6,
                                   "trail_ma": 10, "targets": [80, 70] if side == "short" else None,
                                   "closes": [entry] * 25}


# ------------------------------------------------------------------ earnings
def fake_calendar(table):
    return EarningsCalendar(fetcher=lambda d: table.get(d.isoformat(), {}))


def test_earnings_calendar_logic():
    cal = fake_calendar({"2026-12-07": {"AAA": "time-after-hours", "CCC": "time-pre-market"},
                         "2026-12-08": {"BBB": "time-pre-market"}})
    t, n = date(2026, 12, 7), date(2026, 12, 8)
    assert cal.reports_before_next_session("AAA", t, n) is True       # tonight
    assert cal.reports_before_next_session("BBB", t, n) is True       # tomorrow morning
    assert cal.reports_before_next_session("CCC", t, n) is False      # already reported this morning
    assert cal.just_reported("CCC", t, date(2026, 12, 4)) is True


def test_earnings_calendar_failure_is_harmless():
    def boom(d):
        raise ConnectionError("blocked")
    cal = EarningsCalendar(fetcher=boom)
    assert cal.reports_before_next_session("AAA", date(2026, 12, 7), date(2026, 12, 8)) is None


def test_breakout_skipped_before_earnings(cfg):
    eng, data, clock = engine(cfg)
    eng.evening_scan()
    day = clock.t.date() + timedelta(days=3)
    eng.earnings = fake_calendar({day.isoformat(): {"BRKOUT": "time-after-hours"}})
    pv = next(b for b in eng.state["scan"]["breakouts"] if b["symbol"] == "BRKOUT")["pivot"]
    data.set_intraday("BRKOUT", make_intraday_path(pv * 0.99, pv * 1.06, pv * 0.98, pv * 1.05, 2e6, day))
    at(clock, data, day, "09:35")
    eng.open_setup()
    assert "BRKOUT" not in eng.state["plans"]


# ------------------------------------------------------------------ stale scan
def test_stale_scan_arms_nothing(cfg):
    eng, data, clock = engine(cfg)
    eng.evening_scan()
    eng.state["scan"]["date"] = "2026-11-01"
    at(clock, data, clock.t.date() + timedelta(days=3), "09:35")
    eng.open_setup()
    assert eng.state["plans"] == {}


# ------------------------------------------------------------------ broker stop that never fired
def test_backup_stop_exits_at_market(cfg):
    eng, data, clock = engine(cfg)
    hold(eng)
    eng.broker.s["stops"].clear()            # the broker stop is gone / skipped
    eng.broker.place_stop = lambda *a, **k: None   # and can't be re-placed (simulates a rejected stop)
    day = data.dates[-1].date()
    data.set_intraday("BRKOUT", make_intraday_path(99, 100, 90, 91, 1e6, day))
    at(clock, data, day, "15:00")
    eng.poll()
    assert "BRKOUT" not in eng.state["positions"]
    assert eng.state["closed"][-1]["reason"] == "stop"


# ------------------------------------------------------------------ exits that fill only partly
def test_partial_fill_is_retried(cfg):
    eng, data, clock = engine(cfg)
    hold(eng, qty=300, entry=100, stop=95)
    eng.state["positions"]["BRKOUT"]["closes"] = [130.0] * 25    # price will be below the 10-day
    eng.days_held = lambda d: 6
    real_exit = eng.broker.exit_now
    calls = {"n": 0}

    def half_fill(sym, side, qty, px=None):
        calls["n"] += 1
        return real_exit(sym, side, qty // 2 if calls["n"] == 1 else qty, px)
    eng.broker.exit_now = half_fill
    day = data.dates[-1].date()
    data.set_intraday("BRKOUT", make_intraday_path(112, 113, 104, 105, 1e6, day))
    at(clock, data, day, "15:50")
    eng.eod_manage()
    pos = eng.state["positions"]["BRKOUT"]
    assert pos["qty"] == 150 and pos["pending_exit"]["qty"] == 150
    at(clock, data, day, "15:51")
    eng.poll()
    assert "BRKOUT" not in eng.state["positions"]
    assert sum(c["qty"] for c in eng.state["closed"]) == 300


# ------------------------------------------------------------------ EP: no chasing
def test_ep_waits_for_new_high_when_already_above_orh(cfg):
    eng, data, clock = engine(cfg)
    eng.evening_scan()
    day = clock.t.date() + timedelta(days=3)
    sym = next(iter(eng.state["scan"]["liquid"]))
    pc = eng.state["scan"]["liquid"][sym]["prev_close"]
    eng.state["scan"]["liquid"][sym]["roc63"] = 5.0
    # gaps +20%, rips straight up through the first 15 minutes on heavy volume
    t0 = datetime.combine(day, datetime.min.time(), ET).replace(hour=9, minute=30)
    idx = pd.date_range(t0, periods=60, freq="1min")
    path = np.r_[np.linspace(pc * 1.20, pc * 1.32, 16), np.full(44, pc * 1.31)]
    bars = pd.DataFrame({"open": path, "high": path * 1.002, "low": path * 0.998, "close": path,
                         "volume": np.full(60, 5e6)}, index=idx)
    data.set_intraday(sym, bars)
    at(clock, data, day, "09:46")
    found = eng.ep_scan()
    assert any(f.symbol == sym for f in found)
    plan = eng.state["plans"][sym]
    assert plan["trigger"] > plan["orh"]           # waits for a new high, doesn't buy the extended move


# ------------------------------------------------------------------ data hygiene
def test_split_detection():
    idx = pd.bdate_range("2026-11-02", periods=5)
    old = pd.DataFrame({"close": [100, 101, 102, 103, 104.0]}, index=idx)
    same = pd.DataFrame({"close": [103, 104.0, 105]}, index=pd.bdate_range("2026-11-05", periods=3))
    split = pd.DataFrame({"close": [51.5, 52.0, 52.5]}, index=pd.bdate_range("2026-11-05", periods=3))
    assert not split_mismatch(old, same)
    assert split_mismatch(old, split)


def test_unfinished_day_dropped_during_market_hours():
    idx = pd.bdate_range("2026-12-03", periods=3)   # Thu, Fri, Mon
    f = {"A": pd.DataFrame({"close": [1, 2, 3.0]}, index=idx)}
    mid = datetime(2026, 12, 7, 11, 0, tzinfo=ET)
    after = datetime(2026, 12, 7, 17, 0, tzinfo=ET)
    assert len(drop_unfinished_day(f, mid)["A"]) == 2
    assert len(drop_unfinished_day(f, after)["A"]) == 3


def test_junk_tickers_filtered():
    assert is_common_stock("NVDA", "NVIDIA Corporation Common Stock")
    assert not is_common_stock("ABCDW", "ABC Acquisition Corp Warrant")
    assert not is_common_stock("XYZ.PRA", "XYZ 6% Preferred")
    assert not is_common_stock("QQQU", "Some SPAC Unit")


# ------------------------------------------------------------------ half days
def test_half_day_moves_end_of_day_jobs(cfg):
    now = datetime(2026, 11, 27, 9, 0, tzinfo=ET)
    plan = day_plan(cfg, now, now.replace(hour=13, minute=0))
    jobs = {n: s for n, s, e in plan["jobs"]}
    assert jobs["eod_manage"].strftime("%H:%M") == "12:50"
    assert plan["poll_end"].strftime("%H:%M") == "12:55"
    assert jobs["evening_scan"].strftime("%H:%M") == "16:30"


# ------------------------------------------------------------------ shorts follow the averages
def test_short_targets_refresh_nightly(cfg):
    eng, data, clock = engine(cfg)
    hold(eng, sym="PARAB", qty=10, entry=150, stop=160, side="short")
    eng._refresh_position_history()
    c = data.panel["PARAB"]["close"]
    assert eng.state["positions"]["PARAB"]["targets"][0] == pytest.approx(c.iloc[-10:].mean())


# ------------------------------------------------------------------ partials count toward one trade
def test_trade_results_combine_partials(cfg):
    eng, data, clock = engine(cfg)
    eng.state["closed"] = [
        {"symbol": "A", "setup": "breakout", "side": "long", "entry_date": "2026-01-01", "exit_date": "x",
         "entry": 100, "exit": 110, "qty": 100, "initial_qty": 300, "r": 2.0, "reason": "partial"},
        {"symbol": "A", "setup": "breakout", "side": "long", "entry_date": "2026-01-01", "exit_date": "y",
         "entry": 100, "exit": 100, "qty": 200, "initial_qty": 300, "r": 0.0, "reason": "stop"}]
    (t,) = eng.trade_results()
    assert t["r"] == pytest.approx(2.0 / 3)


# ------------------------------------------------------------------ backtest bounds
def test_pessimistic_backtest_not_better_than_optimistic(cfg):
    data = SyntheticData(n_symbols=120, days=500, seed=5)
    both = run_both(data.panel, cfg, setups=("breakout",))
    o, p = both["optimistic"]["stats"], both["pessimistic"]["stats"]
    assert p["end_equity"] <= o["end_equity"] + 1


def test_backtest_takes_an_episodic_pivot(cfg):
    from qulla.backtest import run_backtest
    from qulla.setups import market_regime
    data = SyntheticData(n_symbols=40, days=400, seed=2)
    q = data.panel["QQQ"]["close"]
    t = next(i for i in range(320, 380) if market_regime(q, cfg, upto=i - 1).size_multiplier > 0)
    sym = next(s for s in data.universe() if abs(data.panel[s]["close"].iloc[t - 1] / data.panel[s]["close"].iloc[t - 64] - 1) < 0.2
               and (data.panel[s]["close"] * data.panel[s]["volume"]).iloc[t - 20:t].mean() > 5e6)
    df = data.panel[sym].copy()
    pc = df["close"].iloc[t - 1]
    df.iloc[t, df.columns.get_indexer(["open", "high", "low", "close"])] = [pc * 1.2, pc * 1.4, pc * 1.17, pc * 1.35]
    df.iloc[t, df.columns.get_loc("volume")] = df["volume"].iloc[t - 60:t].mean() * 10
    df.iloc[t + 1:, :4] = df.iloc[t + 1:, :4] * 1.35            # keeps the new level afterwards
    data.panel[sym] = df
    res = run_backtest(data.panel, cfg, setups=("ep",), start=data.dates[t - 5])
    tr = res["trades"]
    assert len(tr) and (tr.setup == "ep").any()
    first = tr[tr.symbol == sym].iloc[0]
    assert first.entry_date == str(data.dates[t].date())


# ------------------------------------------------------------------ GitHub mode: timed runs
def test_run_until_exits_on_closed_day_and_after_time(cfg, capsys):
    from qulla.scheduler import run_daemon
    eng, data, clock = engine(cfg)
    data.session_close = lambda d: None                 # holiday
    run_daemon(eng, until="12:30")
    assert "Market closed" in capsys.readouterr().out
    data.session_close = lambda d: datetime.combine(d, datetime.min.time(), ET).replace(hour=16)
    run_daemon(eng, until="00:00")                      # already past
    assert "Already past" in capsys.readouterr().out


def test_lost_memory_recovers_broker_position(cfg):
    eng, data, clock = engine(cfg)
    eng.broker.enter("BRKOUT", "long", 100, 50, ref_price=50)
    eng.broker.place_stop("BRKOUT", "long", 100, 47)     # bot-placed stop exists, state is empty
    day = data.dates[-1].date()
    data.set_intraday("BRKOUT", make_intraday_path(50, 52, 49, 51, 1e6, day))
    at(clock, data, day, "11:00")
    eng.poll()
    pos = eng.state["positions"]["BRKOUT"]
    assert pos["qty"] == 100 and pos["stop"] == 47 and pos["setup"] == "recovered"


# ------------------------------------------------------------------ fast panel math matches pandas
def test_panel_math_matches_pandas():
    from qulla.indicators import Panel, pct_rank_rows, rolling_mean, rolling_min
    rng = np.random.default_rng(0)
    x = rng.normal(100, 5, (300, 7))
    x[[3, 50, 51, 200], [1, 2, 2, 6]] = np.nan
    ref = pd.DataFrame(x)
    np.testing.assert_allclose(rolling_mean(x, 20), ref.rolling(20, min_periods=20).mean().to_numpy(), equal_nan=True)
    np.testing.assert_allclose(rolling_min(x, 10), ref.rolling(10, min_periods=10).min().to_numpy(), equal_nan=True)
    np.testing.assert_allclose(pct_rank_rows(x), ref.rank(axis=1, pct=True).to_numpy() * 100, equal_nan=True)
    data = SyntheticData(n_symbols=5, days=300, seed=4)
    P = Panel(data.panel, ["S000", "S001"], data.dates)
    df = data.panel["S001"]
    np.testing.assert_allclose(P.adr20[:, 1], ((df.high / df.low - 1).rolling(20).mean() * 100).to_numpy(), equal_nan=True)
    np.testing.assert_allclose(P.sma50[:, 1], df.close.rolling(50).mean().to_numpy(), equal_nan=True)


# ------------------------------------------------------------------ Alpaca broker against a fake client
def test_alpaca_broker_flow_with_fake_client(cfg, monkeypatch):
    from types import SimpleNamespace as NS
    from qulla.broker import AlpacaBroker
    monkeypatch.setenv("ALPACA_API_KEY", "x"); monkeypatch.setenv("ALPACA_SECRET_KEY", "y")
    cfg["mode"] = "paper"
    b = AlpacaBroker(cfg)
    orders, pos, calls = {}, {}, {"get_orders": 0}

    class Fake:
        def submit_order(self, req):
            oid = str(len(orders) + 1)
            typ = req.type.value
            orders[oid] = NS(id=oid, symbol=req.symbol, side=req.side, order_type=NS(value=typ), qty=req.qty,
                             status=NS(value="new" if typ == "stop" else "filled"),
                             filled_qty=0 if typ == "stop" else req.qty,
                             filled_avg_price=None if typ == "stop" else 10.0, stop_price=getattr(req, "stop_price", None))
            if typ != "stop":
                sign = 1 if req.side.value == "buy" else -1
                pos[req.symbol] = pos.get(req.symbol, 0) + sign * req.qty
            return orders[oid]
        def get_order_by_id(self, oid): return orders[oid]
        def cancel_order_by_id(self, oid): orders[oid].status = NS(value="canceled")
        def get_orders(self, req):
            calls["get_orders"] += 1
            return [o for o in orders.values() if o.status.value == "new"]
        def get_all_positions(self):
            return [NS(symbol=s, qty=q, avg_entry_price=10.0, market_value=q * 10) for s, q in pos.items() if q]
        def get_account(self): return NS(equity="100000")
    b.client = Fake()
    filled, avg = b.enter("AAA", "long", 100, 10.1)
    assert (filled, avg) == (100, 10.0)
    b.place_stop("AAA", "long", 100, 9.5)
    assert len(b.open_stop_orders("AAA")) == 1 and b.open_stop_orders("BBB") == []
    assert calls["get_orders"] == 1            # cached within a poll
    b.cancel_stops("AAA")
    assert b.open_stop_orders("AAA") == []     # cache cleared after a change
    assert b.exit_now("AAA", "long", 100) == (100, 10.0)
    assert b.positions() == {}
