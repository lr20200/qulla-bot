"""The minute-by-minute replay must follow the live engine's rules exactly."""
import numpy as np
import pytest

from qulla.config import load_config
from qulla.intraday import RandomPathMinutes, simulate_entry, to_minute_grid


@pytest.fixture()
def cfg():
    return load_config()


def bars_from(prices, vol=1000.0):
    p = np.asarray(prices, float)
    o = np.r_[p[0], p[:-1]]
    return np.column_stack([o, np.maximum(o, p) + 0.01, np.minimum(o, p) - 0.01, p, np.full(len(p), vol)])


def test_breakout_fills_on_first_close_above_trigger_with_low_of_day_stop(cfg):
    path = [100] * 5 + list(np.linspace(100, 99, 20)) + list(np.linspace(99, 104, 60)) + [104] * 305
    e = simulate_entry(bars_from(path), "breakout", adr=6, cfg=cfg, pivot=102)
    assert e is not None and e.fill >= 102 and not e.stopped
    assert e.stop == pytest.approx(99 - 0.01 - 0.01)          # low of day so far minus a cent


def test_breakout_stopped_when_day_breaks_its_low_later(cfg):
    path = [100] * 5 + list(np.linspace(100, 103, 30)) + list(np.linspace(103, 97, 60)) + [97] * 295
    e = simulate_entry(bars_from(path), "breakout", adr=6, cfg=cfg, pivot=101)
    assert e is not None and e.stopped and e.exit <= e.stop


def test_skips_when_stop_wider_than_adr(cfg):
    path = [100] * 5 + list(np.linspace(100, 90, 30)) + list(np.linspace(90, 104, 60)) + [104] * 295
    assert simulate_entry(bars_from(path), "breakout", adr=6, cfg=cfg, pivot=102) is None


def test_ep_waits_for_new_high_when_extended_at_946(cfg):
    path = list(np.linspace(110, 125, 16)) + list(np.linspace(125, 120, 30)) + list(np.linspace(120, 130, 60)) + [130] * 284
    e = simulate_entry(bars_from(path, vol=5000), "ep", adr=20, cfg=cfg)
    assert e is not None and e.minute > 46 and e.fill >= 125


def test_ep_needs_heavy_early_volume_when_real_volume_known(cfg):
    path = list(np.linspace(110, 112, 390))
    assert simulate_entry(bars_from(path, vol=10), "ep", adr=20, cfg=cfg, avg_day_volume=1e6) is None


def test_parabolic_short_on_opening_range_low(cfg):
    path = [200] * 5 + list(np.linspace(200, 205, 10)) + list(np.linspace(205, 190, 60)) + [190] * 315
    e = simulate_entry(bars_from(path), "parabolic", adr=15, cfg=cfg)
    assert e is not None and e.fill <= 200 and e.stop > 205 and not e.stopped


def test_random_paths_respect_the_daily_bar():
    rp = RandomPathMinutes(seed=1)
    for _ in range(50):
        b = rp.get("X", None, (100.0, 108.0, 95.0, 104.0, 1e6))
        assert b.shape == (390, 5)
        assert b[0, 0] == pytest.approx(100) and b[-1, 3] == pytest.approx(104)
        assert b[:, 1].max() == pytest.approx(108) and b[:, 2].min() == pytest.approx(95)
        assert b[:, 4].sum() == pytest.approx(1e6)


def test_minute_grid_fills_gaps():
    import pandas as pd
    from qulla.data import ET
    from datetime import datetime
    t0 = datetime(2026, 12, 4, 9, 30, tzinfo=ET)
    idx = pd.DatetimeIndex([t0, t0 + pd.Timedelta(minutes=3)])
    b = pd.DataFrame({"open": [10, 11], "high": [10.5, 11.5], "low": [9.5, 10.5], "close": [10, 11], "volume": [5, 6]}, index=idx)
    g = to_minute_grid(b, t0)
    assert g.shape == (390, 5) and g[1, 3] == 10 and g[1, 4] == 0 and g[3, 3] == 11


def test_live_engine_and_backtest_make_the_same_trades():
    """The rehearsal runs the real engine minute by minute; the backtest must agree with it."""
    import pandas as pd
    from qulla.backtest import run_backtest
    from qulla.data import SyntheticData
    from qulla.replay import run_replay
    cfg = load_config(overrides={"episodic_pivot": {"min_volume_vs_avg_day": 0}})
    data = SyntheticData(n_symbols=150, days=420, seed=21, plant_rate=0.03)
    frames = dict(data.panel)
    start, end = data.dates[-60], data.dates[-1]
    eng = run_replay(frames, cfg, start, end, RandomPathMinutes(3))
    bt = run_backtest(frames, cfg, start, end, minutes=RandomPathMinutes(3))
    names = {"breakout": "breakout", "ep": "episodic_pivot", "parabolic": "parabolic_short"}
    e = {(c["symbol"], c["entry_date"]) for c in eng.state["closed"]} | \
        {(s, p["entry_date"]) for s, p in eng.state["positions"].items()}
    b = {(r.symbol, r.entry_date) for r in bt["trades"].itertuples()}
    assert len(b) >= 5, "test needs some trades"
    overlap = len(e & b) / max(len(e | b), 1)
    assert overlap >= 0.8, f"engine and backtest disagree: {overlap:.0%} overlap"   # real data: ~99%


def test_cli_minute_backtest_and_replay_with_fake_alpaca(tmp_path, monkeypatch, capsys):
    """Runs `backtest --minute` and `replay` end to end against a fake Alpaca (bars on a minute grid)."""
    from datetime import datetime
    import pandas as pd
    import qulla.data as qdata
    from qulla import __main__ as cli
    from qulla.data import ET, SyntheticData

    syn = SyntheticData(n_symbols=40, days=420, seed=8, end=pd.Timestamp("2026-11-30").date())
    paths = RandomPathMinutes(1)

    class FakeAlpaca:
        def __init__(self, cfg): pass
        def universe(self): return syn.universe()
        def daily_bars(self, symbols, start, end=None, feed=None): return syn.daily_bars(symbols, start, end)
        def intraday_bars(self, symbols, start, end=None, minutes=1, feed=None):
            out = {}
            for s in symbols:
                d = syn.panel.get(s)
                ts = pd.Timestamp(start.date())
                if d is None or ts not in d.index:
                    continue
                b = paths.get(s, ts, d.loc[ts, ["open", "high", "low", "close", "volume"]].to_numpy(float))
                idx = pd.date_range(datetime.combine(start.date(), datetime.min.time(), ET).replace(hour=9, minute=30),
                                    periods=390, freq="1min")
                df = pd.DataFrame(b, index=idx, columns=["open", "high", "low", "close", "volume"])
                out[s] = df.iloc[::2]            # every other minute missing: exercises the minute grid
            return out

    monkeypatch.setattr(qdata, "AlpacaData", FakeAlpaca)
    cfgfile = tmp_path / "c.yaml"
    import yaml
    from qulla.config import ROOT
    c = yaml.safe_load(open(ROOT / "config.yaml"))
    c["paths"] = {"state": str(tmp_path / "s.json"), "cache": str(tmp_path / "cache"), "reports": str(tmp_path / "rep")}
    c["notify"] = {"telegram": False, "console": False}
    cfgfile.write_text(yaml.safe_dump(c))
    cli.main(["backtest", "--minute", "--config", str(cfgfile), "--start", "2026-06-01", "--end", "2026-11-30"])
    out = capsys.readouterr().out
    assert "MINUTE" in out and "PESSIMISTIC" in out and "HARSH" in out
    assert any((tmp_path / "cache" / "minutes").iterdir())        # minute bars cached
    cli.main(["replay", "--config", str(cfgfile), "--start", "2026-10-01", "--end", "2026-11-30"])
    assert "REPLAY 2026-10-01 to 2026-11-30" in capsys.readouterr().out
