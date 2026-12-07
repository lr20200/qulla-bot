"""Market data: Alpaca (real) and a synthetic generator (demo / tests)."""
from __future__ import annotations

import logging
import pickle
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import secret

log = logging.getLogger("qulla")
ET = ZoneInfo("America/New_York")
COLS = ["open", "high", "low", "close", "volume"]


def _chunks(seq, n):
    seq = list(seq)
    for k in range(0, len(seq), n):
        yield seq[k:k + n]


class AlpacaData:
    """Daily/intraday bars, snapshots, news and calendar from Alpaca's market data API."""

    def __init__(self, cfg):
        from alpaca.data.historical import NewsClient, StockHistoricalDataClient
        from alpaca.trading.client import TradingClient

        key, sec = secret("ALPACA_API_KEY"), secret("ALPACA_SECRET_KEY")
        if not key or not sec:
            raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY in .env (free paper account at alpaca.markets).")
        self.cfg = cfg
        self.client = StockHistoricalDataClient(key, sec)
        self.news_client = NewsClient(key, sec)
        live = cfg["mode"] == "live" and cfg.get("allow_live")
        self.trading = TradingClient(key, sec, paper=not live)
        self.cache_dir = Path(cfg["paths"]["cache"])
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ---- helpers
    def _feed(self, feed):
        from alpaca.data.enums import DataFeed
        return DataFeed.SIP if (feed or "").lower() == "sip" else DataFeed.IEX

    def _retry(self, fn, *args, **kw):
        for attempt in range(5):
            try:
                return fn(*args, **kw)
            except Exception as e:  # rate limits / transient network errors
                wait = 3 * (attempt + 1)
                log.warning("Alpaca call failed (%s); retrying in %ss", str(e)[:160], wait)
                time.sleep(wait)
        return fn(*args, **kw)

    # ---- universe / assets
    def universe(self) -> list[str]:
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest
        assets = self._retry(self.trading.get_all_assets,
                             GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY))
        ex = set(self.cfg["universe"]["exchanges"])
        out = []
        for a in assets:
            exch = getattr(a.exchange, "value", str(a.exchange))
            if a.tradable and exch in ex and is_common_stock(a.symbol, a.name or ""):
                out.append(a.symbol)
        return sorted(set(out))

    def asset_info(self, symbols) -> dict:
        info = {}
        for s in symbols:
            try:
                a = self.trading.get_asset(s)
                info[s] = {"shortable": bool(a.shortable), "easy_to_borrow": bool(a.easy_to_borrow)}
            except Exception:
                info[s] = {"shortable": False, "easy_to_borrow": False}
        return info

    # ---- bars
    def _bars(self, symbols, start, end, timeframe, feed) -> dict[str, pd.DataFrame]:
        from alpaca.data.enums import Adjustment
        from alpaca.data.requests import StockBarsRequest
        out: dict[str, pd.DataFrame] = {}
        for chunk in _chunks(symbols, 200):
            req = StockBarsRequest(symbol_or_symbols=chunk, timeframe=timeframe, start=start, end=end,
                                   adjustment=Adjustment.SPLIT, feed=self._feed(feed))
            bs = self._retry(self.client.get_stock_bars, req)
            df = bs.df
            if df is None or df.empty:
                continue
            for sym, g in df.groupby(level=0):
                g = g.droplevel(0)[COLS].astype(float)
                out[sym] = g
        return out

    def daily_bars(self, symbols, start: date, end: date | None = None, feed=None) -> dict[str, pd.DataFrame]:
        from alpaca.data.timeframe import TimeFrame
        feed = feed or self.cfg["data"]["daily_feed"]
        end_dt = datetime.combine(end, datetime.min.time(), ET) + timedelta(days=1) if end else None
        if feed == "sip":  # free plans may not query SIP inside the last 15 minutes
            lim = datetime.now(ET) - timedelta(minutes=16)
            end_dt = min(end_dt, lim) if end_dt else lim
        raw = self._bars(symbols, datetime.combine(start, datetime.min.time(), ET), end_dt, TimeFrame.Day, feed)
        for s, g in raw.items():
            g.index = pd.DatetimeIndex([t.tz_convert(ET).date() for t in g.index]).normalize()
            raw[s] = g[~g.index.duplicated(keep="last")]
        return raw

    def daily_panel_cached(self, symbols, days: int, feed=None) -> dict[str, pd.DataFrame]:
        """Keeps a local cache so the nightly scan only downloads the last few days."""
        feed = feed or self.cfg["data"]["daily_feed"]
        path = self.cache_dir / f"daily_{feed}.pkl"
        cache: dict[str, pd.DataFrame] = {}
        if path.exists():
            try:
                cache = pickle.loads(path.read_bytes())
            except Exception:
                cache = {}
        now = datetime.now(ET)
        today = now.date()
        start_full = today - timedelta(days=int(days * 1.5))
        have = {s for s, df in cache.items() if len(df) and df.index[-1].date() >= today - timedelta(days=10)}
        fresh = [s for s in symbols if s in have]
        missing = [s for s in symbols if s not in have]
        if fresh:
            recent = self.daily_bars(fresh, today - timedelta(days=12), today, feed)
            for s, g in recent.items():
                old = cache.get(s)
                if old is not None and split_mismatch(old, g):
                    missing.append(s)          # a split/adjustment changed history: reload it whole
                    continue
                merged = g if old is None else pd.concat([old[old.index < g.index[0]], g])
                cache[s] = merged.iloc[-int(days * 1.2):]
        if missing:
            log.info("Downloading %d symbols of full history (first run is slow)...", len(missing))
            cache.update(self.daily_bars(missing, start_full, today, feed))
        path.write_bytes(pickle.dumps(cache))
        out = {s: cache[s] for s in symbols if s in cache}
        return drop_unfinished_day(out, now)

    def intraday_bars(self, symbols, start: datetime, end: datetime | None = None, minutes: int = 1,
                      feed=None) -> dict[str, pd.DataFrame]:
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
        tf = TimeFrame(minutes, TimeFrameUnit.Minute)
        raw = self._bars(symbols, start, end, tf, feed or self.cfg["data"]["intraday_feed"])
        for s, g in raw.items():
            g.index = g.index.tz_convert(ET)
        return raw

    def snapshots(self, symbols, feed=None) -> dict[str, dict]:
        from alpaca.data.requests import StockSnapshotRequest
        out = {}
        for chunk in _chunks(symbols, 500):
            req = StockSnapshotRequest(symbol_or_symbols=chunk, feed=self._feed(feed or self.cfg["data"]["intraday_feed"]))
            snaps = self._retry(self.client.get_stock_snapshot, req)
            for s, sn in snaps.items():
                if sn is None:
                    continue
                d, pdb, lt, mb = sn.daily_bar, sn.previous_daily_bar, sn.latest_trade, sn.minute_bar
                out[s] = {
                    "price": float(lt.price) if lt else (float(d.close) if d else None),
                    "open": float(d.open) if d else None,
                    "high": float(d.high) if d else None,
                    "low": float(d.low) if d else None,
                    "volume": float(d.volume) if d else None,
                    "prev_close": float(pdb.close) if pdb else None,
                    "time": lt.timestamp if lt else None,
                    "bar_open": float(mb.open) if mb else None,
                    "bar_high": float(mb.high) if mb else None,
                    "bar_low": float(mb.low) if mb else None,
                }
        return out

    def news_headlines(self, symbols, since: datetime) -> dict[str, str]:
        from alpaca.data.requests import NewsRequest
        out: dict[str, str] = {}
        for chunk in _chunks(symbols, 40):
            try:
                ns = self.news_client.get_news(NewsRequest(symbols=",".join(chunk), start=since, limit=50))
                items = ns.data.get("news", []) if hasattr(ns, "data") else []
                for n in items:
                    for s in n.symbols:
                        if s in chunk and s not in out:
                            out[s] = n.headline
            except Exception as e:
                log.warning("news lookup failed: %s", e)
        return out

    # ---- calendar
    def trading_days(self, start: date, end: date) -> list[date]:
        from alpaca.trading.requests import GetCalendarRequest
        cal = self._retry(self.trading.get_calendar, GetCalendarRequest(start=start, end=end))
        return [c.date for c in cal]

    def session_close(self, d: date) -> datetime | None:
        """Close time for day d in New York time (13:00 on half days); None if closed."""
        from alpaca.trading.requests import GetCalendarRequest
        cal = self._retry(self.trading.get_calendar, GetCalendarRequest(start=d, end=d))
        for c in cal:
            if c.date == d:
                cl = c.close
                if isinstance(cl, datetime):
                    return cl.replace(tzinfo=ET) if cl.tzinfo is None else cl.astimezone(ET)
                h, m = str(cl)[:5].split(":")
                return datetime.combine(d, datetime.min.time(), ET).replace(hour=int(h), minute=int(m))
        return None


def is_common_stock(symbol: str, name: str) -> bool:
    """Drops warrants, units, rights and preferred shares (they look like huge movers but aren't his trades)."""
    if "." in symbol or "/" in symbol or "-" in symbol:
        return False
    n = name.lower()
    if any(w in n for w in (" warrant", " unit", " right", "preferred", "depositary share", " notes due")):
        return False
    if len(symbol) == 5 and symbol[-1] in "WRU" and ("acquisition" in n or "warrant" in n or "unit" in n or "right" in n):
        return False
    return True


def split_mismatch(old: pd.DataFrame, new: pd.DataFrame, tol: float = 0.02) -> bool:
    """True when overlapping closes disagree, i.e. a split adjusted history since we cached it."""
    common = old.index.intersection(new.index)
    if len(common) == 0:
        return False
    a, b = old.loc[common, "close"], new.loc[common, "close"]
    return bool(((a / b - 1).abs() > tol).any())


def drop_unfinished_day(frames: dict, now: datetime, ready_at=(16, 15)) -> dict:
    """Before ~16:15 New York time today's daily bar is still forming; scanning it would be wrong."""
    if (now.hour, now.minute) >= ready_at:
        return frames
    today = pd.Timestamp(now.date())
    return {s: (df[df.index < today] if len(df) and df.index[-1] >= today else df) for s, df in frames.items()}


# =========================================================================== synthetic
class SyntheticData:
    """Fake market for the demo and tests. Results on it mean nothing about real markets."""

    def __init__(self, n_symbols: int = 300, days: int = 750, seed: int = 7, end: date | None = None,
                 plant_rate: float = 0.006):
        self.rng = np.random.default_rng(seed)
        end = end or date(2026, 12, 4)
        self.dates = pd.bdate_range(end=end, periods=days)
        self.panel: dict[str, pd.DataFrame] = {}
        self.planted: dict[str, list] = {}
        self.now = None
        self.panel["QQQ"] = self._index_series(0.0006, 0.012, uptrend_end=True)
        self.panel["SPY"] = self._index_series(0.0004, 0.009)
        for k in range(n_symbols):
            sym = f"S{k:03d}"
            self.panel[sym] = self._stock(sym, plant_rate)
        # guaranteed setups on the last day so the demo scan finds something
        self.panel["BRKOUT"] = self._stock("BRKOUT", 0, force_end="breakout")
        self.panel["PARAB"] = self._stock("PARAB", 0, force_end="parabolic")
        self.today_intraday: dict[str, pd.DataFrame] = {}

    def _index_series(self, mu, vol, uptrend_end=False):
        r = self.rng.normal(mu, vol, len(self.dates))
        if uptrend_end:
            r[-25:] = np.abs(r[-25:]) * 0.5 + 0.002
        c = 300 * np.exp(np.cumsum(r))
        return self._ohlc_from_close(c, vol * 0.8, vol_base=5e7)

    def _ohlc_from_close(self, c, rng_pct, vol_base=1e6):
        n = len(c)
        o = np.r_[c[0], c[:-1]] * (1 + self.rng.normal(0, rng_pct / 4, n))
        hi = np.maximum(o, c) * (1 + np.abs(self.rng.normal(rng_pct / 2, rng_pct / 4, n)))
        lo = np.minimum(o, c) * (1 - np.abs(self.rng.normal(rng_pct / 2, rng_pct / 4, n)))
        v = vol_base * np.exp(self.rng.normal(0, 0.3, n))
        return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": v}, index=self.dates)

    def _stock(self, sym, plant_rate, force_end=None):
        n = len(self.dates)
        dvol = self.rng.uniform(0.012, 0.03)
        r = self.rng.normal(0.0003, dvol, n)
        rngp = np.full(n, dvol * 2.2)
        vol_mult = np.ones(n)
        t = 80
        self.planted[sym] = []
        while t < n - 60:
            if self.rng.random() < plant_rate:
                kind = "breakout" if self.rng.random() < 0.85 else "parabolic"
                works = self.rng.random() < (0.4 if kind == "breakout" else 0.6)
                L = self._plant(kind, r, rngp, vol_mult, t, n, works=works)
                self.planted[sym].append((kind, str(self.dates[t].date())))
                t += L
            else:
                t += 1
        if force_end == "breakout":
            r[-80:] = self.rng.normal(0.0005, 0.01, 80)
            rngp[-80:] = 0.06
            r[-27:-12] = self.rng.normal(0.055, 0.01, 15)          # ~120% run
            r[-12:] = self.rng.normal(0.001, 0.006, 12)            # tight, orderly pause
            rngp[-27:-12] = 0.09
            rngp[-12:] = np.linspace(0.07, 0.03, 12)
            vol_mult[-12:] = np.linspace(1.0, 0.5, 12)
        if force_end == "parabolic":
            r[-80:] = self.rng.normal(0.003, 0.02, 80)
            r[-5:] = [0.25, 0.3, 0.35, 0.3, 0.28]
            rngp[-5:] = 0.15
            vol_mult[-5:] = 6
        c = 20 * np.exp(np.cumsum(r))
        df = self._ohlc_from_close(c, 0.0, vol_base=self.rng.uniform(3e5, 5e6))
        o = np.r_[c[0], c[:-1]] * np.exp(self.rng.normal(0, rngp / 6))
        hi = np.maximum(o, c) * (1 + np.abs(self.rng.normal(rngp / 2.2, rngp / 6)))
        lo = np.minimum(o, c) * (1 - np.abs(self.rng.normal(rngp / 2.2, rngp / 6)))
        df["open"], df["high"], df["low"] = o, hi, lo
        df["volume"] = df["volume"] * vol_mult
        return df

    def _plant(self, kind, r, rngp, vm, t, n, works=True, until_pivot=False):
        """Writes a pattern into the return series starting at t; returns its length."""
        if kind == "breakout":
            run, cons = 15, 18
            idx = np.arange(t - run - cons, t)
            r[t - run - cons: t - cons] = self.rng.normal(0.035, 0.015, run)      # ~60%+ move
            drift = np.linspace(-0.004, 0.003, cons)
            r[t - cons: t] = drift + self.rng.normal(0, 0.008, cons)
            rngp[t - run - cons: t - cons] = 0.09
            rngp[t - cons: t] = np.linspace(0.08, 0.035, cons)
            vm[t - cons: t] = np.linspace(1.0, 0.5, cons)
            if until_pivot:
                return len(idx)
            if t < n - 30:
                if works:
                    r[t] = 0.08; r[t + 1: t + 25] = self.rng.normal(0.012, 0.02, 24)
                else:
                    r[t] = 0.03; r[t + 1: t + 6] = self.rng.normal(-0.02, 0.02, 5)
                rngp[t] = 0.10; vm[t] = 3
            return 30
        # parabolic
        r[t - 5: t] = self.rng.normal(0.22, 0.05, 5)
        rngp[t - 5: t] = 0.14
        vm[t - 5: t] = 5
        if t < n - 15:
            r[t: t + 8] = self.rng.normal(-0.07 if works else 0.03, 0.03, 8)
        return 15

    # ---- provider interface
    def universe(self):
        return [s for s in self.panel if s not in ("QQQ", "SPY")]

    def daily_bars(self, symbols, start=None, end=None, feed=None):
        out = {}
        for s in symbols:
            df = self.panel.get(s)
            if df is None:
                continue
            m = pd.Series(True, index=df.index)
            if start is not None:
                m &= df.index >= pd.Timestamp(start)
            if end is not None:
                m &= df.index <= pd.Timestamp(end)
            out[s] = df[m.to_numpy()]
        return out

    def daily_panel_cached(self, symbols, days, feed=None):
        return self.daily_bars(symbols)

    def asset_info(self, symbols):
        return {s: {"shortable": True, "easy_to_borrow": True} for s in symbols}

    def news_headlines(self, symbols, since):
        return {}

    def trading_days(self, start, end):
        return [d.date() for d in pd.bdate_range(start, end)]

    def session_close(self, d):
        return datetime.combine(d, datetime.min.time(), ET).replace(hour=16)

    def set_intraday(self, symbol: str, bars: pd.DataFrame):
        self.today_intraday[symbol] = bars

    def intraday_bars(self, symbols, start, end=None, minutes=1, feed=None):
        out = {}
        for s in symbols:
            b = self.today_intraday.get(s)
            if b is None:
                continue
            b = b[b.index >= start]
            if end is not None:
                b = b[b.index < end]
            if minutes > 1:
                b = b.resample(f"{minutes}min", origin="start").agg(
                    {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
            out[s] = b
        return out

    def snapshots(self, symbols, feed=None, now: datetime | None = None):
        now = now or self.now
        out = {}
        for s in symbols:
            b = self.today_intraday.get(s)
            daily = self.panel.get(s)
            if b is None or daily is None:
                continue
            if now is not None:
                b = b[b.index <= now]
            if b.empty:
                continue
            out[s] = {"price": float(b["close"].iloc[-1]), "open": float(b["open"].iloc[0]),
                      "high": float(b["high"].max()), "low": float(b["low"].min()),
                      "volume": float(b["volume"].sum()), "prev_close": float(daily["close"].iloc[-1]),
                      "time": b.index[-1]}
        return out


def make_intraday_path(open_px, high, low, close, volume, day: date, up_first=False, minutes=390):
    """1-minute bars that visit low then high (or high then low) - used in tests and the demo."""
    t0 = datetime.combine(day, datetime.min.time(), ET).replace(hour=9, minute=30)
    idx = pd.date_range(t0, periods=minutes, freq="1min")
    a, b = (high, low) if up_first else (low, high)
    k1, k2 = minutes // 4, minutes // 2
    path = np.r_[np.linspace(open_px, a, k1), np.linspace(a, b, k2 - k1), np.linspace(b, close, minutes - k2)]
    hi = path * 1.0005
    lo = path * 0.9995
    hi[np.argmax(path)] = max(hi.max(), high); lo[np.argmin(path)] = min(lo.min(), low)
    return pd.DataFrame({"open": np.r_[open_px, path[:-1]], "high": np.maximum(hi, np.r_[open_px, path[:-1]]),
                         "low": np.minimum(lo, np.r_[open_px, path[:-1]]), "close": path,
                         "volume": np.full(minutes, volume / minutes)}, index=idx)
