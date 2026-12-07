"""Indicators he uses: simple moving averages, ADR%, momentum, dollar volume.

`Panel` computes them for every stock at once (one vectorised pass over a
dates x symbols grid). The live scan and the backtest both use it, so they do
exactly the same math.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OHLCV = ["open", "high", "low", "close", "volume"]


def rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Column-wise n-day mean on a 2-D array; NaN unless all n values exist (like pandas min_periods=n)."""
    valid = ~np.isnan(x)
    cs = np.cumsum(np.where(valid, x, 0.0), axis=0)
    cnt = np.cumsum(valid, axis=0)
    out = np.full(x.shape, np.nan)
    if len(x) < n:
        return out
    s = cs[n - 1:].copy()
    s[1:] -= cs[:-n]
    c = cnt[n - 1:].copy()
    c[1:] -= cnt[:-n]
    out[n - 1:] = np.where(c == n, s / n, np.nan)
    return out


def rolling_min(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    if len(x) >= n:
        out[n - 1:] = np.lib.stride_tricks.sliding_window_view(x, n, axis=0).min(axis=-1)
    return out


def pct_rank_rows(x: np.ndarray) -> np.ndarray:
    """Percentile rank (0-100] of each value within its row, ignoring NaN."""
    nan = np.isnan(x)
    order = np.argsort(np.where(nan, np.inf, x), axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(x.shape[1])[None, :].repeat(x.shape[0], 0), axis=1)
    n = (~nan).sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (r + 1) / n * 100.0
    out[nan] = np.nan
    return out


class Panel:
    """dates x symbols matrices of prices and indicators. Columns are contiguous in memory,
    so `arrays(k)` hands one symbol's history to the setup detectors without copying."""

    def __init__(self, frames: dict[str, pd.DataFrame], symbols: list[str], index: pd.Index):
        self.symbols = list(symbols)
        self.index = index
        self.col = {s: k for k, s in enumerate(self.symbols)}
        T, N = len(index), len(self.symbols)
        raw = {name: np.full((T, N), np.nan, order="F") for name in OHLCV}
        for k, s in enumerate(self.symbols):
            df = frames[s]
            pos = index.get_indexer(df.index)
            ok = pos >= 0
            vals = df[OHLCV].to_numpy(dtype=float)[ok]
            for j, name in enumerate(OHLCV):
                raw[name][pos[ok], k] = vals[:, j]
        c, v, h, l = raw["close"], raw["volume"], raw["high"], raw["low"]
        with np.errstate(invalid="ignore", divide="ignore"):
            mats = {**raw,
                    "sma10": rolling_mean(c, 10), "sma20": rolling_mean(c, 20), "sma50": rolling_mean(c, 50),
                    "adr20": rolling_mean(h / l - 1.0, 20) * 100.0,
                    "avg_vol50": rolling_mean(v, 50), "avg_dvol20": rolling_mean(c * v, 20)}
        self.m = {k: np.asfortranarray(x) for k, x in mats.items()}
        have = np.cumsum(~np.isnan(c), axis=0)
        self.full = np.zeros((T, N), dtype=bool)
        if T >= 130:
            self.full[129:] = (have[129:] - np.vstack([np.zeros((1, N)), have[:-130]])) >= 130
        self._memo: dict = {}
        up = np.zeros((T, N), dtype=bool)
        up[1:] = c[1:] > c[:-1]
        self.streak = np.zeros((T, N), dtype=np.int32)
        for t in range(1, T):
            self.streak[t] = (self.streak[t - 1] + 1) * up[t]

    def __getattr__(self, name):
        m = self.__dict__.get("m")
        if m is not None and name in m:
            return m[name]
        raise AttributeError(name)

    def arrays(self, k: int) -> dict:
        return {name: mat[:, k] for name, mat in self.m.items()}

    def _cached(self, key, fn):
        if key not in self._memo:
            self._memo[key] = fn()
        return self._memo[key]

    def liquid(self, min_dollar_volume: float, min_price: float, min_adr: float = 0.0):
        return self._cached(("liquid", min_dollar_volume, min_price, min_adr),
                            lambda: self._liquid(min_dollar_volume, min_price, min_adr))

    def _liquid(self, min_dollar_volume, min_price, min_adr):
        with np.errstate(invalid="ignore"):
            ok = (self.m["avg_dvol20"] >= min_dollar_volume) & (self.m["close"] >= min_price) & self.full
            if min_adr:
                ok &= self.m["adr20"] >= min_adr
        return ok

    def momentum_ranks(self, periods, min_dollar_volume: float, min_price: float) -> np.ndarray:
        """Best percentile rank (0-100) of % gain over any period, ranked among liquid stocks only."""
        return self._cached(("ranks", tuple(periods), min_dollar_volume, min_price),
                            lambda: self._ranks(periods, self.liquid(min_dollar_volume, min_price)))

    def _ranks(self, periods, mask) -> np.ndarray:
        c = self.m["close"]
        best = np.full(c.shape, np.nan)
        for p in periods:
            g = np.full(c.shape, np.nan)
            with np.errstate(invalid="ignore", divide="ignore"):
                g[p:] = c[p:] / c[:-p] - 1
            g[~mask] = np.nan
            best = np.fmax(best, pct_rank_rows(g))
        return best

    def gain_from_low(self, days: int) -> np.ndarray:
        """close / lowest low of the last `days` days - 1, in percent (parabolic pre-filter)."""
        return self._cached(("gain", days), lambda: self._gain(days))

    def _gain(self, days):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.m["close"] / rolling_min(self.m["low"], days) - 1) * 100


def trail_ma_for(adr: float, setting) -> int:
    """'auto' = 10-day for very fast stocks (ADR >= 10%), else 20-day."""
    if str(setting).lower() == "auto":
        return 10 if adr >= 10 else 20
    return int(setting)


def consecutive_up_closes(close: np.ndarray, i: int) -> int:
    k = 0
    while i - k - 1 >= 0 and close[i - k] > close[i - k - 1]:
        k += 1
    return k
