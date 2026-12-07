"""Nightly scan: market regime, momentum leaders, breakout and parabolic watchlists."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from .indicators import Panel
from .setups import Regime, detect_breakout, detect_parabolic, market_regime

log = logging.getLogger("qulla")


@dataclass
class ScanResult:
    date: str
    regime: Regime
    other_regimes: list
    breakouts: list = field(default_factory=list)
    parabolics: list = field(default_factory=list)
    leaders: int = 0
    universe_size: int = 0
    liquid: dict = field(default_factory=dict)   # symbol -> {prev_close, adr, avg_vol20, roc63}


def find_setups(P: Panel, t: int, cfg, day: str = "") -> tuple[list, list, int]:
    """Breakout and parabolic candidates at the close of day t. Shared by the scan and the backtest."""
    u = cfg["universe"]
    brk, par, n_leaders = [], [], 0
    if cfg["breakout"]["enabled"]:
        liq = P.liquid(u["min_avg_dollar_volume"], u["min_price"])[t]
        ranks = np.nan_to_num(P.momentum_ranks(u["momentum_periods"], u["min_avg_dollar_volume"], u["min_price"])[t])
        leaders = liq & (ranks >= 100 - u["momentum_top_pct"])
        n_leaders = int(leaders.sum())
        for k in np.flatnonzero(leaders & (np.nan_to_num(P.adr20[t]) >= u["min_adr_pct"])):
            st = detect_breakout(P.arrays(k), t, cfg, P.symbols[k], day, float(ranks[k]))
            if st:
                brk.append(st)
    if cfg["parabolic_short"]["enabled"]:
        pc = cfg["parabolic_short"]
        gain = np.nan_to_num(P.gain_from_low(pc["gain_lookback_days"])[t])
        ok = (P.liquid(cfg["episodic_pivot"]["min_avg_dollar_volume"], 0)[t]
              & (P.streak[t] >= pc["min_up_days"])
              & (gain >= min(pc["large_cap_min_gain_pct"], pc["small_cap_min_gain_pct"])))
        for k in np.flatnonzero(ok):
            st = detect_parabolic(P.arrays(k), t, cfg, P.symbols[k], day)
            if st:
                par.append(st)
    brk.sort(key=lambda x: (-x.score, -x.rs_rank))
    par.sort(key=lambda x: -x.gain_pct)
    return brk[: cfg["breakout"]["max_watchlist"]], par, n_leaders


def run_scan(provider, cfg) -> ScanResult:
    idx_sym = cfg["regime"]["index"]
    symbols = provider.universe()
    log.info("Universe: %d symbols", len(symbols))
    frames = provider.daily_panel_cached(symbols + [idx_sym] + list(cfg["regime"]["also_report"]),
                                         cfg["data"]["history_days"])
    idx = frames.get(idx_sym)
    if idx is None or idx.empty:
        raise RuntimeError(f"No data for market index {idx_sym}; scan skipped")
    asof = idx.index[-1]
    regime = market_regime(idx["close"], cfg, idx_sym)
    others = [market_regime(frames[s]["close"], cfg, s) for s in cfg["regime"]["also_report"] if s in frames]

    stocks = [s for s in symbols if s in frames and len(frames[s]) > 130 and frames[s].index[-1] == asof]
    P = Panel(frames, stocks, idx.index)
    t = len(idx.index) - 1
    day = str(asof.date())
    brk, par, n_leaders = find_setups(P, t, cfg, day)
    if par and cfg["parabolic_short"]["require_easy_to_borrow"]:
        info = provider.asset_info([p.symbol for p in par])
        par = [p for p in par if info.get(p.symbol, {}).get("easy_to_borrow")]
    par = par[: cfg["parabolic_short"]["max_watchlist"]]

    # what the morning EP scan needs: liquid names with yesterday's close, ADR, 3-month gain
    ep = cfg["episodic_pivot"]
    liquid = {}
    c = P.close
    for k in np.flatnonzero(P.liquid(ep["min_avg_dollar_volume"], ep["min_price"])[t]):
        liquid[P.symbols[k]] = {
            "prev_close": float(c[t, k]),
            "adr": float(P.adr20[t, k]) if not np.isnan(P.adr20[t, k]) else None,
            "roc63": float((c[t, k] / c[t - 63, k] - 1) * 100) if t >= 63 and c[t - 63, k] > 0 else None,
        }
    log.info("Liquid: %d  momentum leaders: %d  breakouts: %d  parabolics: %d",
             len(liquid), n_leaders, len(brk), len(par))
    return ScanResult(day, regime, others, brk, par, n_leaders, len(symbols), liquid)


def format_scan(res: ScanResult) -> str:
    lines = [f"QULLA EVENING SCAN - {res.date}", res.regime.line()]
    lines += [r.line() for r in res.other_regimes]
    if res.regime.status == "RED":
        lines.append("Market filter RED: no new breakouts or EPs tomorrow (his 10/20 rule).")
    lines.append(f"Universe {res.universe_size}, momentum leaders {res.leaders}")
    lines.append("")
    lines.append(f"BREAKOUT WATCHLIST ({len(res.breakouts)}) - buy above max(pivot, 5-min ORH), stop = low of day")
    for b in res.breakouts:
        stars = "*" * b.score if b.score else "-"
        lines.append(f"{b.symbol:6} {stars:5} pivot {b.pivot:.2f} (last {b.last_close:.2f}) ADR {b.adr:.1f}% "
                     f"move +{b.prior_move_pct:.0f}%, base {b.consolidation_days}d / {b.pullback_pct:.0f}%, "
                     f"tight {b.tightness:.2f}")
    if res.parabolics:
        lines.append("")
        lines.append(f"PARABOLIC SHORT WATCH ({len(res.parabolics)}) - short below 5-min ORL, stop = high of day, cover at 10/20d")
        for p in res.parabolics:
            lines.append(f"{p.symbol:6} {'large' if p.large_cap else 'small'} +{p.gain_pct:.0f}% {p.up_days} up days, {p.extension_vs_sma10_pct:.0f}% above 10d, "
                         f"targets {p.sma10:.2f}/{p.sma20:.2f}")
    lines.append("")
    lines.append("EPs are found at the open (gap >= 10% on heavy volume).")
    return "\n".join(lines)
