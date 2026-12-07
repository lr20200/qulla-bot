"""Daily-bar backtest of the three setups with his risk and exit rules.

Daily bars cannot show the opening range, so entries are approximated:
  breakout  -> buy at the pivot; if it opens above the pivot, at open + 1/4 ADR (a stand-in for the ORH)
  EP        -> gap >= 10% and full-day volume >= 3x average; buy at open + 1/4 ADR
  parabolic -> short at open - 1/4 ADR if the day trades there
and the stop is the day's final low/high. Daily bars can't tell whether that
low came before or after the entry, so the test runs two ways:
  optimistic  -> never stopped out on the entry day
  pessimistic -> stopped out on the entry day whenever the day closes against the trade
  harsh       -> the stop sits where it would have been in the morning (at most 1/4 ADR beyond
                 the open), and the trade is stopped whenever the day's range crosses it
The harsh run is the closest daily-bar stand-in for real trading. Paper trading is the honest test.

Setups are found with the same code as the live scan (scanner.find_setups).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .indicators import Panel, trail_ma_for
from .scanner import find_setups
from .setups import evaluate_ep, market_regime

log = logging.getLogger("qulla")


@dataclass
class Pos:
    k: int              # column in the panel
    sym: str
    setup: str
    side: int           # +1 long, -1 short
    entry_t: int
    entry: float
    stop: float
    qty: float
    init_qty: float
    init_stop: float
    trail: int
    partial: bool = False
    cover1: bool = False
    pnl: float = 0.0
    exits: list = field(default_factory=list)


def run_backtest(frames: dict[str, pd.DataFrame], cfg, start=None, end=None,
                 setups=("breakout", "ep", "parabolic"), slippage_pct: float = 0.1,
                 starting_equity: float | None = None, same_day: str = "optimistic",
                 ep_volume_filter: bool = True, minutes=None) -> dict:
    """ep_volume_filter uses the gap day's FULL volume, which is not known at the morning entry
    (look-ahead). Set False for an honest test of EPs on daily bars.
    minutes: a minute-bar source (intraday.AlpacaMinutes or RandomPathMinutes). When given, every
    entry is replayed minute by minute with the live engine's rules and same_day is ignored."""
    from .intraday import simulate_entry
    idx_sym = cfg["regime"]["index"]
    master = frames[idx_sym].index
    syms = [s for s in frames if s not in (idx_sym, *cfg["regime"]["also_report"]) and len(frames[s])]
    a_cfg, ex, e = cfg["account"], cfg["exits"], cfg["episodic_pivot"]
    slip = slippage_pct / 100
    run_cfg = {**cfg, "breakout": {**cfg["breakout"], "enabled": "breakout" in setups},
               "parabolic_short": {**cfg["parabolic_short"], "enabled": "parabolic" in setups}}

    P = Panel(frames, syms, master)
    O, H, L, C, V = P.open, P.high, P.low, P.close, P.volume
    SMA = {10: P.sma10, 20: P.sma20, 50: P.sma50}
    regime_mult = np.array([market_regime(frames[idx_sym]["close"], cfg, idx_sym, upto=t).size_multiplier
                            for t in range(len(master))])
    if "ep" in setups:
        gap = (O / np.roll(C, 1, axis=0) - 1) * 100
        gap[0] = np.nan
        roc63 = (C / np.roll(C, 63, axis=0) - 1) * 100
        roc63[:63] = np.nan
        ep_liquid = P.liquid(e["min_avg_dollar_volume"], e["min_price"])
        with np.errstate(invalid="ignore"):
            ep_signal = np.zeros_like(C, dtype=bool)
            vol_ok = (V[1:] >= 3 * P.avg_vol50[:-1]) if (ep_volume_filter and minutes is None) else True
            ep_signal[1:] = ((gap[1:] >= e["min_gap_pct"]) & vol_ok & ep_liquid[:-1]
                             & ~(roc63[:-1] > e["max_prior_runup_pct"]))

    t0 = master.searchsorted(pd.Timestamp(start)) if start else 200
    t1 = master.searchsorted(pd.Timestamp(end), side="right") - 1 if end else len(master) - 1
    t0 = max(t0, 200)

    cash = float(starting_equity or a_cfg["virtual_starting_equity"])
    positions: dict[str, Pos] = {}
    cooldown: dict[str, int] = {}
    trades, curve = [], []
    watch_b, watch_p = [], []

    def mark(t):
        v = cash
        for p in positions.values():
            c = C[t, p.k]
            v += p.side * p.qty * (c if not np.isnan(c) else p.entry)
        return v

    def close_part(p: Pos, qty, price, t, reason):
        nonlocal cash
        price = price * (1 - slip) if p.side > 0 else price * (1 + slip)
        cash += p.side * qty * price
        p.pnl += p.side * qty * (price - p.entry)
        p.qty -= qty
        p.exits.append((str(master[t].date()), reason, round(price, 4), qty))
        if p.qty <= 1e-9:
            if p.side < 0 and reason == "stop":
                cooldown[p.sym] = t + cfg["parabolic_short"]["cooldown_days"]
            risk = abs(p.entry - p.init_stop) * p.init_qty
            trades.append({"symbol": p.sym, "setup": p.setup, "side": "long" if p.side > 0 else "short",
                           "entry_date": str(master[p.entry_t].date()), "exit_date": str(master[t].date()),
                           "days": t - p.entry_t, "entry": round(p.entry, 4), "init_stop": round(p.init_stop, 4),
                           "pnl": round(p.pnl, 2), "r": round(p.pnl / risk, 2) if risk else 0.0,
                           "exit_reason": reason, "exits": p.exits})
            positions.pop(p.sym, None)

    for t in range(t0, t1 + 1):
        # ---------------- intraday: stops and short targets on existing positions
        for p in list(positions.values()):
            k = p.k
            o, h, l = O[t, k], H[t, k], L[t, k]
            if np.isnan(o):
                continue
            if p.side > 0 and l <= p.stop:
                close_part(p, p.qty, min(o, p.stop), t, "stop"); continue
            if p.side < 0 and h >= p.stop:
                close_part(p, p.qty, max(o, p.stop), t, "stop"); continue
            if p.side < 0:
                t10, t20 = SMA[10][t - 1, k], SMA[20][t - 1, k]   # cover targets follow the averages
                if np.isnan(t10) or np.isnan(t20):
                    continue
                if not p.cover1 and l <= t10:
                    close_part(p, max(1, p.qty // 2), min(o, t10), t, "target 10d")
                    p.cover1 = True; p.stop = min(p.stop, p.entry)
                if p.sym in positions and l <= t20:
                    close_part(p, p.qty, min(o, t20), t, "target 20d")

        # ---------------- intraday: new entries from last night's watchlist
        mult = regime_mult[t - 1]
        equity = mark(t - 1)
        cands = []   # (priority, column, setup, side, entry, stop, adr, pivot)
        if mult > 0:
            for w in watch_b:
                k = P.col[w.symbol]
                o, h = O[t, k], H[t, k]
                if np.isnan(o) or h <= w.pivot:
                    continue
                entry = w.pivot if o < w.pivot else o * (1 + 0.25 * w.adr / 100)
                if h >= entry or minutes is not None:
                    cands.append((w.score + 10, k, "breakout", 1, entry, L[t, k], w.adr, w.pivot))
            if "ep" in setups:
                # same ranking and cap as the live morning EP scan
                eps = [evaluate_ep(P.symbols[k], C[t - 1, k], O[t, k], None, None,
                                   None if np.isnan(roc63[t - 1, k]) else roc63[t - 1, k], cfg)
                       for k in np.flatnonzero(ep_signal[t])]
                eps = sorted((x for x in eps if x), key=lambda x: (-x.score, -x.gap_pct))[: e["max_candidates"]]
                for x in eps:
                    k = P.col[x.symbol]
                    ad = P.adr20[t - 1, k] if not np.isnan(P.adr20[t - 1, k]) else max(x.gap_pct / 2, 5.0)  # as live
                    entry = O[t, k] * (1 + 0.25 * ad / 100)
                    if H[t, k] >= entry or minutes is not None:
                        cands.append((gap[t, k] / 10, k, "ep", 1, entry, L[t, k], ad, None))
        for w in watch_p:
            if cooldown.get(w.symbol, -1) >= t:
                continue
            k = P.col[w.symbol]
            o = O[t, k]
            if np.isnan(o):
                continue
            entry = o * (1 - 0.25 * w.adr / 100)
            if L[t, k] <= entry or minutes is not None:
                cands.append((5, k, "parabolic", -1, entry, H[t, k], w.adr, None))
        sims = {}
        if minutes is not None and cands:            # replay each candidate minute by minute
            minutes.prefetch([P.symbols[c[1]] for c in cands], master[t])
            kept = []
            for c in cands:
                k = c[1]
                bars = minutes.get(P.symbols[k], master[t], (O[t, k], H[t, k], L[t, k], C[t, k], V[t, k]))
                avg_v = P.avg_vol50[t - 1, k] if minutes.real_volume and c[2] == "ep" else None
                en = simulate_entry(bars, c[2], c[6], cfg, pivot=c[7], avg_day_volume=avg_v)
                if en:
                    sims[k] = en
                    kept.append(c)
            cands = sorted(kept, key=lambda c: sims[c[1]].minute)   # first come, first served, like live
        else:
            cands.sort(key=lambda c: -c[0])
        n_new = 0
        gross = sum(abs(p.qty * C[t - 1, p.k]) for p in positions.values() if not np.isnan(C[t - 1, p.k]))
        for _, k, setup, side, entry, stop, ad, _pv in cands:
            s = P.symbols[k]
            if s in positions or n_new >= a_cfg["max_new_trades_per_day"]:
                continue
            same_day_stop = False
            en = sims.get(k)
            if en is not None:
                entry, stop, same_day_stop = en.fill, en.stop, en.stopped
            elif same_day == "harsh":   # where the stop would have been when the order filled
                o = O[t, k]
                if side > 0:
                    morning = min(o, entry) * (1 - 0.25 * ad / 100)
                    same_day_stop = stop < morning          # the day traded below the morning stop
                    stop = max(stop, morning)
                else:
                    morning = max(o, entry) * (1 + 0.25 * ad / 100)
                    same_day_stop = stop > morning
                    stop = min(stop, morning)
            width = (entry / stop - 1) if side > 0 else (stop / entry - 1)
            if en is None and (width <= 0 or width * 100 > cfg["entry"]["max_stop_adr_multiple"] * ad):
                continue                         # (minute replays already applied the live check)
            risk_pct = a_cfg["short_risk_per_trade_pct"] if side < 0 else a_cfg["risk_per_trade_pct"] * mult
            fill = entry * (1 + slip) if side > 0 else entry * (1 - slip)
            qty = min(equity * risk_pct / 100 / abs(fill - stop),
                      equity * a_cfg["max_position_pct"] / 100 / fill,
                      max(0.0, equity * a_cfg["max_gross_exposure_pct"] / 100 - gross) / fill)
            qty = float(np.floor(qty))
            if qty < 1:
                continue
            cash -= side * qty * fill
            gross += qty * fill
            positions[s] = Pos(k, s, setup, side, t, fill, stop, qty, qty, stop, trail_ma_for(ad, ex["trail_ma"]))
            n_new += 1
            if en is not None:
                if en.stopped:
                    close_part(positions[s], qty, en.exit, t, "stop")
            elif same_day_stop or (same_day == "pessimistic" and ((side > 0 and C[t, k] < fill) or (side < 0 and C[t, k] > fill))):
                close_part(positions[s], qty, stop, t, "stop")

        # ---------------- end of day: partials and trailing exits (longs)
        for p in list(positions.values()):
            if p.side < 0:
                continue
            c = C[t, p.k]
            if np.isnan(c):
                continue
            dh = t - p.entry_t
            ma = SMA.get(p.trail, P.sma50)[t, p.k]
            if dh >= ex["trail_starts_day"] and not np.isnan(ma) and c < ma:
                close_part(p, p.qty, c, t, f"close<{p.trail}d"); continue
            if not p.partial and ex["partial_after_days"] <= dh <= ex["partial_until_day"] and c > p.entry:
                q = np.floor(p.qty * ex["partial_fraction"])
                if q >= 1:
                    close_part(p, q, c, t, "partial")
                    p.partial = True
                    if ex["breakeven_after_partial"]:
                        p.stop = max(p.stop, p.entry)

        curve.append((master[t], mark(t)))

        # ---------------- night: tomorrow's watchlists, same code as the live scan
        watch_b, watch_p, _ = find_setups(P, t, run_cfg)

    for p in list(positions.values()):   # close what is still open at the last price
        c = C[t1, p.k]
        close_part(p, p.qty, c if not np.isnan(c) else p.entry, t1, "end of test")

    eq = pd.Series(dict(curve)).astype(float)
    return {"equity": eq, "trades": pd.DataFrame(trades), "stats": summarize(eq, pd.DataFrame(trades))}


def summarize(eq: pd.Series, tr: pd.DataFrame) -> dict:
    if eq.empty:
        return {}
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    dd = (eq / eq.cummax() - 1).min()
    s = {"start": str(eq.index[0].date()), "end": str(eq.index[-1].date()),
         "start_equity": round(eq.iloc[0], 0), "end_equity": round(eq.iloc[-1], 0),
         "total_return_pct": round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 1),
         "cagr_pct": round(((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) * 100, 1),
         "max_drawdown_pct": round(dd * 100, 1), "trades": int(len(tr))}
    if len(tr):
        w, l = tr[tr.r > 0], tr[tr.r <= 0]
        s.update({"win_rate_pct": round(len(w) / len(tr) * 100, 1),
                  "avg_win_r": round(w.r.mean(), 2) if len(w) else 0.0,
                  "avg_loss_r": round(l.r.mean(), 2) if len(l) else 0.0,
                  "expectancy_r": round(tr.r.mean(), 2),
                  "best_r": round(tr.r.max(), 1),
                  "profit_factor": round(w.pnl.sum() / -l.pnl.sum(), 2) if len(l) and l.pnl.sum() < 0 else None,
                  "avg_days_held": round(tr.days.mean(), 1),
                  "by_setup": {k: {"trades": int(len(g)), "win_rate_pct": round((g.r > 0).mean() * 100, 1),
                                   "expectancy_r": round(g.r.mean(), 2)} for k, g in tr.groupby("setup")}})
    return s


def run_both(frames, cfg, start=None, end=None, **kw) -> dict:
    """Three runs, from flattering to strict. EPs use the full-day volume only in the optimistic run."""
    return {"optimistic": run_backtest(frames, cfg, start, end, same_day="optimistic", **kw),
            "pessimistic": run_backtest(frames, cfg, start, end, same_day="pessimistic", ep_volume_filter=False, **kw),
            "harsh": run_backtest(frames, cfg, start, end, same_day="harsh", ep_volume_filter=False, **kw)}


def save_report(res: dict, out_dir: str | Path, title: str = "Backtest") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res["trades"].to_csv(out / "trades.csv", index=False)
    res["equity"].to_csv(out / "equity.csv", header=["equity"])
    st = res["stats"]
    lines = [f"# {title}", "", "Daily-bar approximation; optimistic on same-day stops. See qulla/backtest.py.", ""]
    for k, v in st.items():
        if k != "by_setup":
            lines.append(f"- {k}: {v}")
    for k, v in (st.get("by_setup") or {}).items():
        lines.append(f"- {k}: {v}")
    (out / "summary.md").write_text("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        eq = res["equity"]
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        ax1.plot(eq.index, eq.values, color="#2a6fdb", lw=1.4)
        ax1.set_title(title, loc="left", fontsize=12)
        ax1.set_ylabel("Equity ($)")
        ax1.grid(alpha=0.25)
        ddv = (eq / eq.cummax() - 1) * 100
        ax2.fill_between(ddv.index, ddv.values, 0, color="#d64545", alpha=0.35, lw=0)
        ax2.set_ylabel("Drawdown %")
        ax2.grid(alpha=0.25)
        for ax in (ax1, ax2):
            ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "equity.png", dpi=130)
        plt.close(fig)
    except Exception as e:
        log.warning("chart failed: %s", e)
    return out
