"""The trading day: evening scan -> morning brief -> opening ranges -> triggers -> end-of-day exits."""
from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from .indicators import trail_ma_for
from .risk import position_size
from .scanner import format_scan, run_scan
from .setups import evaluate_ep, long_entry_ok, short_entry_ok

log = logging.getLogger("qulla")
ET = ZoneInfo("America/New_York")


def _hm(s: str) -> tuple[int, int]:
    h, m = s.split(":")
    return int(h), int(m)


class Engine:
    def __init__(self, cfg, provider, broker, notifier, state: dict | None = None, clock=None, earnings=None):
        self.cfg, self.data, self.broker, self.notify = cfg, provider, broker, notifier
        self.earnings = earnings
        self.state_path = Path(cfg["paths"]["state"])
        self.state = state if state is not None else self._load()
        for k, v in {"positions": {}, "plans": {}, "jobs_done": {}, "closed": [], "scan": None}.items():
            self.state.setdefault(k, v)
        self.clock = clock or (lambda: datetime.now(ET))

    # ------------------------------------------------------------------ persistence
    def _load(self) -> dict:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return {}

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, default=str))
        tmp.replace(self.state_path)

    def today(self) -> date:
        return self.clock().date()

    def equity(self) -> float:
        return self.broker.equity()

    def prev_trading_day(self, d: date) -> date | None:
        days = self.data.trading_days(d - timedelta(days=10), d - timedelta(days=1))
        return days[-1] if days else None

    def next_trading_day(self, d: date) -> date | None:
        days = self.data.trading_days(d + timedelta(days=1), d + timedelta(days=10))
        return days[0] if days else None

    # ------------------------------------------------------------------ 16:30 evening scan
    def evening_scan(self) -> str:
        res = run_scan(self.data, self.cfg)
        self.state["scan"] = {
            "date": res.date,
            "regime": asdict(res.regime),
            "other_regimes": [asdict(r) for r in res.other_regimes],
            "breakouts": [b.to_dict() for b in res.breakouts],
            "parabolics": [p.to_dict() for p in res.parabolics],
            "liquid": res.liquid,
        }
        self._refresh_position_history()
        msg = format_scan(res)
        if self.earnings and res.breakouts:
            nxt = self.next_trading_day(date.fromisoformat(res.date))
            flagged = [b.symbol for b in res.breakouts if nxt and
                       self.earnings.reports_before_next_session(b.symbol, nxt, self.next_trading_day(nxt) or nxt)]
            if flagged:
                msg += "\nReporting earnings around tomorrow (will be skipped): " + ", ".join(flagged)
        if res.regime.status != "GREEN" and self.state["positions"]:
            msg += ("\nMarket filter is not green while you hold positions. His post-2022 rule: size down and "
                    "get off margin when the market stalls, instead of waiting for stops.")
        msg += "\n\n" + self.positions_text()
        self.notify.send(msg)
        self.save()
        return msg

    def _refresh_position_history(self) -> None:
        held = list(self.state["positions"])
        if not held:
            return
        bars = self.data.daily_bars(held, self.today() - timedelta(days=60), self.today(), self.cfg["data"]["daily_feed"])
        for s in held:
            if s in bars and len(bars[s]):
                c = bars[s]["close"]
                pos = self.state["positions"][s]
                pos["closes"] = [float(x) for x in c.iloc[-25:]]
                if pos["side"] == "short" and len(c) >= 20:   # cover targets follow the moving averages
                    pos["targets"] = [float(c.iloc[-10:].mean()), float(c.iloc[-20:].mean())]

    # ------------------------------------------------------------------ 09:00 brief
    def premarket_brief(self) -> str:
        sc = self.state.get("scan")
        if not sc:
            msg = "No scan yet. Run: python -m qulla scan"
        else:
            r = sc["regime"]
            lines = [f"GOOD MORNING - plan for {self.today()} (scan of {sc['date']})",
                     f"Market {r['index']}: {r['status']} (long size x{r['size_multiplier']:g})"]
            if sc["breakouts"] and r["size_multiplier"] > 0:
                lines.append("Breakouts on watch: " + ", ".join(f"{b['symbol']} >{b['pivot']:.2f}" for b in sc["breakouts"][:15]))
            if sc["parabolics"]:
                lines.append("Parabolic shorts watched: " + ", ".join(p["symbol"] for p in sc["parabolics"]))
            lines.append(self.positions_text())
            msg = "\n".join(lines)
        self.notify.send(msg, silent=True)
        return msg

    # ------------------------------------------------------------------ 09:35 opening range
    def _opening_ranges(self, symbols, minutes) -> dict:
        if not symbols:
            return {}
        t0 = datetime.combine(self.today(), datetime.min.time(), ET).replace(hour=9, minute=30)
        bars = self.data.intraday_bars(symbols, t0, t0 + timedelta(minutes=minutes), minutes=1)
        out = {}
        for s, b in bars.items():
            if len(b):
                out[s] = {"orh": float(b["high"].max()), "orl": float(b["low"].min()),
                          "open": float(b["open"].iloc[0]), "volume": float(b["volume"].sum())}
        return out

    def open_setup(self) -> None:
        sc = self.state.get("scan")
        self.state["plans"] = {}
        self.state["day"] = {"date": str(self.today()), "new_trades": 0}
        self._retry_pending_exits()
        prev = self.prev_trading_day(self.today())
        if not sc or prev is None or sc["date"] != str(prev):
            self.notify.send(f"No scan from the previous session ({prev}); not arming any setups today. "
                             f"Run `python -m qulla scan` after the close.")
            self.save()
            return
        mult = sc["regime"]["size_multiplier"]
        orm = self.cfg["entry"]["opening_range_minutes"]
        brk = {b["symbol"]: b for b in sc["breakouts"]} if mult > 0 else {}
        skipped_earn = []
        if self.earnings and brk and self.cfg["breakout"].get("skip_before_earnings", True):
            nxt = self.next_trading_day(self.today()) or self.today()
            for s in list(brk):
                if self.earnings.reports_before_next_session(s, self.today(), nxt):
                    skipped_earn.append(s)
                    brk.pop(s)
        par = {p["symbol"]: p for p in sc["parabolics"]}
        ors = self._opening_ranges(list(brk) + list(par), orm)
        for s, b in brk.items():
            if s in self.state["positions"] or s not in ors:
                continue
            o = ors[s]
            self.state["plans"][s] = {"setup": "breakout", "side": "long", "trigger": max(b["pivot"], o["orh"]),
                                      "orh": o["orh"], "pivot": b["pivot"], "adr": b["adr"], "status": "armed",
                                      "size_mult": mult}
        cd = self.cfg["parabolic_short"]["cooldown_days"]
        recent_stops = {c["symbol"] for c in self.state["closed"] if c["side"] == "short" and c["reason"] == "stop"
                        and date.fromisoformat(c["exit_date"]) >= self.today() - timedelta(days=int(cd * 7 / 5) + 1)}
        for s, p in par.items():
            if s in self.state["positions"] or s not in ors or s in recent_stops:
                continue
            o = ors[s]
            self.state["plans"][s] = {"setup": "parabolic_short", "side": "short", "trigger": o["orl"],
                                      "orl": o["orl"], "adr": p["adr"], "status": "armed", "size_mult": 1.0,
                                      "targets": [p["sma10"], p["sma20"]]}
        armed = [f"{s} {'>' if v['side'] == 'long' else '<'}{v['trigger']:.2f}" for s, v in self.state["plans"].items()]
        msg = f"Opening range set ({orm}-min). Armed: {', '.join(armed) if armed else 'none'}"
        if skipped_earn:
            msg += f"\nNot buying (earnings before next open): {', '.join(skipped_earn)}"
        if mult <= 0:
            msg += "\nMarket filter RED: no breakouts or EPs today."
        self.notify.send(msg, silent=True)
        self.save()

    # ------------------------------------------------------------------ ~09:46 episodic pivots
    def ep_scan(self) -> list:
        sc = self.state.get("scan")
        e = self.cfg["episodic_pivot"]
        if not e["enabled"] or not sc or sc["regime"]["size_multiplier"] <= 0:
            return []
        liquid = sc["liquid"]
        snaps = self.data.snapshots(list(liquid))
        gappers = []
        for s, sn in snaps.items():
            pc = liquid[s]["prev_close"]
            if sn.get("open") and pc and (sn["open"] / pc - 1) * 100 >= e["min_gap_pct"]:
                gappers.append(s)
        if not gappers:
            return []
        early = self._opening_ranges(gappers, e["first_minutes"])
        orm = self._opening_ranges(gappers, self.cfg["entry"]["opening_range_minutes"])
        # average daily volume measured on the SAME feed as the intraday bars, so the ratio is fair
        feed = self.cfg["data"]["intraday_feed"]
        hist = self.data.daily_bars(gappers, self.today() - timedelta(days=45), self.today() - timedelta(days=1), feed)
        news = self.data.news_headlines(gappers, datetime.combine(self.today() - timedelta(days=1),
                                                                 datetime.min.time(), ET).replace(hour=16))
        prev = self.prev_trading_day(self.today()) or self.today()
        found = []
        for s in gappers:
            if s not in early or s not in orm:
                continue
            headline = news.get(s, "")
            if self.earnings and self.earnings.just_reported(s, self.today(), prev):
                headline = ("[earnings] " + headline).strip()
            avg = float(hist[s]["volume"].iloc[-20:].mean()) if s in hist and len(hist[s]) >= 5 else None
            ep = evaluate_ep(s, liquid[s]["prev_close"], early[s]["open"], early[s]["volume"], avg,
                             liquid[s].get("roc63"), self.cfg, headline)
            if ep:
                found.append(ep)
        found.sort(key=lambda x: (-x.score, -x.gap_pct))
        found = found[: e["max_candidates"]]
        mult = sc["regime"]["size_multiplier"]
        for ep in found:
            s = ep.symbol
            if s in self.state["positions"] or s in self.state["plans"]:
                continue
            adr = liquid[s].get("adr") or max(ep.gap_pct / 2, 5.0)
            orh = orm[s]["orh"]
            sn = snaps.get(s, {})
            # by now it may already be above the 5-min high: then wait for a NEW high of day instead of chasing
            trigger = max(orh, sn.get("high") or 0, early[s]["orh"]) if (sn.get("price") or 0) > orh else orh
            self.state["plans"][s] = {"setup": "episodic_pivot", "side": "long", "trigger": trigger, "orh": orh,
                                      "adr": adr, "status": "armed", "size_mult": mult,
                                      "gap": ep.gap_pct, "headline": ep.headline}
        if found:
            lines = ["EPISODIC PIVOTS (gap >= 10%, heavy volume):"]
            for ep in found:
                vr = f"{ep.volume_vs_avg_day:.0%} of a day's vol in {e['first_minutes']}m" if ep.volume_vs_avg_day else ""
                lines.append(f"{ep.symbol} gap +{ep.gap_pct:.0f}% {vr} score {ep.score}, buy >"
                             f"{self.state['plans'].get(ep.symbol, {}).get('trigger', 0):.2f} {ep.headline[:90]}")
            self.notify.send("\n".join(lines))
        self.save()
        return found

    # ------------------------------------------------------------------ every minute
    def poll(self) -> None:
        plans = {s: p for s, p in self.state["plans"].items() if p["status"] == "armed"}
        held = set(self.state["positions"]) | set(self.broker.positions())
        syms = sorted(set(plans) | held)
        if not syms:
            return
        snaps = self.data.snapshots(syms)
        for s in self.broker.tick(snaps):
            self._record_stop_out(s, snaps.get(s, {}).get("price"))
        for step in (self._reconcile, self._backup_stops, self._retry_pending_exits):
            self._safely(step.__name__, step, snaps)
        for s, p in plans.items():
            sn = snaps.get(s)
            if sn and sn.get("price"):
                self._safely(f"trigger {s}", self._check_trigger, s, p, sn)
        self._safely("short targets", self._short_targets, snaps)
        self.save()

    def _safely(self, what, fn, *args):
        """One failing step (an API hiccup, a rejected order) must not stop the others."""
        try:
            fn(*args)
        except Exception as e:
            log.warning("%s failed: %s", what, e)
            errs = self.state.setdefault("errors_today", {})
            key = f"{self.today()} {what}"
            errs[key] = errs.get(key, 0) + 1
            if errs[key] == 1:                       # tell the user once, not every minute
                self.notify.send(f"Problem with {what}: {e}. The bot keeps running and will retry.", silent=True)

    def _check_trigger(self, s, p, sn) -> None:
        px = sn["price"]
        day = self.state.setdefault("day", {"date": str(self.today()), "new_trades": 0})
        if day["new_trades"] >= self.cfg["account"]["max_new_trades_per_day"]:
            return
        if p["side"] == "long" and px >= p["trigger"]:
            stop = sn["low"]                                  # low of the day
            ok, why = long_entry_ok(px, stop, p["adr"], self.cfg)
        elif p["side"] == "short" and px <= p["trigger"]:
            stop = sn["high"]                                 # high of the day
            ok, why = short_entry_ok(px, stop, p["adr"], self.cfg)
        else:
            return
        if not ok:
            p["status"] = "skipped"
            self.notify.send(f"SKIP {s} ({p['setup']}): triggered at {px:.2f} but {why}. His rule: don't widen the stop.",
                             silent=True)
            return
        eq = self.equity()
        qty, info = position_size(eq, px, stop, self.cfg, short=p["side"] == "short",
                                  size_multiplier=p.get("size_mult", 1.0), current_gross=self.broker.gross_exposure())
        if qty < 1:
            p["status"] = "skipped"
            self.notify.send(f"SKIP {s}: size rounds to 0 ({info.get('capped_by') or info.get('reason')}).", silent=True)
            return
        slip = self.cfg["entry"]["limit_slippage_pct"] / 100
        limit = px * (1 + slip) if p["side"] == "long" else px * (1 - slip)
        try:
            filled, avg = self.broker.enter(s, p["side"], qty, limit, ref_price=px)
        except Exception as e:
            p["status"] = "rejected"
            self.notify.send(f"{s}: the broker rejected the {p['side']} order ({e}). Skipping it today.", silent=True)
            return
        p["status"] = "entered" if filled else "missed"
        if not filled:
            self.notify.send(f"{s}: entry order not filled at {limit:.2f}; not chasing.", silent=True)
            return
        stop_px = stop - 0.01 if p["side"] == "long" else stop + 0.01
        day["new_trades"] += 1
        self.state["positions"][s] = {
            "setup": p["setup"], "side": p["side"], "entry_date": str(self.today()), "entry_price": avg,
            "initial_stop": stop_px, "stop": stop_px, "qty": filled, "initial_qty": filled,
            "partial_done": False, "cover1_done": False, "adr": p["adr"],
            "trail_ma": trail_ma_for(p["adr"], self.cfg["exits"]["trail_ma"]),
            "targets": p.get("targets"), "closes": self._closes(s),
        }
        try:
            self.broker.place_stop(s, p["side"], filled, stop_px)
        except Exception as e:      # the next poll's reconcile re-places it; the backup stop guards meanwhile
            self.notify.send(f"WARNING {s}: stop order failed ({e}). Retrying every minute; the bot will also "
                             f"exit at market if price crosses {stop_px:.2f}.")
        risk = abs(avg - stop_px) * filled
        verb = "BUY" if p["side"] == "long" else "SHORT"
        mode = "Paper order filled" if self.broker.name == "alpaca" else "Do this now"
        ex = self.cfg["exits"]
        self.notify.send(
            f"{verb} {s} - {p['setup'].replace('_', ' ')}\n{mode}: {int(filled)} sh @ {avg:.2f} "
            f"({info['position_pct']}% of account)\nStop {stop_px:.2f} ({'low' if p['side'] == 'long' else 'high'} of day), "
            f"risk ${risk:,.0f} = {risk / eq * 100:.2f}% of equity\n"
            + (f"Plan: sell {ex['partial_fraction']:.0%} after {ex['partial_after_days']}-{ex['partial_until_day']} days "
               f"if in profit, stop to breakeven, sell the rest on a close below the "
               f"{self.state['positions'][s]['trail_ma']}-day." if p["side"] == "long" else
               f"Plan: cover half at the 10-day (~{p['targets'][0]:.2f}), rest at the 20-day (~{p['targets'][1]:.2f}).")
            + (f"\nNews: {p['headline']}" if p.get("headline") else ""))

    def _closes(self, s) -> list:
        try:
            b = self.data.daily_bars([s], self.today() - timedelta(days=60), self.today() - timedelta(days=1),
                                     self.cfg["data"]["daily_feed"])
            return [float(x) for x in b[s]["close"].iloc[-25:]] if s in b else []
        except Exception as e:
            log.warning("history for %s failed: %s", s, e)
            return []

    def _record_stop_out(self, s, price) -> None:
        pos = self.state["positions"].pop(s, None)
        if not pos:
            return
        exit_px = self.broker.last_exit_price(s, pos["side"]) or price or pos["stop"]
        self._log_close(s, pos, exit_px, pos["qty"], "stop")
        r = self._r(pos, exit_px)
        self.notify.send(f"CLOSED {s} @ {exit_px:.2f} ({r:+.2f}R): stop hit (or closed by hand at the broker). "
                         f"Small losses are the plan.")

    def _reconcile(self, snaps) -> None:
        """Positions that disappeared at the broker were stopped out; re-place any missing stop;
        re-adopt positions the bot opened but lost from its memory (e.g. a lost GitHub cache)."""
        bpos = self.broker.positions()
        for s, bp in bpos.items():
            if s in self.state["positions"]:
                continue
            stops = self.broker.open_stop_orders(s)
            if not stops:
                continue   # not ours (no protective stop): leave it alone
            st = stops[0]
            stop_px = float(st["stop"] if isinstance(st, dict) else st.stop_price)
            side = "long" if bp["qty"] > 0 else "short"
            self.state["positions"][s] = {
                "setup": "recovered", "side": side, "entry_date": str(self.today()), "entry_price": bp["avg"],
                "initial_stop": stop_px, "stop": stop_px, "qty": abs(bp["qty"]), "initial_qty": abs(bp["qty"]),
                "partial_done": True, "cover1_done": False, "adr": 5.0,
                "trail_ma": trail_ma_for(5.0, self.cfg["exits"]["trail_ma"]), "targets": None,
                "closes": self._closes(s)}
            self.notify.send(f"Recovered {s} from the broker after the bot lost its memory: {abs(bp['qty']):.0f} sh "
                             f"@ {bp['avg']:.2f}, stop {stop_px:.2f}. It is now managed by the stop and the "
                             f"{self.state['positions'][s]['trail_ma']}-day trail (partial assumed taken).")
        for s in list(self.state["positions"]):
            if s not in bpos:
                self._record_stop_out(s, snaps.get(s, {}).get("price"))
                continue
            pos = self.state["positions"][s]
            pos["qty"] = abs(bpos[s]["qty"])
            protect = pos["qty"] - pos.get("pending_exit", {}).get("qty", 0)
            if protect > 0 and not self.broker.open_stop_orders(s):
                self.broker.place_stop(s, pos["side"], protect, pos["stop"])

    def _backup_stops(self, snaps) -> None:
        """Broker stops can be skipped (gaps; Alpaca turns buy stops into stop-limits). If price is through
        the stop and we still hold the position, get out at market."""
        for s, pos in list(self.state["positions"].items()):
            px = (snaps.get(s) or {}).get("price")
            if px is None:
                continue
            through = px <= pos["stop"] if pos["side"] == "long" else px >= pos["stop"]
            if through:
                self.broker.cancel_stops(s)
                fill = self._exit(s, pos, pos["qty"], px, "stop")
                self.notify.send(f"STOPPED OUT {s} @ {fill:.2f} ({self._r(pos, fill):+.2f}R) "
                                 f"- broker stop did not fire, closed at market.")

    def _act(self) -> str:
        return "" if self.broker.name == "alpaca" else "DO THIS NOW: "

    def _exit(self, s, pos, qty, px, reason) -> float:
        """Sells/covers qty at market; pos["qty"] keeps the shares still held. Unfilled shares are
        retried on the next poll. The position is removed once nothing is left."""
        f, avg = self.broker.exit_now(s, pos["side"], qty, px)
        fill = avg or px
        if f:
            self._log_close(s, pos, fill, f, reason)
        pos["qty"] = max(0.0, pos["qty"] - f)
        if f < qty - 1e-9:
            pos["pending_exit"] = {"qty": qty - f, "reason": reason}
        if pos["qty"] <= 1e-9:
            self.state["positions"].pop(s, None)
        return fill

    def _retry_pending_exits(self, snaps=None) -> None:
        for s, pos in list(self.state["positions"].items()):
            pe = pos.get("pending_exit")
            if not pe:
                continue
            px = (snaps or {}).get(s, {}).get("price") if snaps else None
            pos.pop("pending_exit")
            self.broker.cancel_stops(s)
            self._exit(s, pos, min(pe["qty"], pos["qty"]), px or pos["entry_price"], pe["reason"] + " (retry)")
            if s in self.state["positions"] and not pos.get("pending_exit"):
                self.broker.place_stop(s, pos["side"], pos["qty"], pos["stop"])

    def _short_targets(self, snaps) -> None:
        for s, pos in list(self.state["positions"].items()):
            if pos["side"] != "short" or not pos.get("targets"):
                continue
            px = (snaps.get(s) or {}).get("price")
            if px is None:
                continue
            t10, t20 = pos["targets"]
            if not pos["cover1_done"] and px <= t10:
                q = max(1, int(pos["qty"] // 2))
                self.broker.cancel_stops(s)
                fill = self._exit(s, pos, q, px, "target 10d")
                pos["cover1_done"] = True
                if s in self.state["positions"] and not pos.get("pending_exit"):
                    pos["stop"] = min(pos["stop"], pos["entry_price"])
                    self.broker.place_stop(s, "short", pos["qty"], pos["stop"])
                self.notify.send(f"{self._act()}COVER HALF {s} @ {fill:.2f} at the 10-day; stop on the rest moved to breakeven.")
            if s in self.state["positions"] and px <= t20:
                self.broker.cancel_stops(s)
                fill = self._exit(s, pos, pos["qty"], px, "target 20d")
                self.notify.send(f"{self._act()}COVER ALL {s} @ {fill:.2f} at the 20-day. Trade done.")

    # ------------------------------------------------------------------ end of day (~10 min before close)
    def days_held(self, entry_date: str) -> int:
        d0 = date.fromisoformat(entry_date)
        if d0 >= self.today():
            return 0
        return len(self.data.trading_days(d0 + timedelta(days=1), self.today()))

    def eod_manage(self) -> list:
        """Uses the price ~10 minutes before the close as the closing price and exits with market orders.
        (Alpaca paper fills market-on-close orders only partly, so MOC is not used.)"""
        held = list(self.state["positions"])
        if not held:
            return []
        snaps = self.data.snapshots(held)
        for s in self.broker.tick(snaps):
            self._record_stop_out(s, snaps.get(s, {}).get("price"))
        actions = []
        for s in held:
            self._safely(f"end-of-day {s}", self._eod_one, s, snaps, actions)
        self.save()
        return actions

    def _eod_one(self, s, snaps, actions) -> None:
        ex = self.cfg["exits"]
        pos = self.state["positions"].get(s)
        px = (snaps.get(s) or {}).get("price")
        if not pos or px is None or pos["side"] == "short":
            return   # shorts are handled by stops and moving-average targets
        dh = self.days_held(pos["entry_date"])
        n = pos["trail_ma"]
        closes = (pos.get("closes") or [])[-(n - 1):] + [px]
        ma = float(np.mean(closes)) if len(closes) >= n else None
        if ma is not None and dh >= ex["trail_starts_day"] and px < ma:
            self.broker.cancel_stops(s)
            fill = self._exit(s, pos, pos["qty"], px, f"close below {n}d")
            msg = (f"{self._act()}SELL ALL {s} @ ~{fill:.2f}: closing below its {n}-day average ({ma:.2f}). "
                   f"Day {dh}, {self._r(pos, fill):+.1f}R.")
            self.notify.send(msg)
            actions.append(msg)
            return
        if (not pos["partial_done"] and ex["partial_after_days"] <= dh <= ex["partial_until_day"]
                and px > pos["entry_price"]):
            q = int(round(pos["qty"] * ex["partial_fraction"]))
            if q >= 1:
                self.broker.cancel_stops(s)
                fill = self._exit(s, pos, q, px, "partial")
                pos["partial_done"] = True
                if ex["breakeven_after_partial"]:
                    pos["stop"] = max(pos["stop"], pos["entry_price"])
                protect = pos["qty"] - pos.get("pending_exit", {}).get("qty", 0)
                if protect > 0:
                    self.broker.place_stop(s, "long", protect, pos["stop"])
                msg = (f"{self._act()}SELL PARTIAL {s}: {q} sh @ ~{fill:.2f} ({self._r(pos, fill):+.1f}R). "
                       f"Stop on remaining {int(pos['qty'])} sh moved to breakeven {pos['stop']:.2f}. "
                       f"The rest goes on a close below the {n}-day.")
                self.notify.send(msg)
                actions.append(msg)

    # ------------------------------------------------------------------ reporting
    def _r(self, pos, px) -> float:
        risk = abs(pos["entry_price"] - pos["initial_stop"])
        if risk <= 0:
            return 0.0
        return (px - pos["entry_price"]) / risk * (1 if pos["side"] == "long" else -1)

    def _log_close(self, s, pos, px, qty, reason) -> None:
        self.state["closed"].append({"symbol": s, "setup": pos["setup"], "side": pos["side"],
                                     "entry_date": pos["entry_date"], "exit_date": str(self.today()),
                                     "entry": pos["entry_price"], "exit": px, "qty": qty,
                                     "initial_qty": pos.get("initial_qty", qty),
                                     "r": round(self._r(pos, px), 2), "reason": reason})

    def positions_text(self) -> str:
        if not self.state["positions"]:
            return "Open positions: none"
        lines = ["Open positions:"]
        for s, p in self.state["positions"].items():
            lines.append(f"{s} {p['side']} {int(p['qty'])} sh from {p['entry_price']:.2f} ({p['entry_date']}), "
                         f"stop {p['stop']:.2f}, {p['setup']}")
        return "\n".join(lines)

    def trade_results(self) -> list[dict]:
        """One row per trade: the R of all its exits, weighted by shares (partials included)."""
        trades: dict = {}
        for c in self.state["closed"]:
            k = (c["symbol"], c["entry_date"], c["side"])
            t = trades.setdefault(k, {"symbol": c["symbol"], "setup": c["setup"], "r": 0.0})
            t["r"] += c["r"] * c["qty"] / (c.get("initial_qty") or c["qty"])
        open_keys = {(s, p["entry_date"], p["side"]) for s, p in self.state["positions"].items()}
        return [t for k, t in trades.items() if k not in open_keys]

    def status_text(self) -> str:
        lines = [self.positions_text(), f"Equity: ${self.equity():,.0f} ({self.broker.name})"]
        tr = self.trade_results()
        if tr:
            rs = [t["r"] for t in tr]
            wins = [r for r in rs if r > 0]
            lines.append(f"Closed trades: {len(rs)}, win rate {len(wins) / len(rs):.0%}, "
                         f"avg {np.mean(rs):+.2f}R, total {sum(rs):+.1f}R")
        return "\n".join(lines)
