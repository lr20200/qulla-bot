"""Earnings dates from Nasdaq's free public calendar (no key).

He avoids buying a breakout right before earnings, and his best episodic pivots
come from earnings. Failures never stop the bot: an unknown calendar just means
no earnings filter that day, and the alert says so.
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path

import requests

log = logging.getLogger("qulla")
URL = "https://api.nasdaq.com/api/calendar/earnings?date={d}"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
           "Accept": "application/json, text/plain, */*", "Origin": "https://www.nasdaq.com",
           "Referer": "https://www.nasdaq.com/"}


class EarningsCalendar:
    def __init__(self, cache_dir: str | Path | None = None, fetcher=None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.mem: dict[str, dict | None] = {}
        self.fetcher = fetcher or self._fetch

    def _fetch(self, d: date) -> dict | None:
        r = requests.get(URL.format(d=d.isoformat()), headers=HEADERS, timeout=20)
        r.raise_for_status()
        rows = ((r.json() or {}).get("data") or {}).get("rows") or []
        return {row["symbol"].strip().upper(): (row.get("time") or "time-not-supplied") for row in rows if row.get("symbol")}

    def on(self, d: date) -> dict | None:
        """symbol -> 'time-pre-market' | 'time-after-hours' | 'time-not-supplied'; None if unavailable."""
        key = d.isoformat()
        if key in self.mem:
            return self.mem[key]
        path = self.cache_dir / f"earnings_{key}.json" if self.cache_dir else None
        if path and path.exists():
            self.mem[key] = json.loads(path.read_text())
            return self.mem[key]
        try:
            res = self.fetcher(d)
        except Exception as e:
            log.warning("earnings calendar for %s unavailable: %s", d, e)
            res = None
        self.mem[key] = res
        if res is not None and path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res))
        return res

    def reports_before_next_session(self, symbol: str, today: date, next_day: date) -> bool | None:
        """True if it reports after today's close or before tomorrow's open (unknown time counts)."""
        t, n = self.on(today), self.on(next_day)
        if t is None and n is None:
            return None
        if t and t.get(symbol) in ("time-after-hours", "time-not-supplied"):
            return True
        if n and n.get(symbol) in ("time-pre-market", "time-not-supplied"):
            return True
        return False

    def just_reported(self, symbol: str, today: date, prev_day: date) -> bool:
        """True if it reported last night or this morning: the classic earnings EP."""
        t, p = self.on(today) or {}, self.on(prev_day) or {}
        return t.get(symbol) in ("time-pre-market", "time-not-supplied") or \
            p.get(symbol) in ("time-after-hours", "time-not-supplied")
