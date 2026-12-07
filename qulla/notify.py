"""Telegram + console alerts."""
from __future__ import annotations

import html
import logging
import time

import requests

from .config import secret

log = logging.getLogger("qulla")


class Notifier:
    def __init__(self, cfg, dry: bool = False):
        self.console = cfg["notify"].get("console", True)
        self.token = secret("TELEGRAM_BOT_TOKEN")
        self.chat_id = secret("TELEGRAM_CHAT_ID")
        self.telegram = bool(cfg["notify"].get("telegram")) and bool(self.token and self.chat_id) and not dry
        self.sent: list[str] = []

    def send(self, text: str, *, silent: bool = False) -> None:
        self.sent.append(text)
        if self.console:
            print(f"\n=== ALERT ===\n{text}\n")
        if not self.telegram:
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        for chunk in _chunks(text, 3900):
            body = {"chat_id": self.chat_id, "text": html.escape(chunk), "parse_mode": "HTML",
                    "disable_web_page_preview": True, "disable_notification": silent}
            for attempt in range(3):
                try:
                    r = requests.post(url, json=body, timeout=15)
                    if r.ok:
                        break
                    log.warning("Telegram error %s: %s", r.status_code, r.text[:200])
                except requests.RequestException as e:
                    log.warning("Telegram send failed: %s", e)
                time.sleep(2 * (attempt + 1))


def _chunks(text: str, n: int):
    lines, buf = text.splitlines(keepends=True), ""
    for ln in lines:
        if len(buf) + len(ln) > n and buf:
            yield buf
            buf = ""
        buf += ln
    if buf:
        yield buf


def find_chat_id() -> None:
    """Prints chat ids that have messaged your bot (run after sending /start to it)."""
    token = secret("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Set TELEGRAM_BOT_TOKEN in .env first (from @BotFather).")
        return
    r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=15)
    data = r.json()
    ids = {}
    for u in data.get("result", []):
        msg = u.get("message") or u.get("channel_post") or {}
        chat = msg.get("chat") or {}
        if chat:
            ids[chat["id"]] = chat.get("username") or chat.get("title") or chat.get("first_name")
    if not ids:
        print("No messages found. Open your bot in Telegram, press Start, send 'hi', then run this again.")
    for cid, name in ids.items():
        print(f"TELEGRAM_CHAT_ID={cid}   ({name})")
