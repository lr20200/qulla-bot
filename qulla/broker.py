"""Order execution: Alpaca (paper or live) and a virtual broker for alerts mode / demo."""
from __future__ import annotations

import logging
import time

from .config import secret

log = logging.getLogger("qulla")


def tick_round(px: float) -> float:
    return round(px, 2) if px >= 1 else round(px, 4)


class AlpacaBroker:
    name = "alpaca"

    def __init__(self, cfg):
        from alpaca.trading.client import TradingClient
        live = cfg["mode"] == "live"
        if live and not cfg.get("allow_live"):
            raise SystemExit("mode: live needs allow_live: true in config.yaml. Paper trade first.")
        key, sec = secret("ALPACA_API_KEY"), secret("ALPACA_SECRET_KEY")
        if not key or not sec:
            raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY in .env")
        self.client = TradingClient(key, sec, paper=not live)
        self.live = live
        self._cache: dict = {}      # short-lived copies of positions / open orders: one API call per poll

    def _fresh(self, key, fn, ttl=5.0):
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        val = fn()
        self._cache[key] = (time.time(), val)
        return val

    def _changed(self):
        self._cache.clear()

    # ---- account
    def equity(self, prices=None) -> float:
        return float(self.client.get_account().equity)

    def positions(self) -> dict:
        return self._fresh("positions", lambda: {
            p.symbol: {"qty": float(p.qty), "avg": float(p.avg_entry_price), "value": float(p.market_value or 0)}
            for p in self.client.get_all_positions()})

    def gross_exposure(self) -> float:
        return sum(abs(p["value"]) for p in self.positions().values())

    # ---- orders
    def _wait(self, order_id, seconds=20):
        o = None
        for _ in range(seconds * 2):
            o = self.client.get_order_by_id(order_id)
            st = getattr(o.status, "value", str(o.status))
            if st in ("filled", "canceled", "expired", "rejected"):
                break
            time.sleep(0.5)
        return o

    def enter(self, symbol: str, side: str, qty: int, limit: float, ref_price: float | None = None):
        """side: 'long' or 'short'. Marketable limit order; leftover is cancelled. Returns (filled, avg)."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest
        req = LimitOrderRequest(symbol=symbol, qty=qty, side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                                time_in_force=TimeInForce.DAY, limit_price=tick_round(limit))
        o = self.client.submit_order(req)
        self._changed()
        o = self._wait(o.id)
        filled = float(o.filled_qty or 0)
        st = getattr(o.status, "value", str(o.status))
        if st not in ("filled", "canceled", "expired", "rejected"):
            try:
                self.client.cancel_order_by_id(o.id)
            except Exception:
                pass
            o = self.client.get_order_by_id(o.id)
            filled = float(o.filled_qty or 0)
        return filled, float(o.filled_avg_price or 0) if filled else 0.0

    def place_stop(self, symbol: str, side: str, qty: float, stop: float) -> str:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import StopOrderRequest
        req = StopOrderRequest(symbol=symbol, qty=qty, side=OrderSide.SELL if side == "long" else OrderSide.BUY,
                               time_in_force=TimeInForce.GTC, stop_price=tick_round(stop))
        oid = str(self.client.submit_order(req).id)
        self._changed()
        return oid

    def open_stop_orders(self, symbol: str) -> list:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        orders = self._fresh("open_orders", lambda: self.client.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)))
        return [o for o in orders if o.symbol == symbol
                and getattr(o.order_type, "value", str(o.order_type)) in ("stop", "stop_limit")]

    def cancel_stops(self, symbol: str) -> None:
        for o in self.open_stop_orders(symbol):
            try:
                self.client.cancel_order_by_id(o.id)
            except Exception as e:
                log.warning("cancel %s failed: %s", o.id, e)
        self._changed()
        time.sleep(0.5)

    def exit_now(self, symbol: str, side: str, qty: float, price_hint: float | None = None):
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        req = MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.SELL if side == "long" else OrderSide.BUY,
                                 time_in_force=TimeInForce.DAY)
        o = self._wait(self.client.submit_order(req).id)
        self._changed()
        return float(o.filled_qty or 0), float(o.filled_avg_price or 0)

    def last_exit_price(self, symbol: str, side: str) -> float | None:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        want = "sell" if side == "long" else "buy"
        for o in self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[symbol], limit=10)):
            if getattr(o.side, "value", str(o.side)) == want and o.filled_avg_price:
                return float(o.filled_avg_price)
        return None

    def tick(self, snaps: dict) -> list:
        return []   # real stops live at the broker


class VirtualBroker:
    """Tracks a pretend account inside state.json. Used by alerts mode, dry runs and the demo."""
    name = "virtual"

    def __init__(self, state: dict, starting_equity: float):
        self.s = state.setdefault("virtual", {"cash": float(starting_equity), "positions": {}, "stops": {}})
        self.last_prices: dict = {}

    def equity(self, prices=None) -> float:
        prices = prices or self.last_prices
        eq = self.s["cash"]
        for sym, p in self.s["positions"].items():
            eq += p["qty"] * prices.get(sym, p["avg"])
        return eq

    def positions(self) -> dict:
        return {k: {"qty": v["qty"], "avg": v["avg"], "value": v["qty"] * self.last_prices.get(k, v["avg"])}
                for k, v in self.s["positions"].items()}

    def gross_exposure(self) -> float:
        return sum(abs(p["value"]) for p in self.positions().values())

    def _fill(self, symbol, qty_signed, price):
        p = self.s["positions"].get(symbol, {"qty": 0.0, "avg": 0.0})
        new = p["qty"] + qty_signed
        if abs(new) < 1e-9:
            self.s["positions"].pop(symbol, None)
        else:
            if p["qty"] == 0 or (p["qty"] > 0) == (qty_signed > 0):
                p["avg"] = (p["avg"] * abs(p["qty"]) + price * abs(qty_signed)) / abs(new)
            p["qty"] = new
            self.s["positions"][symbol] = p
        self.s["cash"] -= qty_signed * price

    def enter(self, symbol, side, qty, limit, ref_price=None):
        px = ref_price if ref_price else limit
        self._fill(symbol, qty if side == "long" else -qty, px)
        return float(qty), float(px)

    def place_stop(self, symbol, side, qty, stop):
        self.s["stops"][symbol] = {"side": side, "qty": qty, "stop": stop}
        return f"v-{symbol}"

    def open_stop_orders(self, symbol):
        return [self.s["stops"][symbol]] if symbol in self.s["stops"] else []

    def cancel_stops(self, symbol):
        self.s["stops"].pop(symbol, None)

    def exit_now(self, symbol, side, qty, price_hint=None):
        self._fill(symbol, -qty if side == "long" else qty, price_hint)
        if symbol not in self.s["positions"]:
            self.s["stops"].pop(symbol, None)
        return float(qty), float(price_hint)

    def last_exit_price(self, symbol, side):
        return self.s.get("last_exit", {}).get(symbol)

    def tick(self, snaps: dict) -> list:
        """Fills virtual stops when price crosses them. Returns symbols stopped out."""
        hit = []
        for sym, sn in snaps.items():
            if sn.get("price") is not None:
                self.last_prices[sym] = sn["price"]
        for sym, st in list(self.s["stops"].items()):
            sn = snaps.get(sym)
            if not sn or sym not in self.s["positions"]:
                continue
            px = sn["price"]
            lo, hi = min(px, sn.get("bar_low") or px), max(px, sn.get("bar_high") or px)
            if (st["side"] == "long" and lo <= st["stop"]) or (st["side"] == "short" and hi >= st["stop"]):
                bo = sn.get("bar_open") or px     # gapped through the stop: filled at the worse price
                fill = min(bo, st["stop"]) if st["side"] == "long" else max(bo, st["stop"])
                qty = abs(self.s["positions"][sym]["qty"])
                self._fill(sym, -qty if st["side"] == "long" else qty, fill)
                self.s.setdefault("last_exit", {})[sym] = fill
                self.s["stops"].pop(sym, None)
                hit.append(sym)
        return hit
