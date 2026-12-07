"""Position sizing: shares = account risk / (entry - stop), capped at 30% of the account."""
from __future__ import annotations

import math


def position_size(equity: float, entry: float, stop: float, cfg, *, short: bool = False,
                  size_multiplier: float = 1.0, current_gross: float = 0.0) -> tuple[int, dict]:
    a = cfg["account"]
    risk_pct = a["short_risk_per_trade_pct"] if short else a["risk_per_trade_pct"]
    risk_pct = min(risk_pct * size_multiplier, a["max_risk_per_trade_pct"])
    per_share = abs(entry - stop)
    info = {"risk_pct": risk_pct, "risk_per_share": per_share}
    if equity <= 0 or per_share <= 0 or entry <= 0 or risk_pct <= 0:
        return 0, {**info, "reason": "no risk budget"}
    shares = (equity * risk_pct / 100.0) / per_share
    cap_pos = equity * a["max_position_pct"] / 100.0 / entry
    room = max(0.0, equity * a["max_gross_exposure_pct"] / 100.0 - current_gross) / entry
    capped_by = None
    if shares > cap_pos:
        shares, capped_by = cap_pos, "30% position cap"
    if shares > room:
        shares, capped_by = room, "exposure cap"
    qty = int(math.floor(shares))
    info.update({
        "qty": qty,
        "position_value": round(qty * entry, 2),
        "position_pct": round(qty * entry / equity * 100, 1) if equity else 0,
        "dollar_risk": round(qty * per_share, 2),
        "capped_by": capped_by,
    })
    return qty, info
