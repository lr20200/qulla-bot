"""Single-symbol indicator helpers for tests (the program itself uses indicators.Panel)."""
import pandas as pd



def sma(s, n: int):
    return s.rolling(n, min_periods=n).mean()


def adr_pct(high, low, n: int = 20):
    """ADR% = average of (high / low - 1) over n days, in percent (his definition)."""
    return ((high / low) - 1.0).rolling(n, min_periods=n).mean() * 100.0


def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, v = df["close"], df["volume"]
    return df.assign(sma10=sma(c, 10), sma20=sma(c, 20), sma50=sma(c, 50),
                     adr20=adr_pct(df["high"], df["low"]), avg_vol50=sma(v, 50), avg_dvol20=sma(c * v, 20))


def to_arrays(df: pd.DataFrame) -> dict:
    return {c: df[c].to_numpy(dtype=float) for c in df.columns}
