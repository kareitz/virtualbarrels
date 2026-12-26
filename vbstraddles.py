"""Straddle pricing and hedging for the chapter 9 notebook."""
import numpy as np
import pandas as pd
from scipy.stats import norm

import vbarrels as vb


def straddles():
    """Three-month at-the-money WTI straddles from lseg_straddles.py, or None:
    daily call and put settlements from entry to expiry, one straddle per contract month."""
    fs = sorted(vb.DATA.glob("straddles_*.csv"))
    if not fs:
        return None
    x = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in fs])
    return x.sort_values(["delivery", "date"]).reset_index(drop=True)


def black_straddle(F, K, v, tau):
    """Undiscounted Black value and delta of a call plus a put."""
    sd = np.maximum(v * np.sqrt(tau), 1e-9)
    d1 = np.log(F / K) / sd + sd / 2
    return F * (2 * norm.cdf(d1) - 1) - K * (2 * norm.cdf(d1 - sd) - 1), 2 * norm.cdf(d1) - 1


def implied_vol(V, F, K, tau):
    """Black volatility that reproduces straddle value V, by bisection."""
    lo, hi = np.full(len(F), 1e-3), np.full(len(F), 6.0)
    for _ in range(50):
        mid = (lo + hi) / 2
        low = black_straddle(F, K, mid, tau)[0] < V
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return np.where(np.isnan(V), np.nan, (lo + hi) / 2)


def short_straddle(F, V, K, every=1, vol_mult=1.0, cost=0.0):
    """Daily P&L ($/bbl) of selling one straddle on the first day and hedging with futures.

    F: futures settlements from entry to expiry. V: straddle settlements, with gaps allowed.
    Deltas use that day's implied volatility times vol_mult and are reset every `every`
    days. Days without an option price carry the last implied volatility forward.
    Returns unhedged P&L, hedged P&L before costs, and hedging cost, each by day.
    """
    f, n = F.values.astype(float), len(F) - 1
    tau = np.maximum(np.arange(n, -1, -1), 0) / 252
    iv = pd.Series(implied_vol(V.values[:-1].astype(float), f[:-1], K, tau[:-1])).ffill().values
    model, _ = black_straddle(f[:-1], K, iv, tau[:-1])
    v = np.append(np.where(V.values[:-1] > 0, V.values[:-1], model), abs(f[-1] - K))
    delta = black_straddle(f[:-1], K, iv * vol_mult, tau[:-1])[1]
    delta = delta[(np.arange(n) // every) * every]              # held between hedge days
    trades = np.abs(np.diff(np.r_[0, delta, 0]))                # n + 1 days, ends flat
    naked = np.r_[0, -np.diff(v)]
    return pd.DataFrame({"unhedged": naked, "hedged": naked + np.r_[0, delta * np.diff(f)],
                         "cost": cost * trades}, index=F.index)
