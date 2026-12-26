"""Option formulas and the option-selling backtest for chapters 8 to 13.

Interest rates are zero throughout, as in the book. T is in years, vols are decimals.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import norm

import vbarrels as vb

# ---------------------------------------------------------------- formulas


def black(F, K, T, v, call=True):
    s = v * np.sqrt(T)
    d1 = np.log(F / K) / s + s / 2
    c = F * norm.cdf(d1) - K * norm.cdf(d1 - s)
    return c if call else c - F + K


def black_delta(F, K, T, v, call=True):
    s = v * np.sqrt(T)
    return norm.cdf(np.log(F / K) / s + s / 2) - (0 if call else 1)


def black_gamma(F, K, T, v):
    s = v * np.sqrt(T)
    return norm.pdf(np.log(F / K) / s + s / 2) / (F * s)


def black_vega(F, K, T, v):
    return F * np.sqrt(T) * norm.pdf(np.log(F / K) / (v * np.sqrt(T)) + v * np.sqrt(T) / 2)


def bachelier(F, K, T, vn, call=True):
    s = vn * np.sqrt(T)
    d = (F - K) / s
    c = (F - K) * norm.cdf(d) + s * norm.pdf(d)
    return c if call else c - F + K


def implied(price, F, K, T, formula, lo, hi):
    """Implied volatility by bisection; formula is `black` or `bachelier`."""
    lo, hi = np.full(np.shape(K), float(lo)), np.full(np.shape(K), float(hi))
    for _ in range(60):
        mid = (lo + hi) / 2
        low = formula(F, K, T, mid) < price
        lo, hi = np.where(low, mid, lo), np.where(low, hi, mid)
    return (lo + hi) / 2


def local_vol_calls(sigma, F0, T, lo, hi, nx=1201, nt=400):
    """Call prices at every strike on a grid for dF = sigma(F) dz, from the Dupire
    equation (12.7), by Crank-Nicolson steps (first few implicit, for the payoff kink)."""
    from scipy.linalg import solve_banded
    K = np.linspace(lo, hi, nx)
    dk, dt = K[1] - K[0], T / nt
    a = 0.5 * sigma(K) ** 2 / dk**2
    a[[0, -1]] = 0                          # deep in and out of the money: price stays at intrinsic
    C = np.maximum(F0 - K, 0)
    for i in range(nt):
        th = 1.0 if i < 4 else 0.5
        lap = np.zeros(nx)
        lap[1:-1] = C[2:] - 2 * C[1:-1] + C[:-2]
        ab = np.zeros((3, nx))
        ab[1] = 1 + 2 * th * dt * a
        ab[0, 1:], ab[2, :-1] = -th * dt * a[:-1], -th * dt * a[1:]
        C = solve_banded((1, 1), ab, C + (1 - th) * dt * a * lap)
    return K, C


# ---------------------------------------------------------------- option data

POINTS = {"10P": -0.1, "20P": -0.2, "25P": -0.25, "30P": -0.3, "40P": -0.4, "0S": 0.0,
          "40C": 0.4, "30C": 0.3, "25C": 0.25, "20C": 0.2, "10C": 0.1}


@lru_cache(maxsize=None)
def option_expiry(delivery):
    """WTI option expiry: three business days before the futures contract expires."""
    m = delivery - 1
    t = vb.wti_expiry(m.year, m.month)
    return t - 3 * vb.nymex_days(m.year)[0]


def wti_vols():
    """Implied Black volatilities from the LSEG folder, or None.

    wti_vols.csv has columns date, delivery (YYYY-MM), point, vol. point is one of 10P,
    20P, 25P, 30P, 40P, 0S, 40C, 30C, 25C, 20C, 10C (0S is the zero-delta or at-the-money
    straddle) and vol is a decimal, 0.35 for 35%. Zeros are dropped as missing.
    """
    f = vb.LSEG / "wti_vols.csv"
    if not f.exists():
        return None
    x = pd.read_csv(f, parse_dates=["date"]).dropna()
    x = x[(x.vol > 0) & x.point.isin(POINTS)]
    x["delivery"] = pd.PeriodIndex(x.delivery, freq="M")
    return x.pivot_table(index=["delivery", "date"], columns="point", values="vol", aggfunc="last")


def wti_smile_vols():
    """Implied Black volatilities by strike / futures price from the LSEG folder, or None.

    wti_smile_vols.csv has columns date, delivery (YYYY-MM), ratio, vol, with ratio 0.5 for
    a strike at half the futures price and vol a decimal. Zeros are dropped as missing.
    Returns one column per ratio. If the file has no ratio of 1, that column is the
    at-the-money straddle (point 0S) from wti_vols.csv for the same date and delivery.
    """
    f = vb.LSEG / "wti_smile_vols.csv"
    if not f.exists():
        return None
    x = pd.read_csv(f, parse_dates=["date"]).dropna()
    if x.ratio.max() > 5 or x.vol.median() > 5:
        raise ValueError("wti_smile_vols.csv: ratio and vol must be decimals (0.5, 0.35), not percentages")
    x = x[x.vol > 0].assign(ratio=x.ratio.round(4))
    x["delivery"] = pd.PeriodIndex(x.delivery, freq="M")
    x = x.pivot_table(index=["delivery", "date"], columns="ratio", values="vol", aggfunc="last")
    if 1.0 not in x:
        atm = wti_vols()
        if atm is None:
            raise ValueError("wti_smile_vols.csv has no ratio of 1, so wti_vols.csv is needed for the at-the-money volatility")
        x[1.0] = atm["0S"].reindex(x.index)
    return x.sort_index(axis=1)


def contracts():
    """WTI settlements with one column per delivery month: wti_curve.csv if supplied,
    otherwise rebuilt from EIA contracts 1 to 4 and the expiry calendar."""
    x = vb.curve("wti")
    if x is not None:
        return x.pivot(index="date", columns="delivery", values="settle")
    f, _, after = vb._calendar(vb.wti_nearby())
    front = f.index.to_period("M") + 1 + np.asarray(after).astype(int)
    parts = [pd.DataFrame({"date": f.index, "delivery": front + (n - 1), "settle": f[n].values}) for n in (1, 2, 3, 4)]
    return pd.concat(parts).dropna().pivot(index="date", columns="delivery", values="settle")


def strike(F, T, v, point):
    """Strike with the given Black delta; the straddle strike has zero delta."""
    s, d = v * np.sqrt(T), POINTS[point]
    d1 = 0.0 if d == 0 else norm.ppf(d if d > 0 else 1 + d)
    return F * np.exp(s**2 / 2 - s * d1)


def smile_strikes(row, points, F, T):
    """Strikes that go with one day's vols at delta `points`."""
    row, d = np.asarray(row, float), np.array([POINTS[p] for p in points])
    s = row * np.sqrt(T)
    d1 = np.where(d == 0, 0.0, ndtri(np.where(d > 0, d, 1 + d)))
    return F * np.exp(s**2 / 2 - s * d1)


def smile_vol(row, points, F, T, K):
    """Volatility at strike(s) K from one day's vols at delta `points`, linear in log-strike
    and flat outside the last points. Missing vols are ignored."""
    row = np.asarray(row, float)
    ks = np.log(smile_strikes(row, points, F, T))
    ok = ~np.isnan(row)
    row, ks = row[ok], ks[ok]
    i = np.argsort(ks)
    return np.interp(np.log(K), ks[i], row[i])


def sell_options(px, vols, point, dtm, every=1, hedge_mult=1.0, at_the_money=False, hedge=True):
    """Sell one option (or straddle, for 0S) per expiry, dtm trading days before it expires,
    and delta hedge at settlement until expiry.

    every: re-hedge every so many days. hedge_mult: scales the volatility used for deltas.
    px: contracts(). vols: wti_vols(). Returns (trades, daily): one row per option sold, and
    P&L and futures traded per calendar day summed over all open options, in $/bbl.
    """
    trades, daily = [], []
    dates, points = px.index, list(vols.columns)
    have = set(vols.index.get_level_values(0))
    for m in px.columns:
        if m not in have or (ex := option_expiry(m)) > dates[-1]:
            continue
        end = dates.searchsorted(ex, side="right") - 1
        start = end - dtm
        if start < 0 or (ex - dates[end]).days > 4:
            continue
        F = px[m].iloc[start : end + 1]
        sm = vols.loc[m].reindex(F.index)
        # skip when the contract or its smile is missing on entry, or the price is not positive
        if F.isna().any() or (F <= 0).any() or pd.isna(sm.iloc[0].get(point, np.nan)):
            continue
        sm = sm.ffill()
        F0, T = F.iloc[0], np.arange(dtm, -1, -1) / 252
        v0 = sm.iloc[0][point]
        K = F0 if at_the_money else strike(F0, T[0], v0, point)
        f, sv = F.values, sm.values
        v = np.array([smile_vol(sv[i], points, f[i], T[i], K) for i in range(dtm)])

        def value(which, t, vol):
            c = lambda call: which(f[:-1], K, t, vol, call)
            return c(True) + c(False) if point == "0S" else c(point.endswith("C"))

        P = np.append(value(black, T[:-1], v), 0.0)
        pay_c, pay_p = max(f[-1] - K, 0), max(K - f[-1], 0)
        P[-1] = pay_c + pay_p if point == "0S" else pay_c if point.endswith("C") else pay_p
        delta = value(black_delta, T[:-1], v * hedge_mult) if hedge else np.zeros(dtm)
        delta = delta[(np.arange(dtm) // every) * every]       # held between re-hedges
        pnl = -np.diff(P) + delta * np.diff(f)
        traded = np.abs(np.diff(np.r_[0, delta, 0]))
        trades.append((m, F.index[0], F0, K, v0, P[0], P[-1], pnl.sum(), traded.sum()))
        daily.append(pd.DataFrame({"pnl": np.r_[0, pnl], "traded": traded}, F.index))
    cols = ["delivery", "entry", "futures", "strike", "vol", "premium", "payoff", "pnl", "traded"]
    trades = pd.DataFrame(trades, columns=cols)
    daily = pd.concat(daily).groupby(level=0).sum() if daily else pd.DataFrame(columns=["pnl", "traded"])
    return trades, daily
