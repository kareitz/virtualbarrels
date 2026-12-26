"""Download WTI and Brent futures settlements from LSEG Workspace into ./data.

Run: python lseg_futures.py    (Workspace must be open and signed in)

Writes, on this Mac only:
  data/lseg_nearby.csv  daily settlements, WTI contracts 1-37 and Brent 1-4
  data/wti_expiry.csv   last trading day of each WTI contract from June 1990
  data/wti_curve.csv    date, delivery (YYYY-MM), settle: WTI contracts 1-37 by delivery month
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
CODES = "FGHJKMNQUVXZ"
# LSEG repeats the previous price for a day after these contracts expired; EIA's
# front-contract series shows the true last trading days.
FIXED = {"1990-06": "1990-05-22", "1990-12": "1990-11-19"}


def _settle(ld, ric, start, end):
    for attempt in range(3):
        try:
            x = ld.get_history(ric, fields=["SETTLE"], interval="daily", start=start, end=end)
            return x["SETTLE"].dropna().astype(float) if len(x) else pd.Series(dtype=float)
        except Exception:
            if attempt == 2:
                raise


def download(workers=4):
    import lseg.data as ld
    import vbarrels as vb
    from lseg_session import open_session

    session = open_session()
    today = pd.Timestamp.today().normalize()
    spans = [("1983-01-01", "2004-12-31"), ("2004-12-28", str(today.date()))]
    rics = [f"CLc{i}" for i in range(1, 38)] + [f"LCOc{i}" for i in range(1, 5)]

    def nearby(ric):
        # two spans because one request returns at most 10,000 rows
        x = pd.concat([p for a, b in spans if len(p := _settle(ld, ric, a, b))])
        return x[~x.index.duplicated(keep="last")].rename(ric)

    def last_day(ym):
        year, month = ym
        rule = vb.wti_expiry(year, month)
        dy, dm = (year, month + 1) if month < 12 else (year + 1, 1)
        if rule >= today - pd.Timedelta("4D"):
            return f"{dy}-{dm:02d}", rule
        yy = dy % 100 if dy >= 2024 else dy % 10      # LSEG codes changed to two-digit years
        x = _settle(ld, f"CL{CODES[dm - 1]}{yy}^{dy // 10 % 10}",
                    str((rule - pd.Timedelta("12D")).date()), str((rule + pd.Timedelta("10D")).date()))
        return f"{dy}-{dm:02d}", x.index[-1]

    months = [(p.year, p.month) for p in pd.period_range("1990-05", today.to_period("M") + 1, freq="M")]
    try:
        with ThreadPoolExecutor(workers) as pool:
            prices = pd.concat(list(pool.map(nearby, rics)), axis=1).sort_index()
            expiry = pd.DataFrame(list(pool.map(last_day, months)), columns=["delivery", "last_trade"])
    finally:
        session.close()
    prices.rename_axis("date").to_csv(DATA / "lseg_nearby.csv")
    expiry["last_trade"] = pd.to_datetime(expiry.delivery.map(FIXED)).fillna(expiry.last_trade)
    expiry.to_csv(DATA / "wti_expiry.csv", index=False)


def build_curve(start="1990-05-24"):
    """Turn contracts 1-37 into delivery months. Contract 1 on any day is the
    earliest delivery whose last trading day has not passed. Each day keeps the
    unbroken run of contracts from the first."""
    p = pd.read_csv(DATA / "lseg_nearby.csv", parse_dates=["date"], index_col="date")
    p = p[[c for c in p if c.startswith("CLc")]][start:]
    e = pd.read_csv(DATA / "wti_expiry.csv", parse_dates=["last_trade"])
    front = pd.PeriodIndex(e.delivery, freq="M")[np.searchsorted(e.last_trade, p.index)]
    p = p.where(p.notna().cummin(axis=1))
    out = [pd.DataFrame({"date": p.index, "delivery": (front + i).astype(str), "settle": p[c].values})
           for i, c in enumerate(p)]
    out = pd.concat(out).dropna().sort_values(["date", "delivery"])
    out.to_csv(DATA / "wti_curve.csv", index=False)
    return out


if __name__ == "__main__":
    if "--build-only" not in sys.argv:
        download()
    c = build_curve()
    print(f"{len(c):,} rows, {c.date.min():%d %b %Y} to {c.date.max():%d %b %Y}, "
          f"{c.groupby('date').size().min()} to {c.groupby('date').size().max()} contracts a day")
