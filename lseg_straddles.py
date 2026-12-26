"""Download three-month at-the-money WTI straddles from LSEG Workspace into ./data.

Run: python lseg_straddles.py [part parts]    (Workspace must be open and signed in)

One straddle per contract month: entered 60 trading days before the option expires,
at the whole-dollar strike nearest the futures price. If that strike fails the
checks at entry, the next nearest is tried, up to three. About two requests a month.
Writes data/straddles_<part>.csv, on this Mac only. Finished months are skipped,
so an interrupted run can be restarted.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import vbarrels as vb

CALL, PUT, DTM = "ABCDEFGHIJKL", "MNOPQRSTUVWX", 60


def trades(first="2003-03", today=None):
    """Entry date, expiry date and futures price for each contract month."""
    today = today or pd.Timestamp.today().normalize()
    P = vb.curve("wti").pivot(index="date", columns="delivery", values="settle")
    last = pd.read_csv(vb.DATA / "wti_expiry.csv", parse_dates=["last_trade"]).set_index("delivery").last_trade
    out = []
    for m in pd.period_range(first, P.columns[-1], freq="M"):
        if str(m) not in last or last[str(m)] >= today:
            continue
        s = P[m].dropna()[:last[str(m)]].iloc[:-3]       # options expire three business days earlier
        if len(s) > DTM and s.index[-DTM - 1] >= pd.Timestamp("2003-01-02"):
            out.append((m, s.index[-DTM - 1], s.index[-1], s.iloc[-DTM - 1]))
    return pd.DataFrame(out, columns=["delivery", "entry", "expiry", "F0"])


def ric(m, k, put):
    yy = f"{m.year % 100:02d}" if m.year >= 2024 else str(m.year % 10)
    return f"CL{k * 10}{(PUT if put else CALL)[m.month - 1]}{yy}^{CALL[m.month - 1]}{m.year % 100:02d}"


def fetch(ld, t):
    ks = sorted(range(int(t.F0) - 2, int(t.F0) + 4), key=lambda k: abs(k - t.F0))[:3]
    log, used = [], 0
    for k in ks:
        leg = {}
        for name, put in (("call", False), ("put", True)):
            used += 1
            for attempt in range(3):
                try:
                    x = ld.get_history(ric(t.delivery, k, put), fields=["SETTLE"], interval="daily",
                                       start=str((t.entry - pd.Timedelta("4D")).date()), end=str((t.expiry + pd.Timedelta("1D")).date()))
                    leg[name] = x["SETTLE"].dropna().astype(float) if len(x) else pd.Series(dtype=float)
                    break
                except Exception as e:
                    if "not found" in str(e):
                        leg[name] = pd.Series(dtype=float)
                        break
                    if attempt == 2:
                        raise
        x = pd.DataFrame(leg)
        x.index = pd.DatetimeIndex(x.index)              # an empty result has no dates
        x = x.sort_index()[t.entry:t.expiry]
        if t.entry in x.index and x.loc[t.entry].notna().all():
            gap = x.loc[t.entry, "call"] - x.loc[t.entry, "put"] - (t.F0 - k)
            if abs(gap) < 0.15:                          # put-call parity at entry
                return x.assign(delivery=str(t.delivery), strike=k).rename_axis("date").reset_index(), used, log
            log.append(f"{t.delivery} {k}: parity gap {gap:.2f}")
        else:
            log.append(f"{t.delivery} {k}: no price on entry day ({len(x)} days)")
    return None, used, log


if __name__ == "__main__":
    import lseg.data as ld
    from lseg_session import open_session

    part, parts = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (0, 1)
    f = vb.DATA / f"straddles_{part}.csv"
    done = set(pd.read_csv(f).delivery) if f.exists() else set()
    todo = [t for t in trades().iloc[part::parts].itertuples(index=False) if str(t.delivery) not in done]
    s = open_session()
    n = 0
    with ThreadPoolExecutor(3) as pool:
        for x, used, log in pool.map(lambda t: fetch(ld, t), todo):
            n += used
            for line in log:
                print(line, flush=True)
            if x is not None:
                x.to_csv(f, mode="a", header=not f.exists(), index=False)
    s.close()
    print(f"part {part}: {len(todo)} months, {n} requests", flush=True)
