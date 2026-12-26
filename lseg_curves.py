"""Download Brent and heating oil futures curves from LSEG Workspace into ./data.

Run: python lseg_curves.py [brent|ho] [--all]    (Workspace must be open and signed in)
Writes data/{name}_curve.csv (contracts 1-4 by delivery month) and data/{name}_expiry.csv,
on this Mac only. WTI is handled by lseg_futures.py.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import vbarrels as vb

CODES = "FGHJKMNQUVXZ"
SPEC = {"brent": ("LCO", "1992-11-01"), "ho": ("HO", "2015-04-01")}


def settle(ld, ric, start, end):
    for attempt in range(3):
        try:
            x = ld.get_history(ric, fields=["SETTLE"], interval="daily", start=str(start.date()), end=str(end.date()))
            return x["SETTLE"].dropna().astype(float) if len(x) else pd.Series(dtype=float)
        except Exception:
            if attempt == 2:
                raise


def main(name):
    import lseg.data as ld
    from lseg_session import open_session

    root, start = SPEC[name]
    start, today = pd.Timestamp(start), pd.Timestamp.today().normalize()
    session = open_session()

    def contract(m):
        first = m.to_timestamp()
        live = first - pd.Timedelta("20D") >= today          # may still be trading
        yy = f"{m.year % 100:02d}" if m.year >= 2024 and name != "brent" else str(m.year % 10)   # Brent keeps one digit
        x = settle(ld, f"{root}{CODES[m.month - 1]}{yy}^{m.year // 10 % 10}", first - pd.Timedelta("80D"), first) if not live else []
        return m, x

    f = vb.DATA / f"{name}_expiry.csv"      # months already settled in an earlier run are not asked for again
    known = {pd.Period(k, "M"): pd.Timestamp(v) for k, v in pd.read_csv(f).values} if f.exists() and "--all" not in sys.argv else {}
    months = [m for m in pd.period_range(start.to_period("M") + 1, today.to_period("M") + 2, freq="M") if m not in known]
    failed = []

    def safe(m):
        try:
            return contract(m)
        except Exception as e:
            failed.append((str(m), str(e)[-90:]))
            return m, []

    try:
        with ThreadPoolExecutor(4) as pool:
            near = pd.concat(list(pool.map(lambda i: settle(ld, f"{root}c{i}", start, today).rename(i), (1, 2, 3, 4))), axis=1)
            legs = dict(pool.map(safe, months))
    finally:
        session.close()
    near = near.sort_index()
    expiry = pd.Series({**known, **{m: x.index[-1] for m, x in legs.items() if len(x)}}).sort_index()
    live = [m for m in months if m > expiry.index[-1]]
    print("no data for", failed, "| still trading:", [str(m) for m in live])
    front = expiry.index.append(pd.PeriodIndex([expiry.index[-1] + 1], freq="M"))[np.searchsorted(expiry.values, near.index.values)]
    out = pd.concat([pd.DataFrame({"date": near.index, "delivery": front + (i - 1), "settle": near[i].values}) for i in near])
    # each day keeps the unbroken run of contracts from the first
    ok = near.notna().cummin(axis=1)
    out = out[np.concatenate([ok[i].values for i in near])].sort_values(["date", "delivery"])
    both = pd.concat([pd.DataFrame({"date": x.index, "delivery": m, "contract": x.values}) for m, x in legs.items() if len(x)])
    j = out.merge(both, on=["date", "delivery"])
    bad = j[(j.settle - j.contract).abs() > 0.005 * (1 if name == "brent" else 0.03)]
    print(f"{name}: {len(out):,} rows, {len(near)} days, days with 4 contracts {ok.all(axis=1).sum()}; "
          f"checked against single contracts {len(j):,}, different {len(bad)}")
    print(bad.head(25).to_string())
    out.to_csv(vb.DATA / f"{name}_curve.csv", index=False)
    expiry.rename_axis("delivery").rename("last_trade").to_csv(vb.DATA / f"{name}_expiry.csv")


if __name__ == "__main__":
    main(sys.argv[1])
