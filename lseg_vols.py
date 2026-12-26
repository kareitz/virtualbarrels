"""Download ready-made WTI implied volatilities from LSEG Workspace into ./data.

Run: python lseg_vols.py [part parts]    then    python lseg_vols.py --merge
(Workspace must be open and signed in.) One request per contract month and delta point,
about 2,000 in all. Parts can be restarted: finished series are skipped.
The merge step writes data/wti_vols.csv, on this Mac only. LSEG's series start on 29 October 2012.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import vbarrels as vb

CODES = "FGHJKMNQUVXZ"
POINTS = {**{f"{d}P": f"{d}P" for d in (10, 20, 25, 30, 40)}, "0S": "AT", **{f"{d}C": f"{d}C" for d in (40, 30, 25, 20, 10)}}


def jobs():
    now = pd.Timestamp.today().normalize()
    front = now.to_period("M") + 1
    front += int(now > vb.wti_expiry(now.year, now.month))
    return [(m, p) for m in pd.period_range("2012-12", front + 12, freq="M") for p in POINTS]


def fetch(ld, m, point):
    today = pd.Timestamp.today().normalize()
    prev = m - 1          # the options expire in this month, and its decade is the suffix
    expired = vb.wti_expiry(prev.year, prev.month) - pd.Timedelta("3D") < today
    code = "CLATMIVM" if point == "0S" else f"CL{POINTS[point]}IVM"
    base = f"{code}{CODES[m.month - 1]}{m.year % 100:02d}"
    tries = [f"{base}^{prev.year // 10 % 10}", base] if expired else [base]
    for ric in tries:
        for attempt in range(4):
            try:
                x = ld.get_history(ric, fields=["SETTLE"], interval="daily", start="2012-10-01", end=str(today.date()))
                if len(x):
                    s = x["SETTLE"].dropna().astype(float)
                    return pd.DataFrame({"date": s.index, "delivery": str(m), "point": point, "vol": s.values / 100})
                break
            except Exception as e:
                if "not found" in str(e):
                    break
                if attempt == 3:
                    raise
    return None


def merge():
    fs = sorted(vb.DATA.glob("vols_part*.csv"))
    x = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["date", "delivery", "point"], keep="last")
    x = x[x.vol > 0].sort_values(["date", "delivery", "point"])
    x.to_csv(vb.DATA / "wti_vols.csv", index=False)
    print(f"{len(x):,} rows, {x.date.min()} to {x.date.max()}, {x.delivery.nunique()} contract months")


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge()
        sys.exit()
    import lseg.data as ld
    from lseg_session import open_session

    part, parts = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (0, 1)
    f, g = vb.DATA / f"vols_part{part}.csv", vb.DATA / f"vols_part{part}_empty.txt"
    done = set(map(tuple, pd.read_csv(f)[["delivery", "point"]].drop_duplicates().values)) if f.exists() else set()
    if g.exists():
        done |= {tuple(l.split()) for l in g.read_text().splitlines()}
    todo = [j for j in jobs()[part::parts] if (str(j[0]), j[1]) not in done]
    s = open_session()
    with ThreadPoolExecutor(2) as pool:
        for (m, p), x in zip(todo, pool.map(lambda j: fetch(ld, *j), todo)):
            if x is None:
                with g.open("a") as h:
                    h.write(f"{m} {p}\n")
            else:
                x.to_csv(f, mode="a", header=not f.exists(), index=False)
    s.close()
    print(f"part {part}: {len(todo)} series requested", flush=True)
