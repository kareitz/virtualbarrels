"""Download WTI implied volatilities by strike/futures ratio from LSEG Workspace, for Figure 10.6.

Run: python lseg_smiles.py [part parts]    then    python lseg_smiles.py --merge
(Workspace must be open and signed in.) Covers contract months that were third nearby from
January 2015 on, about 1,450 requests. Finished series are skipped on a restart.
Writes data/wti_smile_vols.csv (date, delivery, ratio, vol), on this Mac only.
The at-the-money level (ratio 1.0) is point 0S in wti_vols.csv.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

import vbarrels as vb
from lseg_vols import CODES

RATIOS = (50, 60, 70, 80, 90, 110, 120, 130, 140, 150)


def jobs():
    x = vb.curve("wti")
    x = x[(x.n == 3) & (x.date >= "2015-01-01")]
    return [(m, r) for m in sorted(pd.PeriodIndex(x.delivery.unique(), freq="M")) for r in RATIOS]


def fetch(ld, m, ratio):
    today = pd.Timestamp.today().normalize()
    prev = m - 1          # the options expire in this month, and its decade is the suffix
    base = f"CL{ratio}IVM{CODES[m.month - 1]}{m.year % 100:02d}"
    expired = vb.wti_expiry(prev.year, prev.month) - pd.Timedelta("3D") < today
    for ric in ([f"{base}^{prev.year // 10 % 10}", base] if expired else [base]):
        for attempt in range(4):
            try:
                x = ld.get_history(ric, fields=["SETTLE"], interval="daily", start="2012-10-01", end=str(today.date()))
                s = x["SETTLE"].dropna().astype(float)
                if len(s):
                    return pd.DataFrame({"date": s.index, "delivery": str(m), "ratio": ratio / 100, "vol": s.values / 100})
                break
            except Exception as e:
                if "not found" in str(e):
                    break
                if attempt == 3:
                    raise
    return None


def merge():
    x = pd.concat([pd.read_csv(f) for f in sorted(vb.DATA.glob("smiles_part?.csv"))])
    x = x.drop_duplicates(["date", "delivery", "ratio"], keep="last")
    x = x[x.vol > 0].sort_values(["date", "delivery", "ratio"])
    x.to_csv(vb.DATA / "wti_smile_vols.csv", index=False)
    print(f"{len(x):,} rows, {x.date.min()} to {x.date.max()}, {x.delivery.nunique()} contract months")


if __name__ == "__main__":
    if "--merge" in sys.argv:
        merge()
        sys.exit()
    import lseg.data as ld
    from lseg_session import open_session

    part, parts = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (0, 1)
    f, g = vb.DATA / f"smiles_part{part}.csv", vb.DATA / f"smiles_part{part}_empty.txt"
    done = {(d, round(r * 100)) for d, r in pd.read_csv(f)[["delivery", "ratio"]].drop_duplicates().values} if f.exists() else set()
    if g.exists():
        done |= {(a, int(b)) for a, b in (l.split() for l in g.read_text().splitlines())}
    todo = [j for j in jobs()[part::parts] if (str(j[0]), j[1]) not in done]
    s = open_session()
    with ThreadPoolExecutor(2) as pool:
        for (m, r), x in zip(todo, pool.map(lambda j: fetch(ld, *j), todo)):
            if x is None:
                with g.open("a") as h:
                    h.write(f"{m} {r}\n")
            else:
                x.to_csv(f, mode="a", header=not f.exists(), index=False)
    s.close()
    print(f"part {part}: {len(todo)} series requested", flush=True)
