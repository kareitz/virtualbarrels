"""Download daily futures volumes for Figure 1.1 from LSEG Workspace. Run: python lseg_volumes.py
(Workspace must be open and signed in.) Four requests; writes data/oil_volumes.csv on this Mac only:
date, contract (cme_wti, ice_brent, ice_wti, cme_brent), volume in lots of 1,000 barrels,
summed by LSEG over all contract months (field TOTCNTRVOL).
"""
import lseg.data as ld
import pandas as pd

import vbarrels as vb
from lseg_session import open_session

RICS = {"cme_wti": "CLc1", "ice_brent": "LCOc1", "ice_wti": "WTCLc1", "cme_brent": "BZZc1"}

if __name__ == "__main__":
    s, out = open_session(), []
    for name, ric in RICS.items():
        x = ld.get_history(ric, fields=["TOTCNTRVOL"], interval="daily", start="1988-01-01", end=str(pd.Timestamp.today().date()))
        v = pd.to_numeric(x["TOTCNTRVOL"], errors="coerce").dropna()
        out.append(pd.DataFrame({"date": v.index, "contract": name, "volume": v.astype("int64").values}))
    s.close()
    d = pd.concat(out)
    d.to_csv(vb.DATA / "oil_volumes.csv", index=False)
    print(d.groupby("contract").agg(days=("volume", "size"), first=("date", "min"), last=("date", "max"), zeros=("volume", lambda v: (v == 0).sum())).to_string())
