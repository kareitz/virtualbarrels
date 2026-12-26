"""Shared helpers for the Virtual Barrels notebooks: data loading, return
calculations, the storage models and chart styling.

Free data are downloaded once and cached as CSV in ./data. Call any loader with
refresh=True to download again. Licensed files (LSEG) are read from the folder named by
the VBARRELS_LSEG environment variable, or from ./data if it is not set. See README.md.
"""
import io
import json
import os
import subprocess
import zipfile
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.tseries.holiday import AbstractHolidayCalendar, GoodFriday, USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

DATA = Path(__file__).resolve().parent / "data"
DATA.mkdir(exist_ok=True)
LSEG = Path(os.environ.get("VBARRELS_LSEG", DATA)).expanduser()

# ---------------------------------------------------------------- loaders


def _get(url, *options):
    # curl rather than urllib: it honours the system proxy and certificates
    return subprocess.run(["curl", "-sSfL", "--retry", "3", "-m", "120", *options, url],
                          check=True, capture_output=True).stdout


def eia(series, refresh=False):
    """One EIA petroleum series by its history-file name, e.g. 'RCLC1d'."""
    f = DATA / f"eia_{series}.csv"
    if refresh or not f.exists():
        raw = _get(f"https://www.eia.gov/dnav/pet/hist_xls/{series}.xls")
        x = pd.read_excel(io.BytesIO(raw), sheet_name="Data 1", skiprows=2)
        x.columns = ["date", "value"]
        x.dropna().to_csv(f, index=False)
    return pd.read_csv(f, parse_dates=["date"]).set_index("date")["value"].rename(series)


def fred(series, refresh=False):
    """One FRED series by id."""
    f = DATA / f"fred_{series}.csv"
    if refresh or not f.exists():
        f.write_bytes(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"))
    x = pd.read_csv(f, na_values=".")
    x.columns = ["date", "value"]
    return x.assign(date=pd.to_datetime(x.date)).set_index("date")["value"].dropna().rename(series)


def world_demand(refresh=False):
    """World consumption of petroleum and other liquids, million barrels per day, by year
    from 1980 (EIA International Energy Statistics)."""
    f = DATA / "eia_world_demand.csv"
    if refresh or not f.exists():
        with zipfile.ZipFile(io.BytesIO(_get("https://www.eia.gov/opendata/bulk/INTL.zip"))) as z:
            line = next(q for q in z.open("INTL.txt") if b'"INTL.5-2-WORL-TBPD.A"' in q)
        x = pd.DataFrame(json.loads(line)["data"], columns=["year", "value"]).astype(float)
        x.astype({"year": int}).sort_values("year").to_csv(f, index=False)
    return pd.read_csv(f).set_index("year")["value"] / 1000


def oil_volumes(days=None):
    """Average daily futures volume by year, million barrels, one column per contract, or None.
    Each contract is averaged over its own trading days, or over `days` a year if given.

    oil_volumes.csv in the LSEG folder has columns date, contract, volume. contract is one
    of cme_wti, ice_brent, ice_wti, cme_brent and volume is the day's total over all
    delivery months, in contracts of 1,000 barrels. Days without a volume are left out.
    """
    f = LSEG / "oil_volumes.csv"
    if not f.exists():
        return None
    x = pd.read_csv(f, parse_dates=["date"]).dropna()
    x = x[x.volume > 0].groupby(["contract", "date"]).volume.sum().unstack(0)
    y = x.groupby(x.index.year)
    y = y.mean() if days is None else y.sum(min_count=1) / days
    return y.reindex(columns=["cme_wti", "ice_brent", "ice_wti", "cme_brent"]) / 1000


def yahoo(symbol, refresh=False):
    """Daily close and adjusted close from Yahoo Finance.

    Close is adjusted for splits only; adj also for dividends. Continuous futures
    symbols (CL=F, RB=F, HO=F, BZ=F) are the front contract with no roll adjustment.
    """
    f = DATA / f"yahoo_{symbol.replace('=', '_').replace('^', '')}.csv"
    if refresh or not f.exists():
        end = int(pd.Timestamp.now().timestamp())
        x = json.loads(_get("https://query1.finance.yahoo.com/v8/finance/chart/"
                            f"{quote(symbol)}?interval=1d&period1=0&period2={end}", "-A", "Mozilla/5.0"))["chart"]["result"][0]
        # convert with the time zone, not a fixed offset, or summer dates fall a day early
        date = pd.to_datetime(x["timestamp"], unit="s", utc=True).tz_convert(x["meta"]["exchangeTimezoneName"])
        date = date.tz_localize(None).normalize()
        pd.DataFrame({"date": date, "close": x["indicators"]["quote"][0]["close"],
                      "adj": x["indicators"]["adjclose"][0]["adjclose"]}).dropna().to_csv(f, index=False)
    x = pd.read_csv(f, parse_dates=["date"]).set_index("date")
    return x[~x.index.duplicated(keep="last")]


def wti_nearby(refresh=False):
    """Daily settlements of the first four WTI contracts (EIA, ends 5 Apr 2024;
    with wti_curve.csv present, gaps are filled and the series continues from it).

    The second contract is missing before 1985 and on scattered days after. Those
    gaps take the geometric mean of contracts 1 and 3. Scattered gaps in the first
    contract take the second plus the previous day's spread. `filled` marks the rows.
    """
    d = pd.DataFrame({i: eia(f"RCLC{i}d", refresh) for i in (1, 2, 3, 4)})
    x = curve("wti")
    if x is not None:   # fill EIA's gaps, then continue past its last date
        d = d.combine_first(x[x.n <= 4].pivot(index="date", columns="n", values="settle"))
    gap = d[2].isna() & (d[1] > 0) & (d[3] > 0)
    gap1 = d[1].isna() & d[2].notna()
    d["filled"] = gap | gap1
    d.loc[gap, 2] = np.sqrt(d.loc[gap, 1] * d.loc[gap, 3])
    d.loc[gap1, 1] = d.loc[gap1, 2] + (d[1] - d[2]).ffill(limit=3)[gap1]
    return d


def last_month(d):
    """Last complete month in d, as "YYYY-MM"."""
    t = d.index[-1]
    m = t.to_period("M")
    return str(m if (t + pd.offsets.BDay(1)).to_period("M") > m else m - 1)


def cot_wti(refresh=False):
    """Net NYMEX WTI futures positions by trader group (CFTC disaggregated report,
    futures only, weekly from June 2006), in contracts of 1,000 barrels.

    PMPU: producers, merchants, processors, users. SD: swap dealers.
    NC: non-commercial, which is managed money plus other reportables.
    """
    f = DATA / "cftc_wti.csv"
    if refresh or not f.exists():
        url = ("https://publicreporting.cftc.gov/resource/72hh-3qpy.csv?"
               "cftc_contract_market_code=067651&$limit=50000&$order=report_date_as_yyyy_mm_dd")
        f.write_bytes(_get(url))
    x = pd.read_csv(f, parse_dates=["report_date_as_yyyy_mm_dd"]).set_index("report_date_as_yyyy_mm_dd")
    x = x[x.futonly_or_combined == "FutOnly"].sort_index()
    net = lambda long, short: x[long] - x[short]
    return pd.DataFrame({
        "PMPU": net("prod_merc_positions_long", "prod_merc_positions_short"),
        "SD": net("swap_positions_long_all", "swap__positions_short_all"),
        "NC": net("m_money_positions_long_all", "m_money_positions_short_all")
        + net("other_rept_positions_long", "other_rept_positions_short")}).rename_axis("date")


def cot_brent(refresh=False):
    """Net ICE Brent futures positions, same groups as cot_wti (ICE yearly files, from 2011)."""
    f = DATA / "ice_brent.csv"
    if refresh or not f.exists():
        parts = []
        for year in range(2011, pd.Timestamp.today().year + 1):
            raw = _get(f"https://www.ice.com/publicdocs/futures/COTHist{year}.csv")
            x = pd.read_csv(io.BytesIO(raw), low_memory=False)
            x.columns = x.columns.str.strip().str.replace("__", "_")  # older files write Swap__Positions
            name = x["Market_and_Exchange_Names"].str.strip()
            parts.append(x[name == "ICE Brent Crude Futures - ICE Futures Europe"])
        x = pd.concat(parts)
        x.index = pd.to_datetime(x["As_of_Date_In_Form_YYMMDD"].astype(int).astype(str), format="%y%m%d")
        net = lambda a: x[f"{a}_Positions_Long_All"].astype(float) - x[f"{a}_Positions_Short_All"].astype(float)
        out = pd.DataFrame({"PMPU": net("Prod_Merc"), "SD": net("Swap"), "NC": net("M_Money") + net("Other_Rept")})
        out[~out.index.duplicated()].sort_index().rename_axis("date").to_csv(f)
    return pd.read_csv(f, parse_dates=["date"]).set_index("date")


def curve(name):
    """A full futures curve from the LSEG folder, or None if it has not been supplied.

    name is "wti", "brent" or "ho", read from {name}_curve.csv with columns
    date, delivery (YYYY-MM), settle: one row per date and delivery month.
    """
    f = LSEG / f"{name}_curve.csv"
    if not f.exists():
        return None
    x = pd.read_csv(f, parse_dates=["date"]).dropna().drop_duplicates(["date", "delivery"], keep="last")
    x["delivery"] = pd.PeriodIndex(x.delivery, freq="M")
    x = x.sort_values(["date", "delivery"]).reset_index(drop=True)
    x["n"] = x.groupby("date").cumcount() + 1   # 1 = nearest delivery still trading
    return x


def curve_nearby(x, n):
    """Price of the n-th nearby in a curve() table, with its daily change and log-return.
    Changes always compare the same delivery month, so rolls add nothing."""
    x = x.sort_values(["delivery", "date"])
    prev = x.groupby("delivery").settle.shift()
    ok = (prev > 0) & (x.settle > 0)
    y = x.assign(price=x.settle, chg=x.settle - prev, ret=np.log((x.settle / prev).where(ok)))
    return y[y.n == n].set_index("date").sort_index()[["price", "chg", "ret"]]


def stocks(refresh=False):
    """Weekly crude stocks, million barrels: Cushing, PADD 2, US excluding SPR."""
    return pd.DataFrame({
        "Cushing": eia("W_EPC0_SAX_YCUOK_MBBLw", refresh),
        "PADD2": eia("WCESTP21w", refresh),
        "US": eia("WCESTUS1w", refresh)}).dropna() / 1000


def capacity(refresh=False):
    """Working crude storage capacity, million barrels (EIA, 2011 to March 2024).

    US and PADD 2 include refinery tanks, because their stock series do.
    """
    f = DATA / "eia_capacity.csv"
    if refresh or not f.exists():
        raw = io.BytesIO(_get("https://www.eia.gov/petroleum/storagecapacity/crudeoilstorage.xlsx"))
        both = "Refinery and Tank and Underground Working Storage Capacity"
        out = {}
        for sheet, name, row in (("Cushing", "Cushing", "Tank Working Storage Capacity"),
                                 ("PADD 2", "PADD2", both), ("US", "US", both)):
            x = pd.read_excel(raw, sheet_name=sheet, header=None)
            dates = pd.to_datetime(x.iloc[3, 1:], errors="coerce")
            vals = x[x[0].astype(str).str.strip() == row].iloc[0, 1:]
            ok = dates.notna() & vals.notna()
            out[name] = pd.Series(vals[ok].astype(float).values / 1000,
                                  (dates[ok] + pd.offsets.MonthEnd(0)).values)
        pd.DataFrame(out).rename_axis("date").to_csv(f)
    return pd.read_csv(f, parse_dates=["date"]).set_index("date")


def utilization():
    """Stocks / capacity. Capacity is interpolated between surveys and held flat after the last."""
    s, c = stocks(), capacity()
    c = c.reindex(c.index.union(s.index)).interpolate("time").reindex(s.index)
    return (s / c).dropna()


# ---------------------------------------------------------------- calendar and returns


class _Nymex(AbstractHolidayCalendar):
    rules = USFederalHolidayCalendar.rules + [GoodFriday]


@lru_cache(maxsize=None)
def nymex_days(year):
    """Business-day offset that skips NYMEX energy holidays in the given year."""
    hol = set(_Nymex().holidays(f"{year}-01-01", f"{year}-12-31"))
    # The Friday after Thanksgiving did not count as a business day until 2015, except in
    # 1990 and 2001 (labelled contracts show December 1990 trading to 19 November).
    # Monday 24 December did not count in 1990, 2001 and 2007. Both rules were set
    # by comparing with the roll dates in futures price data, not from an exchange calendar.
    # December 1989 traded to 20 November on LSEG, but EIA's series moves to January that day.
    # The dates here decode EIA's series, so 1989 keeps the rule's 17 November.
    if year < 2016 and year not in (1990, 2001):
        hol.add(pd.date_range(f"{year}-11-01", periods=4, freq="W-THU")[3] + pd.Timedelta(days=1))
    if year in (1990, 2001, 2007):
        hol.add(pd.Timestamp(year, 12, 24))
    return CustomBusinessDay(holidays=sorted(hol)), hol


@lru_cache(maxsize=None)
def wti_expiry(year, month):
    """Last trading day falling in the given calendar month: three business days
    before the 25th, or before the last business day preceding a non-business 25th."""
    bd, hol = nymex_days(year)
    t = pd.Timestamp(year, month, 25)
    if t.weekday() > 4 or t in hol:
        t -= bd
    return t - 3 * bd


def monthly_roll(d):
    """Long the prompt contract, rolled to the second nearby on the last business
    day of each month. Log-returns, split into spot and roll as in Eq. (2.12)."""
    p = d[[1, 2]].dropna()  # both legs priced on the same day
    m = p.groupby(p.index.to_period("M")).last()
    out = pd.DataFrame({"excess": np.log(m[1] / m[2].shift()), "spot": np.log(m[1] / m[1].shift())})
    out["roll"] = out.excess - out.spot
    return out.dropna()


def _calendar(d):
    """Prices of contracts 1-4 with gaps filled, plus each day's place in the expiry cycle."""
    f = d[[1, 2, 3, 4]].copy()
    f[3] = f[3].fillna(np.sqrt(f[2] * f[4].where(f[2] > 0)))
    f[4] = f[4].fillna(f[3] ** 2 / f[2])
    f = f.dropna(subset=[1, 2, 3])
    months = f.index.to_period("M")
    ex = {m: wti_expiry(m.year, m.month) for m in months.unique()}
    expiry = pd.DatetimeIndex([ex[m] for m in months])
    k = np.arange(len(f))
    days_left = np.searchsorted(f.index, expiry, side="right") - 1 - k
    return f, days_left, f.index > expiry


def prompt_returns(d):
    """Daily log-returns of a prompt position rolled on the last business day of the
    month into the second nearby (which becomes prompt at mid-month expiry)."""
    f, _, after = _calendar(d)
    held = pd.Series(np.where(after, f[1], f[2]), index=f.index)
    m = f.index.to_period("M")
    new_month = np.r_[True, m[1:] != m[:-1]]
    return np.log(held / held.shift().where(~new_month, f[2].shift())).dropna(), f


def nearby_returns(d, n):
    """Daily change and log-return of the n-th nearby (n = 1, 2, 3). On the day after an
    expiry the comparison is with the same contract, which was then n + 1."""
    f, _, _ = _calendar(d)
    m = f.index.to_period("M")
    ex = {p: wti_expiry(p.year, p.month) for p in m.unique()}
    passed = pd.Series(f.index > pd.DatetimeIndex([ex[p] for p in m]), f.index)
    first = passed & ~passed.shift(fill_value=True)     # first day after an expiry
    prev = f[n].shift().where(~first, f[n + 1].shift())
    ok = (prev > 0) & (f[n] > 0)
    return pd.DataFrame({"price": f[n], "chg": f[n] - prev, "ret": np.log((f[n] / prev).where(ok))}).iloc[1:]


def wti_extended(d, n=3):
    """nearby_returns for as long as d runs, continued with Yahoo's front contract if d is
    EIA data only. The front contract has no return on roll days, because the next
    contract's price is not available there. `front` marks the continuation."""
    a = nearby_returns(d, n)
    if curve("wti") is not None:
        return a.assign(front=False)
    y = yahoo("CL=F")["close"]
    b = pd.DataFrame({"price": y, "chg": y.diff(), "ret": np.log(y.where(y > 0)).diff()})[a.index[-1]:].iloc[1:]
    for p in b.index.to_period("M").unique():
        after = b.index[b.index > wti_expiry(p.year, p.month)]
        if len(after):
            b.loc[after[0], ["chg", "ret"]] = np.nan
    return pd.concat([a.assign(front=False), b.assign(front=True)])


def spread_pnl(d, roll_days=4):
    """Daily P&L, $/bbl, of being short the F1 - F2 spread, rolled to F2 - F3 at the
    close `roll_days` business days before F1 expires. The default of 4 is the fifth-last
    trading day counting expiry itself, which fits the book's Figure 6.3 best."""
    f, left, after = _calendar(d)
    s12, s23 = f[1] - f[2], f[2] - f[3]
    late = (left <= roll_days) & ~after                # already rolled, F1 not yet expired
    close = pd.Series(np.where(late, s23, s12), index=f.index)
    was_late, expired = np.r_[False, late[:-1]], np.r_[False, left[:-1] == 0]
    today = pd.Series(np.where(was_late & ~expired, s23, s12), index=f.index)
    return -(today - close.shift()).dropna(), f


def sign(x):
    """Sign with sign(0) = +1, the book's convention."""
    return pd.Series(np.where(x >= 0, 1, -1), index=x.index).where(x.notna())


def momentum(p, m, n):
    """Crossover momentum MA(m) - MA(n); m = 1 is the basic version."""
    return p.rolling(m).mean() - p.rolling(n).mean()


def backtest(signal, ret, start, end):
    """Apply yesterday's signal to today's return. Returns daily strategy returns."""
    return (signal.shift() * ret)[start:end].dropna()


def stats(q):
    """Average annual log-return and information ratio of daily returns."""
    ann = q.mean() * 252
    return ann, ann / (q.std() * np.sqrt(252))


def own_rate(spot, fut, years, r):
    """Oil own rate of interest, Eq. (2.6)."""
    return r + np.log(spot / fut) / years


# ---------------------------------------------------------------- storage models


def squeeze(x, k, sigma, xbar, C, xmin=0.0, xmax=1.0, T=1 / 12):
    """Futures spread as a function of inventory, Eq. (3.16)."""
    y = xbar + (np.asarray(x, float) - xbar) * np.exp(-k * T)
    tau = (1 - np.exp(-2 * k * T)) / (2 * k)
    dens = lambda z: np.exp(-z**2 / (2 * sigma**2 * tau)) / np.sqrt(2 * np.pi * tau) / sigma
    return dens(y - xmin) - dens(xmax - y) - C


def solve_storage(a, elasticity=0.5, xmax=0.6, cost=0.01, beta=0.99, n_iter=400):
    """Canonical storage problem, Eqs. (3.3)-(3.4), by iterating on the price function.

    Supply shocks are normal(1, 0.15); storage cost rises without limit near xmax.
    Returns the equilibrium price and carry-out at each availability in `a`.
    """
    z, w = np.polynomial.hermite_e.hermegauss(15)
    z, w = np.clip(1 + 0.15 * z, 0.3, None), w / w.sum()
    inv_d = lambda q: np.maximum(q, 1e-6) ** (-1 / elasticity)
    price = inv_d(a)
    for _ in range(n_iter):
        lo, hi = np.zeros_like(a), np.minimum(a - 1e-6, xmax * (1 - 1e-6))
        for _ in range(40):  # bisection on carry-out x
            x = (lo + hi) / 2
            fwd = sum(wi * np.interp(x + zi, a, price) for zi, wi in zip(z, w))
            keep = beta * fwd - cost * xmax / (xmax - x) > inv_d(a - x)
            lo, hi = np.where(keep, x, lo), np.where(keep, hi, x)
        new = inv_d(a - lo)
        if np.max(np.abs(new - price)) < 1e-8:
            break
        price = new
    return new, lo


# ---------------------------------------------------------------- charts

BLUE, ORANGE, GREY, INK, INK2, GRID = "#257de0", "#f47230", "#a3a3a3", "#191919", "#666666", "#e7e7e7"


def style():
    plt.rcParams.update({
        "figure.figsize": (9, 4.4), "figure.dpi": 110, "savefig.bbox": "tight",
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#c2c2c2", "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "xtick.color": INK2, "ytick.color": INK2, "ytick.left": False, "text.color": INK,
        "lines.linewidth": 1.8, "legend.frameon": False, "font.size": 9.5,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, "#00b894", "#f2a600"])})


def legend(ax, *others, ncol=4):
    """One legend below the plot, merging any twin axes."""
    h, l = ax.get_legend_handles_labels()
    for o in others:
        hh, ll = o.get_legend_handles_labels()
        h, l = h + hh, l + ll
    ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=ncol)


def twin(ax, label):
    """Second y axis. The book uses these, so its charts are reproduced with them."""
    b = ax.twinx()
    b.grid(False)
    b.set_ylabel(label)
    b.tick_params(right=False)
    return b


def plot_annual(q, title, ylim=(-1.0, 1.5)):
    """Annual returns as bars with the cumulative return on a second axis."""
    y = q.groupby(q.index.year).sum()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    b = twin(ax, "Cumulative log-return")
    ax.bar(y.index, y, 0.6, color=ORANGE, label="Annual return")
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.axhline(-0.25, color=GREY, ls="--", lw=1.4, label="Loss threshold")
    b.plot(y.index, y.cumsum(), color=BLUE, label="Cumulative return (right)")
    for a in (ax, b):
        a.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set(title=title, ylabel="Annual log-return", ylim=ylim)
    legend(ax, b)
    return y


def check(rows):
    """Table of book values against ours: rows of (item, book, ours)."""
    return pd.DataFrame(rows, columns=["Item", "Book", "This notebook"]).style.hide(axis="index")
