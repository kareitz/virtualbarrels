# Virtual Barrels in Python

One notebook per chapter of the book, plus two shared modules: `vbarrels.py` (data, returns, storage models, chart style) and `vboptions.py` (option formulas and the option-selling backtest). Each data chart appears twice where the data allow: over the book's dates, then to the latest record.

Run with Python 3.11 or later and `pip install jupyter pandas numpy scipy matplotlib xlrd openpyxl`. `curl` must be on the path. Free downloads are cached in `data/`; delete a file there to refresh it.

## What is still missing

Every notebook runs without LSEG data. Charts that need it either show a labelled stand-in or say what is missing.

| Notebook | Without LSEG files | Files that complete it |
|---|---|---|
| `ch01_introduction` | Bars of 1.1 redrawn from the printed chart | `oil_volumes.csv` |
| `ch02_oil_money_yields` | 2.2 shows the government's loan rates only; 2.3 uses contracts 1 and 4 | `wti_curve.csv` |
| `ch03_storage_squeeze` | Complete, except that 3.10 shows daily prices (see below) | none |
| `ch04_financialization` | Complete to March 2024 | `wti_curve.csv` for later dates |
| `ch05_risk_premia` | 5.6 and 5.7 use contracts 1 and 4, not 1 and 13 | `wti_curve.csv` |
| `ch06_quantamentals` | 6.5 and 6.6 use spot prices, not third nearby futures | `wti_curve.csv`, `brent_curve.csv` |
| `ch07_macro_trading` | Complete; the front contract replaces the third from April 2024 | `wti_curve.csv` |
| `ch08_options_volatilities` | 8.7 not drawn; 8.6 and 8.8 redrawn from the printed charts | `wti_vols.csv`, `wti_curve.csv` |
| `ch09_negative_gamma` | 9.1, 9.2, 9.5 to 9.11 not calculated; Table 9.1 has fair values only | `wti_vols.csv`, `wti_curve.csv` |
| `ch10_volatility_smile` | 10.4 and 10.5 use the OVX index; 10.6 not drawn | `wti_vols.csv`, `wti_smile_vols.csv`, `wti_curve.csv` |
| `ch11_term_structure_exotics` | Complete; 11.1 redrawn from the printed chart | none |
| `ch12_volatility_arbitrage` | Complete | none |
| `ch13_spread_options` | 13.5 uses front contracts for the cross-asset lines, and contracts 3 and 4 for 5 and 6 | `wti_curve.csv`, `brent_curve.csv`, `ho_curve.csv` |

With the LSEG files in place, three charts in chapter 10 still differ from the book. Figures 10.4 and 10.5 match it by eye for 2015 to 2022, but LSEG's volatilities start in October 2012 and are almost missing for 2021, so most of the book's 2000 to 2014 points are absent. Figure 10.6 has the book's shape over the full range of strikes, but a lower left edge: at half the futures price its Black volatility is 25.5 points above at-the-money, against about 42 in the book. A likely but unproven reason is that those options are almost worthless, so their volatility depends on how the data provider extends the smile. The notebook has the details.

In Figure 1.1, total volume for 2016 to 2021 is 3.6% below the book's bars. The gap is in the two ICE contracts. Counting trading days differently explains only part of it, and the rest is unexplained; LSEG and the book's ICE source may count volume differently.

**Skipped:** the minute-by-minute version of Figure 3.10 (20 April 2020), at Kenny's request. The notebook keeps a daily version.

## Adding LSEG data

Put the files in any folder and point to it before starting Jupyter. No notebook needs editing.

```
export VBARRELS_LSEG="/path/to/folder"
```

If the variable is not set, the files are looked for in `data/`. Notebooks run this way contain charts and tables made from LSEG data, so treat the saved notebooks like the data itself.

**Curves: `wti_curve.csv`, `brent_curve.csv`, `ho_curve.csv`**

| Column | Format | Meaning |
|---|---|---|
| `date` | `YYYY-MM-DD` | Trading day |
| `delivery` | `YYYY-MM` | Delivery month of the contract, not its continuation number |
| `settle` | number | Settlement price: $/bbl for WTI and Brent, $/gallon for heating oil |

One row per date and delivery month. For each date, include every delivery from the nearest one still trading, with none skipped, because the notebooks number contracts by position. An expiring contract appears up to and including its last trading day.

| File | Contracts | Dates |
|---|---|---|
| `wti_curve.csv` | 1 to 13; 1 to 36 for 23 November 2021 (Figure 2.2) | From January 1990, or as early as available, to now |
| `brent_curve.csv` | 1 to 4 | From January 1993 to now |
| `ho_curve.csv` | 1 to 4 | From mid-2015 to now |

Contract 4 is needed so that the third contract's change on a roll day compares the same delivery month. With `wti_curve.csv` present, it fills gaps in EIA's prices and continues them past April 2024.

**Implied volatilities: `wti_vols.csv`**

| Column | Format | Meaning |
|---|---|---|
| `date` | `YYYY-MM-DD` | Trading day |
| `delivery` | `YYYY-MM` | Delivery month of the futures contract under the option |
| `point` | text | `10P`, `20P`, `25P`, `30P`, `40P`, `0S`, `40C`, `30C`, `25C`, `20C` or `10C` |
| `vol` | decimal | Black implied volatility: `0.35` for 35% |

`10P` is a put with a delta of -0.10 and `10C` a call with a delta of 0.10. `0S` is the zero-delta straddle; use at-the-money volatility if that is what LSEG gives. Leave out points that are not available. Zeros are treated as missing. The option charts need daily values for the nearest 13 expiries, because the longest trades last 240 trading days and are re-hedged every day.

**Implied volatilities by strike: `wti_smile_vols.csv`** (only for Figure 10.6)

| Column | Format | Meaning |
|---|---|---|
| `date` | `YYYY-MM-DD` | Trading day |
| `delivery` | `YYYY-MM` | Delivery month of the futures contract under the option |
| `ratio` | decimal | Strike divided by futures price, from `0.5` to `1.5`. If `1` is left out, point `0S` in `wti_vols.csv` is used for it |
| `vol` | decimal | Black implied volatility: `0.35` for 35% |

Only the third nearby contract is used, from 2015 to now; other rows are ignored. Without this file, Figure 10.6 uses `wti_vols.csv` and covers strikes from 0.85 to 1.15 times the futures price.

**Trading volumes: `oil_volumes.csv`** (only for Figure 1.1)

| Column | Format | Meaning |
|---|---|---|
| `date` | `YYYY-MM-DD` | Trading day |
| `contract` | text | `cme_wti`, `ice_brent`, `ice_wti` or `cme_brent` |
| `volume` | number | The day's volume over all delivery months, in contracts of 1,000 barrels |

If volumes come by delivery month, one row per delivery works too: rows for the same day and contract are added up. The front month alone would be too low.

The book's option results cover 2000 to 2022. Ours will cover only the dates in this file, and each chart title says which dates those are.

## Data sources

| Source | What it gives | Cost | Status |
|---|---|---|---|
| EIA | WTI contracts 1-4 daily, 1983 to 5 April 2024; stocks and storage capacity; world oil demand by year | Free | Used |
| US Department of Energy | Terms of the November 2021 oil loans from the Strategic Petroleum Reserve | Free | Used |
| FRED | CPI, breakevens, interest rates, dollar indices, Canadian dollar, retail gasoline, recessions, OVX from May 2007 | Free | Used |
| CFTC public reporting service | Weekly WTI trader positions, June 2006 to now | Free | Used |
| ICE yearly position files | Weekly Brent trader positions, January 2011 to November 2026 | Free | Used |
| Yahoo Finance | Dollar index, XOP and SPY; front WTI, heating oil and RBOB from 2000; front Brent from July 2007 | Free | Used |
| Databento | All CME futures and options on futures, June 2010 to now | $125 sign-up credit, expires after 6 months | Read its documentation only; cost of our data not known |
| LSEG | Full curves, implied volatilities | Your subscription | Used; saved in `data/` |

No free source was found for the WTI curve beyond contract 4 before June 2010, or for WTI option prices before June 2010.

## LSEG download scripts

These rebuild the LSEG files in `data/`, which are already included. They need LSEG Workspace open and signed in on the same computer, the `lseg-data` package, and an app key in the macOS Keychain under the service name `lseg-app-key`. The key is read when a script runs and is never saved.

| Script | Writes |
|---|---|
| `lseg_futures.py` | `wti_curve.csv` |
| `lseg_curves.py brent` or `ho` | `brent_curve.csv`, `ho_curve.csv` |
| `lseg_vols.py`, then `lseg_vols.py --merge` | `wti_vols.csv` (about 2,000 requests) |
| `lseg_smiles.py`, then `lseg_smiles.py --merge` | `wti_smile_vols.csv` (about 1,450 requests) |
| `lseg_volumes.py` | `oil_volumes.csv` |
| `lseg_straddles.py` | Option prices for `ch09_straddles_lseg.ipynb` |

The LSEG files these scripts write are included in `data/`, and the notebooks show results from them. **LSEG data is licensed: keep this repository private.**
