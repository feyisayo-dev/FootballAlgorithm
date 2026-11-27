# SPORTY v4

v4 is **v3 plus two edge experiments**. It is a copy of v3 (`python run.py sync v3 v4`),
so everything from v3 works unchanged: same pipeline, same staking ledger, same grader.

The point of v4 is not a better model. v3's evidence says another model cannot help:
once the classifier is given the market's own prices, the best it can do is tie
(the `anchored` variant in `ablation.py` gained 0.0002 on validation and 0.0000
out-of-sample). So v4 asks a different question — **is there any edge at all, and where
does it live?**

---

---

## Shared data layer (new, applies to every version)

`league_data` output and the SportyBet scrape are no longer copied into each version. They
live once, at the root, and every version reads them:

```
sporty_cleaned/
  run.py
  shared/
    sporty_data.py                 the slate + freshness logic (single source of truth)
    leagues_data/                  602 football-data.co.uk CSVs
    live_sportybet_odds.csv        the SportyBet scrape
    live_sportybet_odds.meta.json  scraped_at, slate, expiry, rows
    old_data/                      archived scrapes
  v1/ v2/ v3/ v4/                  code + models + ledger + telemetry stay per version
```

`settings.py` in every version resolves `DATA_DIR` and `LIVE_CSV_PATH` to `shared/` when it
exists (`SPORTY_SHARED_DIR`, `SPORTY_DATA_DIR`, `SPORTY_LIVE_CSV` override), and puts
`shared/` on `sys.path` so `import sporty_data` works from inside a version.

### When the scrape expires

SportyBet publishes a new fixture list at **01:00 in its own time zone, UTC+1** (Nigeria,
no DST). The shared layer therefore dates a scrape by its **slate**:

```
slate = (time in UTC+1 − 1 hour).date()
```

At 00:59 the slate is still yesterday's; at 01:00 it flips. A scrape is reused when

1. its slate equals the current slate, **and**
2. it is younger than `--max-age` minutes (default **120**).

Rule 2 exists because the *fixture list* is stable for a day but the *prices* are not — a
09:00 scrape is the wrong price for an 18:00 kickoff. Pass `--max-age 0` if you want one
scrape per slate regardless of age; pass `--force` to scrape now.

### Commands

```powershell
python run.py data                  refresh only what is stale, then print both artefacts
python run.py data --status         show the shared files, their slate and the expiry
python run.py data --force          re-scrape now
python run.py data --max-age 30     reuse a scrape at most 30 minutes old
python run.py all                   one shared refresh, then process.py for every version
```

`python run.py all` and `python run.py <version> process` go through the same check: the
first version refreshes, every later version reuses. Running `live_Scraper.py` or
`league_data.py` directly is also safe — each checks the shared state before doing work:

* `live_Scraper.py` skips when the scrape is fresh, archives the old file into
  `shared/old_data/`, and never overwrites a good file with an empty scrape.
* `league_data.py` refreshes at most once per 20 hours, and only stamps the folder when
  something actually downloaded, so a network failure does not look "fresh" for a day.

### When the SportyBet scrape fails

The old loader waited for `wait_until="networkidle"`, which **can never happen on that
site**: it polls odds continuously, so the network never goes idle and `page.goto` died with
`Timeout 60000ms exceeded`. That produced the "scrape returned nothing" runs. The loader now:

* navigates with `wait_until="domcontentloaded"` and then waits for the first `.match-league`
  block (45s), with a reload attempt if the list renders late;
* **retries the whole load 3 times** with 5s/10s backoff;
* blocks images, fonts, media and the usual trackers, which is what makes the first render
  arrive in seconds instead of tens of seconds;
* saves a screenshot to `logs/scrape_fail_*.png` when it finally gives up, so the next
  failure is diagnosable;
* leaves the previous shared file untouched and exits 1, so `daily.py` retries later.

```powershell
python run.py v4 run live_Scraper.py --probe     # load the page, report the count, write nothing
python run.py v4 run live_Scraper.py --headful   # same, but with a visible browser (debugging)
python run.py v4 run live_Scraper.py --force     # real scrape now
```

### Things to know

* `run.py sync` no longer copies `leagues_data`, the scrape or `old_data` between versions.
* The per-version `leagues_data/` folders left over from before the change are unused —
  `settings.py` prefers `shared/`. They are a fallback if `shared/` is deleted, and can be
  removed to save ~55 MB per version.
* SportyBet time is hard-coded as UTC+1 with no DST, which is correct for Nigeria. If you
  ever bet a book in a DST zone, change `SLATE_UTC_OFFSET_H` in `shared/sporty_data.py`.
* Everything price-sensitive stays per version: `frontend_data/`, the ledger, the grader
  audit, `team_mapping_cache.json`, `latest_team_elo.json`.

## Runs itself every day (`daily.py`)

The pipeline should not depend on you remembering to run it. `daily.py` is a small watcher
at the repo root: start it once, and it runs the whole thing **once a day, as soon as the
laptop is on and the internet works**.

```powershell
python daily.py --check          # state, internet, and what it would run
python daily.py --dry-run --once # print the commands, run nothing
python daily.py                  # watch forever (the normal mode)
```

How it behaves:

* Waits until `--at` (default **09:00** local = SportyBet time, UTC+1).
* If today's run has not succeeded yet: checks the internet (TCP + DNS), then runs
  `python run.py data` and `python run.py v4 process`.
* No internet → waits `--interval` minutes (default 20) and tries again, up to
  `--max-attempts` (default 4) inside the `--until` window (default 23:00).
* Success is recorded per calendar day in `logs/run_state.json`, so a laptop that was off at
  09:00 and online at 15:00 gets exactly **one** run that day — never two.
* A second copy refuses to start (it binds localhost:47811 as a lock), so double-clicking
  twice or a leftover process cannot double-bet.
* Everything is logged to `logs/daily_YYYY-MM-DD.log`.

### Install it (one double-click)

```
install_startup.bat      -> puts a hidden launcher in your Startup folder
uninstall_startup.bat    -> removes it again
```

`start_daily.cmd` is what gets installed: it launches `daily.py` with `pythonw.exe` so no
console window appears. Change `--version`, `--at` or `--interval` there if you want
different behaviour.

### Prefer Task Scheduler?

If you want it to run even when you are not logged in, register a task instead (this uses
the one-shot mode, which exits after the attempt so Task Scheduler can retry it):

```powershell
$py  = (Get-Command python).Source
$dir = "C:\Users\PC\Downloads\sporty_cleaned_isolated\sporty_cleaned\sporty_cleaned"
$act = New-ScheduledTaskAction -Execute $py -Argument "`"$dir\daily.py`" --once --version v4" -WorkingDirectory $dir
$trg = New-ScheduledTaskTrigger -Daily -At 09:00
$set = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -WakeToRun
Register-ScheduledTask -TaskName "SportyBot daily" -Action $act -Trigger $trg -Settings $set -Force
```

`-StartWhenAvailable` is the important one: it catches a missed 09:00 after the laptop was
off, and the watcher itself handles the internet being down.

### Notes

* The watcher needs the machine to be **awake and logged in**; sleep only delays it (the
  loop wakes up and re-checks).
* It needs `python`/`pythonw` on PATH — the same interpreter you use by hand.
* If you only want the shared data refreshed (no betting), run `python run.py data` and skip
  the pipeline; `daily.py --version v4` always does both.
* Exit codes: `0` = ran or nothing to do, `1` = gave up for today. Task Scheduler and the
  batch files can act on that.

## What was wrong in v3 (fixed here or inherited)

| finding | evidence |
|---|---|
| The calibration layer was destroying the classifier | firing three one-vs-rest logistic regressions on the raw probability with `C=1e-2` cost **0.037 log loss**. Removing it took the classifier from 1.0340 to 0.9959 (market 0.9939). See `ablation.py` |
| The gates selected the model's worst estimates | realised ROI fell as claimed edge rose (+10% at 3.6–8.8% edge, −7% at 22–80%) |
| Staking turned a positive selection negative | xG tier: **+3.38% flat, −4.06% Kelly**. Stake ∝ edge, and edge ∝ model error |
| The classifier's O/U legs are dead | −14.5% ROI on 962 bets, **−1.90% CLV** |
| The market cannot be out-predicted at Pinnacle | `market_logit` (refitting the market) gains 0.0002 log loss — the sharp line is already calibrated |

## What v4 adds

### 1. Closing prices in the data layer (`parquet.py`)
`load_all_csvs` now carries `close_H / close_D / close_A / close_over / close_under`
(Pinnacle closing, with `MaxC`/`AvgC` fallbacks). They are **banned from every feature
set** (`feature_cols`) because they are only knowable at kickoff, and they flow into
`validation._META_COLS` so stage 5 predictions carry them.

Coverage, audited across all 602 CSVs:

| prices | seasons |
|---|---|
| Pinnacle opening (`PSH/PSD/PSA`) | 2012-13 → 2025-26, all 18 files/season |
| Pinnacle closing (`PSCH/PSCD/PSCA`) | 2016-17 → 2025-26, all 18 files/season |
| Pinnacle O/U opening (`PS>2.5`) | **never present** — `BbMx`/`Avg` fallbacks are used |
| 2026-27 season | **no Pinnacle prices at all** |

### 2. `edges.py` — the maths

```
shin_probs(odds)        Shin (1993) de-margining, solves the insider share z by bisection
power_probs(odds)       p_i ∝ (1/o_i)^k, k solved so Σp = 1
dc_matrix(mu_h, mu_a, rho)      Dixon-Coles score matrix, truncated at 12 goals
outcomes(M)             P(home), P(draw), P(away), P(over 2.5) from a score matrix
invert_1x2(p_h, p_a, rho)       solve (mu_h, mu_a) so Dixon-Coles matches a given 1X2
implied_over_many(...)  same inversion for whole cohorts (grid + kNN, 76k matches in ~30s)
estimate_rho(oof)       global Dixon-Coles rho by ML on out-of-fold goal predictions
clv(taken, close)       price_taken / price_close - 1
summarise_clv(values)   n, mean, SE, t, share above zero, 95% CI
pick_prices(df, tier)   (price taken, closing price) for each pick of a telemetry frame
```

De-margining is Shin rather than proportional because proportional normalisation leaves
the favourite-longshot bias in the margin split, which matters once prices are used to
make decisions rather than to score a leaderboard.

### 3. Two new pipeline stages

```
Stage(9,  "clv",     ...)   Route A: CLV of the stage-7 picks vs Pinnacle closing
Stage(10, "implied", ...)   Route B: invert 1X2 -> Dixon-Coles goals, price O/U 2.5
```

Run them with:

```powershell
python run.py v4 pipeline run --stage 9 --force
python run.py v4 pipeline run --stage 10 --force
```

Outputs (in `frontend_data/`): `v4_clv_summary.csv`, `v4_clv_bets.csv`,
`v4_clv_random_control.csv`, `v4_rho_curve.csv`, `v4_implied_ou.csv`,
`v4_implied_ou_backtest.csv`.

---

## Results

### Route A — closing-line value: the first real edge in this repo

Picks are taken at Pinnacle opening and scored against Pinnacle closing. The random
control picks a side at random at the same prices; it is the "no information" baseline.

| tier | bets | CLV | t | random control |
|---|---|---|---|---|
| **xG** | 500 | **+1.24%** ± 0.49 | **+4.96** | −1.77% |
| classifier | 3,667 | −0.14% ± 0.21 | −1.28 | −1.16% |

xG by season: 2023 +1.84%, 2024 +0.15%, 2025 +1.80%.
xG by pick: home +1.75%, away +1.22%, over 2.5 +1.14%.

Against the control, the xG selection is worth about **+3.0pp of CLV**. For fair stakes,
long-run ROI ≈ mean CLV, so this is what the strategy is actually worth — and it is the
same 500 bets that Kelly turned into −4.06%.

The classifier has no CLV, and its over-2.5 legs are −1.90%: that branch is dead.

### Route A — where the edge sits, by price

Flat stakes, all outer-test bets:

**xG tier**

| odds band | bets | hit rate | flat ROI | CLV |
|---|---|---|---|---|
| 1.00–1.30 | 18 | 88.9% | +11.39% | +0.56% |
| **1.30–1.50** | **234** | **74.4%** | **+5.45%** | **+1.22%** |
| **1.50–1.70** | **185** | **65.4%** | **+3.91%** | **+1.35%** |
| 1.70–2.00 | 56 | 53.6% | −4.64% | +0.87% |
| 2.00+ | 7 | 40.0% | −11.20% | too few |

**classifier tier**

| odds band | bets | hit rate | flat ROI | CLV |
|---|---|---|---|---|
| 1.00–1.30 | 106 | 77.4% | −2.54% | +0.76% |
| **1.30–1.50** | **695** | **73.8%** | **+4.52%** | **+0.59%** |
| 1.50–1.70 | 501 | 62.9% | +0.87% | +0.46% |
| 1.70–2.00 | 637 | 51.0% | −5.57% | +0.05% |
| 2.00–2.50 | 1,413 | 41.0% | −7.91% | −0.47% |
| 2.50–3.50 | 315 | 32.1% | −13.01% | −1.83% |

Everything above 1.70 loses money and has zero or negative CLV. The edge is a
short-to-medium price phenomenon: **65–75% hit rates at 1.30–1.70**, not longshots.

### Route B — market-implied goals: negative, closed

Invert the Shin-de-margined 1X2 to `(mu_h, mu_a)` under Dixon-Coles (`rho = −0.04`, fitted
on 43,319 out-of-fold matches) and price O/U 2.5 from that distribution.

* **The inversion is biased**: P(over) implied 0.4876, market 0.5145, actual 0.5164.
  A Dixon-Coles fitted to a 1X2 underprices overs by ~2.7 points.
* **Calibrated honestly** (fitted on seasons ≤ 2022, scored on 2023-25, 20,897 matches),
  log loss is **0.6762 vs the market's own 0.6748** — the inversion adds nothing.
* **Every bet cell loses**: over −3.11% to −0.90% (n ≈ 12k), under −5.03% to −1.82% (n ≈ 8.7k).
* corr(gap, opening→closing move) = **+0.047** — the gap does not even predict line movement.

Conclusion: at Pinnacle, the O/U 2.5 price already contains everything the 1X2 says about
goals. Repricing 2.5 from a 1X2 cannot work. Route B only has a future on markets the book
derives crudely from 1X2 — 3.5/4.5 lines, Asian handicaps, BTTS, correct score — and there
is **no historical data for those** in `leagues_data`. That is a data-collection task:
have the scraper log every SportyBet line it sees, every day, starting now.

---

## Operational reality

* **SportyBet is the live book; Pinnacle is the backtest reference.** The backtest bets at
  Pinnacle opening, which is the hardest line available. The +1.24% CLV says the picks beat
  *that* line. Whether the money is capturable depends on how far SportyBet's prices sit
  below it: the edge is ~3pp, so a per-match shortfall larger than that erases it.
  (SportyBet's 1X2 overround looks tight — 2.0% on a sample line — so this is not hopeless.)
* **No sharp reference for the current season.** The 2026-27 files carry `B365`/`Avg`/`Max`
  but no Pinnacle, so live CLV cannot be measured against Pinnacle unless a sharp price is
  scraped separately.
* **Live `bet.py` never bets the classifier tier.** It computes `clf_prob_*` and gates only
  xG markets; the `clf` bank in the ledger is never used. It does reuse
  `CLF_THRESH["MIN_PROB_DC"]` / `MIN_EDGE_DC` for live xG 1X/X2, so those two values matter.
* **Stage 8 was never run in v3 or v4** — there are no `master_*` models in v4. Live picks
  are still coming from v2's 2023-era models until it is run with `--confirm-production`.
* **v4 stages 9 and 10 need stage 1's feature table** (rebuilt here to include closing
  prices) and stage 4/7 artefacts, which were synced from v3. If you rebuild stage 1, re-run
  9 and 10; stages 2–8 do not depend on the new columns.

## What to do next, in order

1. **Capture test**: per-match `SportyBet / sharp − 1` by market, on fixtures where both are
   known. One number decides whether Route A is executable or theoretical.
2. **Fix sizing**: flat or fractional Kelly on shrunk edges (lower confidence bound), so the
   +3pp CLV reaches the bankroll. This is the highest-value change left in the repo.
3. **Remove the CLF over-2.5 legs** (and decide what the unused `clf` bank is for).
4. **Log every SportyBet line daily** so Route B can be tested on 3.5/handicaps/BTTS later.
5. **Restrict betting to the 1.30–1.70 band** where CLV is positive, until something better
   is measured on the inner validation seasons.

## Running it

```powershell
python run.py data --status                      # shared leagues + scrape, slate and expiry
python run.py data                               # refresh them if stale (one copy for all versions)
python run.py v4 pipeline status                 # stages 1-8 (v3 work) + 9, 10 (v4 work)
python run.py v4 pipeline run --stage 9 --force  # route A
python run.py v4 pipeline run --stage 10 --force # route B
python run.py v4 run ablation.py                 # the classifier ablation (v3 diagnostic)
```

`README.txt` in this folder is the original v3 bundle note (setup, `run.py sync`, Groq key).
Keep it for the setup steps; this file is the v4 record.
