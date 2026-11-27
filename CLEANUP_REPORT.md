# Cleanup report: v1 / v2 / v3

Rule followed: **the betting algorithm was not refactored.** Feature building, model training, the
simulation, the market evaluation / gating loop and the accumulator builder are structurally identical
to your originals (checked function by function on the syntax tree, see "How it was verified").

## Result

| | before | after |
|---|---|---|
| v1 | 132 files, 30.2 MB, 13,062 lines of .py | 56 files, 0.36 MB, ~3,650 active lines + 2,991 lines quarantined |
| v2 | 15 files, 4,020 lines | 15 files, 3,976 lines |
| v3 | 18 files, 5,083 lines | 21 files, 4,727 lines (the old `run.py` copy and `env_loader.py` are gone) |

`pyflakes` is now clean on every active file (it reported 65 warnings on v1 including one file that does not compile, and 13 each on v2 and v3).

---

## 1. Deleted from v1 (dead code)

| File(s) | Why it is dead |
|---|---|
| `calibration, cli, config, diagnostics, dixon_coles, features, ioload, meta, utils, validation, value` (11 files) | Byte-identical copies of `ov2_pipeline/ov2/*.py`, written with relative imports (`from .config import ...`), so they cannot even be imported as top-level scripts. |
| `unified_engine.py` | All 15 of its functions exist in `parquet.py`, which has 26 more. Nothing imports it except the also-deleted `backtest_pq.py`. |
| `train_on_G.py`, `train_on_Eg.py`, `main.py` | Earlier simulators / "V16 Syndicate" engine, superseded by `parquet.py`. Nothing imports them. |
| `test_on_xg.py`, `test_on_1x2.py` | Older live pipelines, superseded by `bet.py`. `test_on_1x2.py` does not even compile (a non-breaking space on line 58). |
| `backtest_pq.py` | Imports the deleted `unified_engine`. |
| `world_cup_parquet.py` | One line: prints 0000 to 9999. |
| `telemetry-dashboard/.next/` | 29.5 MB Next.js build cache. Already in that folder's `.gitignore`; `npm run dev` recreates it. |

Also removed in v2/v3: `parquet_changes.diff` (a diff of an old `parquet.py`).

## 2. Quarantined in `v1/_unused_candidates/` (your call, see questions)

`ov2_pipeline/` (a separate research package) with its `README.md`, the referee/fouls bot
(`fouls_accuracy.py`, `bet_on_fouls.py`, `analyze_fouls.py`), and `sesssion.py` (Playwright login-session saver that
nothing reads). Delete the folder to remove them; move files back to restore.

Kept in v1 and untouched apart from cosmetic fixes: `analyze.py`, `xg_Accuracy.py`, `reder.py`, `names.py`
(they read the telemetry the current pipeline writes) and the `telemetry-dashboard` source.

## 3. Refactors (all three versions)

The same pieces of infrastructure were copy-pasted in 4 to 6 files each. Now there is one copy:

| New module | Replaces |
|---|---|
| `settings.py` | A `from env_loader import load_env_file; load_env_file()` call at the top of 6 files, plus `GROQ_API_KEY = os.getenv(...)` and `LLM_MODEL = "..."` repeated in 6 files, plus path constants (`DATA_DIR`, `PQ_DIR`, `OUTPUT_DIR`, live CSV, team cache, Elo file) defined separately in `parquet.py`, `bet.py`, `mapping.py`, `league_data.py`, `groq_ticket_text.py`. Loads `.env` once (version folder first, then a shared `sporty/.env`); shell variables always win. |
| `llm.py` | **Four** different Groq clients: LangChain `ChatGroq` in `bet.py`, `mapping.py`, `live_Scraper.py`, `parquet.py` (and `grader.py` in v3), raw HTTP in `groq_ticket_text.py`, each with its own retry loop and its own "strip ```json fences, json.loads" code. Now `ask()`, `ask_json()`, `chat()`: retries on 429/5xx (honours `Retry-After`), strips Qwen `<think>` blocks, tolerates fences and chatter around the JSON. |
| `leagues.py` | Two slightly different `LEAGUE_TO_DIV` tables (`live_Scraper.py`, `groq_ticket_text.py`). |

Other cleanups: `process.py` (stray `[cite: N]` paste artefacts, unused variable); `bet.py` (4 unused path
constants, an import-time `mkdir` of an empty folder, 3 unused variables, a duplicate retry helper);
`parquet.py` (unused `train_test_split`/`threading`/`contextmanager` imports, the unused `_step()`,
unused `RUN_TOGGLE_SWEEP`/`SWEEP_SEASONS` in v2/v3, an `... if False else ...` dead branch in `load_all_csvs`);
`validation.py` / `run_pipeline.py` (unused imports and variables); `live_Scraper.py` (stale "# <-- Add this" notes);
`league_data.py` (stale reference to `engine.py`).

## 4. Things that are NOT pure refactors (behaviour changes, please read)

1. **Four leagues now match deterministically.** In `live_Scraper.py` the keys `"belgium Pro League"`,
   `"Portugal Liga Portugal"`, `"Turkiye Super Lig"`, `"Norway Eliteserien"` had capital letters but were compared
   against lower-cased text, so they never matched. I reproduced this on your original file: without an LLM key
   those leagues came out as `OTHER`; with a key they depended on the LLM guessing right. Now they map to
   B1 / P1 / T1 / NOR directly. This can change which matches carry a division code, so it may change which of those
   four leagues get bets.
2. **LLM calls now strip `<think>` blocks and retry on 5xx** everywhere (before, only `groq_ticket_text.py` stripped them;
   the others would fail to parse a reply that began with one, and their `except: pass` hid it). `langchain_groq` is no longer required.
   The HTTP request is the same one `groq_ticket_text.py` already sent, but I could not call the live Groq API from here.
3. **`league_data.py` downloads into `settings.DATA_DIR`**, the same folder the model reads. In your v2 the model read
   `../leagues_data` while the downloader wrote `./leagues_data`.
4. **`run_pipeline.py` changes into its own folder at import** (v2 had no such guard, which is why running it from `sporty/` failed).
5. `bet.py` in v1/v2 now prints a warning when `GROQ_API_KEY` is missing (v3 already did). The launcher no longer
   pre-checks the key; `grader.py` reports it itself.
6. **`bet.py` now saves its per-match deep dive** (all three versions). The records were already being built for every match
   and thrown away. They are now written after the gating loop (so also on days when nothing passes, which is when you most
   want to know why) to `frontend_data/full_acca_analysis/all_matches_deep_dive.json` (strict JSON) and
   `all_matches_summary.csv` (one row per match and market: model probability, edge, and the verdict such as
   `PASSED`, `Odds Exceed Max`, `Probability Below Floor`, `Edge Below Floor`). The gating loop itself is unchanged.
7. Shared `run.py` now lives in `sporty/` (it looks for the sibling `v1/v2/v3` folders, so the copy inside `v3/` could not work).

## 5. Left alone on purpose

* `v1/backup/*.pkl`: kept, as you use them to backtest new versions.
* `bet.py`: the pre-match injury audit (`USE_LLM_PREMATCH_INJURY = False`, about 45 lines) is switched off, not dead.
* FYI: v1 and v2 `bet.py` still use the older truncated 10x10 Poisson grid; only v3 has the normalised one.

## 6. How it was verified

* Every function in `parquet.py` and `bet.py` compared with the original on the syntax tree. Changed: `load_all_csvs`
  (dead branch), `llm_audit`, `build_crosswalk` (a print without placeholders), `enrich_live_data_with_groq`,
  `prep_live_data` (cache path), `run_live_parquet_bot` (a handful of lines: an unused variable, one print, the LLM audit call, and
  the new `save_deep_dive(...)` call; the gating/edge/accumulator code in it is untouched). Added: `save_deep_dive`, `_jsonable`. Every other function is identical (43 to 47 in `parquet.py`, 11 in `bet.py`).
* v3 test suites from earlier (validation maths, staking, web grader, leak/weight-alignment, staged pipeline) pass on the cleaned files.
* New tests (mocked network) for `settings`, `llm`, `leagues`, `mapping`, `live_Scraper` league matching, `groq_ticket_text`
  (build, verify, write, fallback), `league_data` download path, `process`, and the `bet.py` LLM paths, run against v1, v2 and v3.
* `bet.run_live_parquet_bot` run end to end in v1, v2 and v3 with stubbed models and feature builders (real gating, accumulator
  builder, LLM audit via `llm.py`, deep-dive export, and in v3 the staking ledger), including a day where nothing passes.
* Not run: the live scraper (Playwright), football-data.co.uk, Groq, DuckDuckGo, and a full end-to-end `bet.py` with your real models and data.

## 7. Setup

* The `.env` files were **not** copied (each held a real Groq key). Put your key in `sporty/.env` once, or in each version's `.env`
  (see `.env.example`). **That key was in the zip you shared, so rotate it.**
* Dependencies: `requests` (already used), `langchain_community` + `duckduckgo-search` only for the web-search features.

## Still open (defaults applied until you answer)

1. Delete `v1/_unused_candidates/` (ov2 package, fouls bot, session saver)? *Default: kept, quarantined.*
2. Keep `analyze.py`, `xg_Accuracy.py`, `reder.py`, `names.py` in v1? *Default: kept.*
3. Keep the switched-off injury-audit code in `bet.py`? *Default: kept.*
