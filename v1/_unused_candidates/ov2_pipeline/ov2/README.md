# ov2 — 1X2 walk-forward OOF meta-labeling, money-oriented

Rebuild of the v1 pipeline. Three things changed, in order of importance.

## 1. Your 0.15-nat "edge" is almost certainly a leak

Reference points for your log:

| | your run | Pinnacle closing | plausible model |
|---|---|---|---|
| logloss | 0.83–0.89 | 0.98–1.02 | 0.98–1.02 |
| accuracy | 0.56–0.60 | ~0.53 | ~0.53 |
| delta vs market | −0.13 to −0.19 | 0.00 | −0.005 to +0.02 |

Three independent tells:

- **0.83 logloss with 0.58 accuracy is internally inconsistent.** For 3-class football, 0.58 accuracy normally implies ~0.95–0.98 logloss. Yours is ~0.12 too low *for its own hit rate*. That means extreme confidence and extreme correctness on a **subset** of rows — a partial leak, not a uniform edge.
- **Stability across seven folds of very different `n`.** Real edge is unstable and decays as markets sharpen. Structural leakage is stable, because it's a property of the join.
- **Nobody beats the closing line by 15%.** Published models match it.

Run `python -m ov2.cli diagnose` first. Do not tune anything until `delta` is between −0.005 and +0.02.

### What the diagnostics do

Verified on synthetic data with a deliberately injected leak (feature correlated 0.82 with outcome):

| check | result |
|---|---|
| `check_uniqueness` | caught 2,400 injected duplicate `match_stats` rows, aborted |
| `check_target_leak_correlation` | flagged the leaked column at r=0.82 |
| `feature_group_ablation` | localised it in one step: market-only −0.034 → +form −0.348 |
| `label_permutation_test` | **did not catch it** (see below) |

**Honest limitation:** the permutation test does *not* detect self-referential feature leaks. Permuting training labels destroys the alignment the model would need to exploit them, so a permuted model collapses to the prior and looks clean. Measured: injected leak still gave permuted delta +0.05. Use uniqueness → correlation → ablation as the primary tools. Permutation catches a different class (test rows in the training window, full-dataset target encoding, OOF index misalignment).

`strict_integrity=True` (default) aborts on duplicate fixture rows rather than warning. That single assertion is the most valuable line in the package.

## 2. Accuracy → money

The v1 pipeline optimised `multi_logloss` everywhere and bolted EV on afterwards. Loss was symmetric across all fixtures: a 1.15 chalk game you'd never bet weighed exactly as much as a 4.50 longshot where the edge lives.

Changed:

- `early_stopping_metric="growth"` — custom eval on realised mean log bankroll growth under fractional Kelly. Stops where money stops accruing, not where average surprise stops falling.
- `sample_weight_mode="longshot"` — weight ∝ 1/max(market prob), so uncertain three-way games dominate the gradient.
- **Calibration before EV** (`vector` scaling or `isotonic`). Non-optional in practice: uncalibrated GBM probabilities are miscalibrated exactly in the tails, and an EV filter on them manufactures fake edge. A raw 0.22 on a 6.0 shot that's really 0.17 prints "+32% edge" that doesn't exist. `reliability.csv` shows predicted vs realised per bucket — read the tail rows.
- **Bootstrap CI on ROI.** With ~2,000 bets at 5% ROI the 95% CI typically spans −2% to +12%. A pipeline printing "ROI 5.2%" without the interval is lying by omission.
- **Bet-rate red flag.** If >25% of fixtures clear your edge threshold, the probabilities are over-dispersed, not prescient. A sharp book does not misprice one game in four.

## 3. Dixon-Coles instead of pure classification

3-class classification discards the count structure — it collapses 1-0 and 5-0, and treats the draw as an unstructured middle category instead of mass on the diagonal of a score matrix.

`dixon_coles.py` fits per-league attack/defence/home-advantage by weighted MLE with exponential time decay and the low-score `tau` correction, then integrates the score matrix to 1X2. Refit per fold on training data only.

Validated against a known generative process: attack r=0.996, defence r=0.989, home advantage 0.278 recovered vs 0.280 true.

Per-league, not pooled — cross-league attack ratings are meaningless without a promotion/relegation ladder.

## Lineups

`--lineups` joins `fixture_lineups` + `fixture_players` (10M rows): formation, coach tenure, coach change, mean lagged starter rating, XI continuity (Jaccard vs previous XI). Player ratings are lagged per player before aggregation — `fixture_players.rating` is post-match.

**Caveat that matters:** these tables carry no `known_at`. Real XIs drop ~60 min pre-kickoff, but the dataset gives no timestamp proving the historical record reflects what was knowable. Treat any lift as an upper bound until paper-traded forward.

## The thing this package cannot fix

`odds.known_at` is the closing line. You are structurally late by construction. CLV — did the price move toward your bet after you placed it — is the only backtest statistic that predicts forward profit, and it is **not computable from this dataset**, which stores one price per fixture. `ValueEngine.clv()` accepts a second price capture and computes it properly; until you have one, every ROI number here is unfalsifiable.

That is the real ceiling. Not features, not architecture.

## Run order

```bash
pip install lightgbm pandas pyarrow numpy scipy scikit-learn

python -m ov2.cli schema        # rows_per_key MUST be 1.0
python -m ov2.cli diagnose      # do not skip
python -m ov2.cli walkforward
python -m ov2.cli meta
python -m ov2.cli predict
```

Useful flags: `--walk-mode rolling` (removes the train-depth shift between OOF and execution-year probabilities — prefer it), `--early-stopping growth|logloss`, `--weights longshot|bettable|none`, `--calibration vector|isotonic|none`, `--lineups`, `--no-dc`, `--lenient` (warn instead of abort on duplicates).

## Layout

```
config.py       all knobs
utils.py        metrics, Shin de-vig, log-growth, bootstrap CI
ioload.py       loading + integrity assertions
diagnostics.py  leak forensics
features.py     form / Elo / market / lineups
dixon_coles.py  score model
calibration.py  vector scaling, isotonic, reliability tables
validation.py   walk-forward, growth-based early stopping
meta.py         stacking + 2026 execution
value.py        edge, Kelly, backtest with CI, CLV
cli.py          entrypoint
```

## Testing note

Validated on synthetic data with a known generative process. The Dixon-Coles and calibration layers were tested against real `scipy`/`sklearn`. LightGBM was replaced by an sklearn-backed test double (not available in the build environment), so the **data plumbing, leak detection, and metric logic are verified; GBM hyperparameters are not tuned.** Expect to tune `num_leaves`, `min_data_in_leaf`, and `learning_rate` against your own folds.
