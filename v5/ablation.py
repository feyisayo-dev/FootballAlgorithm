"""
ablation.py - why is the classifier worse than the market?  (a research tool: it changes nothing live)

For every outer-test season it trains the SAME model several ways, changing ONE thing at a time, and
scores each on the SAME matches against the bookmaker's de-margined probabilities:

  1X2 variants
    market            the bookmaker (reference)
    current           what the pipeline does today (read back from stage 5)
    w_raw             weighted LightGBM, NO calibration step           -> effect of the calibration step
    w_cal_current     weighted LightGBM + today's calibration (sanity check: should match 'current')
    w_vector          weighted LightGBM + proper calibration (scale + class biases on the log-probabilities)
    u_raw             UNweighted LightGBM, no calibration              -> effect of the sample weights
    u_vector          unweighted LightGBM + proper calibration
    market_logit      logistic regression on the log market probabilities only (is the market itself miscalibrated?)
    anchored          LightGBM that starts FROM the market probabilities and may only learn corrections
                      (with zero trees it IS the market, so it can only help or tie)
    pool              log-linear blend of the goal model's probabilities and the market, 2 weights fitted on earlier seasons

  O/U 2.5 variants: market, current, raw weighted, raw unweighted, unweighted + Platt on the logit, anchored, pool

Everything is walk-forward: a season is only ever predicted by a model fitted on earlier seasons.
Differences are reported as paired log-loss gaps to the market with standard errors.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, logit, softmax
from sklearn.linear_model import LogisticRegression

from validation import joint_indep_poisson, market_probs, outcome_probs, valid_odds_mask

EPS = 1e-9
VAL_FRAC = 0.15


# ──────────────────────────────────────────────────────────────────────────── #
# small numerical helpers
# ──────────────────────────────────────────────────────────────────────────── #

def _clip_norm(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def per_match_ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(_clip_norm(p)[np.arange(len(y)), y])


def per_match_ll_bin(p_over: np.ndarray, over: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p_over, float), EPS, 1 - EPS)
    return -np.where(over == 1, np.log(p), np.log(1 - p))


def current_calibration(val_p: np.ndarray, y_val: np.ndarray, test_p: np.ndarray) -> np.ndarray:
    """The OLD (pre-fix) calibration layer, kept only to measure what it cost.

    Three one-vs-rest logistic regressions on the raw probability with C=1e-2, renormalised.
    The pipeline no longer does this: parquet.fit_vector_scaling_1x2 replaced it. `current`
    (read back from stage 5) is therefore the NEW layer; `w_cal_current` is the old one.
    """
    cal = np.zeros_like(test_p)
    for c in range(3):
        lr = LogisticRegression(C=1e-2, solver="lbfgs").fit(val_p[:, c].reshape(-1, 1), (y_val == c).astype(int))
        cal[:, c] = lr.predict_proba(test_p[:, c].reshape(-1, 1))[:, 1]
    return cal / cal.sum(axis=1, keepdims=True)


def fit_vector_scaling(logp_val: np.ndarray, y_val: np.ndarray):
    """Calibrate on the LOG-probabilities: p' = softmax(a * log p + b), one scale a, class biases b (b0 = 0)."""
    n = len(y_val)

    def nll(w):
        z = w[0] * logp_val + np.array([0.0, w[1], w[2]])
        return -log_softmax(z, axis=1)[np.arange(n), y_val].mean() + 1e-4 * (w[1] ** 2 + w[2] ** 2)

    w = minimize(nll, x0=[1.0, 0.0, 0.0], method="L-BFGS-B").x
    return lambda logp: softmax(w[0] * logp + np.array([0.0, w[1], w[2]]), axis=1)


def fit_platt(logit_val: np.ndarray, y_val: np.ndarray):
    lr = LogisticRegression(C=1e4, solver="lbfgs").fit(logit_val.reshape(-1, 1), y_val)
    return lambda z: lr.predict_proba(np.asarray(z).reshape(-1, 1))[:, 1]


def fit_pool(log_a: np.ndarray, log_b: np.ndarray, y: np.ndarray):
    """Log-linear pool  p ~ exp(w_a * log a + w_b * log b)  for 3-way outcomes. Returns (apply_fn, (w_a, w_b))."""
    n = len(y)

    def nll(w):
        return -log_softmax(w[0] * log_a + w[1] * log_b, axis=1)[np.arange(n), y].mean()

    w = minimize(nll, x0=[0.0, 1.0], method="L-BFGS-B", bounds=[(-1, 3), (-1, 3)]).x
    return (lambda la, lb: softmax(w[0] * la + w[1] * lb, axis=1)), (float(w[0]), float(w[1]))


def fit_pool_bin(z_a: np.ndarray, z_b: np.ndarray, over: np.ndarray):
    def nll(w):
        p = np.clip(expit(w[0] * z_a + w[1] * z_b), EPS, 1 - EPS)
        return -np.where(over == 1, np.log(p), np.log(1 - p)).mean()

    w = minimize(nll, x0=[0.0, 1.0], method="L-BFGS-B", bounds=[(-1, 3), (-1, 3)]).x
    return (lambda za, zb: expit(w[0] * za + w[1] * zb)), (float(w[0]), float(w[1]))


def poisson_probs(mu_h: np.ndarray, mu_a: np.ndarray) -> np.ndarray:
    """Independent-Poisson [P(home), P(draw), P(away), P(over 2.5)] for each row."""
    out = np.zeros((len(mu_h), 4))
    for i, (h, a) in enumerate(zip(mu_h, mu_a)):
        out[i] = outcome_probs(joint_indep_poisson(float(h), float(a)))
    return out


# ──────────────────────────────────────────────────────────────────────────── #
# LightGBM wrappers
# ──────────────────────────────────────────────────────────────────────────── #

def _lgb():
    import lightgbm as lgb
    return lgb


def _threads(params: dict) -> dict:
    import os
    n = os.environ.get("LGB_NUM_THREADS")
    return {**params, "num_threads": max(1, int(n))} if n else params


def _init(arr):
    """init_score in the shape this LightGBM version wants (2-D from v4, flat class-major before)."""
    if arr is None:
        return None
    return arr if int(_lgb().__version__.split(".")[0]) >= 4 else arr.reshape(-1, order="F")


PARAMS_PLAIN_3 = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "learning_rate": 0.05,
                  "num_leaves": 48, "min_data_in_leaf": 150, "feature_fraction": 0.7, "verbosity": -1, "seed": 42}
PARAMS_ANCHOR_3 = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "learning_rate": 0.02,
                   "num_leaves": 15, "min_data_in_leaf": 300, "feature_fraction": 0.5, "lambda_l2": 10.0,
                   "verbosity": -1, "seed": 42}
PARAMS_PLAIN_2 = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05, "num_leaves": 31,
                  "min_data_in_leaf": 100, "feature_fraction": 0.7, "verbosity": -1, "seed": 42}
PARAMS_ANCHOR_2 = {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.02, "num_leaves": 15,
                   "min_data_in_leaf": 300, "feature_fraction": 0.5, "lambda_l2": 10.0, "verbosity": -1, "seed": 42}


def fit_booster(params, X_tr, y_tr, X_val, y_val, w_tr=None, w_val=None, init_tr=None, init_val=None,
                rounds=2000, early_stop=100):
    lgb = _lgb()
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_tr, init_score=_init(init_tr))
    dval = lgb.Dataset(X_val, label=y_val, weight=w_val, init_score=_init(init_val), reference=dtrain)
    return lgb.train(_threads(params), dtrain, num_boost_round=rounds, valid_sets=[dval],
                     callbacks=[lgb.early_stopping(early_stop, verbose=False), lgb.log_evaluation(0)])


def raw_scores(booster, X, init=None, iterations=None) -> np.ndarray:
    iters = booster.best_iteration if iterations is None else iterations
    raw = booster.predict(X, raw_score=True, num_iteration=iters if iters else None) if iters != 0 else 0.0
    return raw + (init if init is not None else 0.0)


# ──────────────────────────────────────────────────────────────────────────── #
# one season: all variants
# ──────────────────────────────────────────────────────────────────────────── #

def _market_arrays(df: pd.DataFrame):
    p1x2, p_over = market_probs(df)
    return p1x2, p_over


def fit_predict_fold(train: pd.DataFrame, test: pd.DataFrame, feats: list, pool_hist: pd.DataFrame,
                     test_mu: np.ndarray, rounds: int, early_stop: int, log=print):
    """Returns ({variant: P(n,3)}, {variant: p_over(n,)}, info dict)."""
    train = train.sort_values(["date", "match_id"], kind="mergesort")
    cut = int(len(train) * (1.0 - VAL_FRAC))
    tr, va = train.iloc[:cut], train.iloc[cut:]
    X_tr, X_va, X_te = tr[feats], va[feats], test[feats]
    y_tr, y_va = tr["y"].to_numpy(int), va["y"].to_numpy(int)
    o_tr, o_va = tr["y_ou"].to_numpy(int), va["y_ou"].to_numpy(int)

    m_tr, mo_tr = _market_arrays(tr)
    m_va, mo_va = _market_arrays(va)
    m_te, mo_te = _market_arrays(test)
    w_tr = 1.0 / np.clip(m_tr.max(axis=1), 0.2, 1.0)           # the pipeline's current 1X2 sample weights
    w_va = 1.0 / np.clip(m_va.max(axis=1), 0.2, 1.0)
    wo_tr, wo_va = 1.0 / np.clip(mo_tr, 0.2, 1.0), 1.0 / np.clip(mo_va, 0.2, 1.0)   # ... and the O/U ones
    P, PO, info = {}, {}, {}

    # ---- weighted booster (today's training) and unweighted booster ----
    t0 = time.time()
    bw = fit_booster(PARAMS_PLAIN_3, X_tr, y_tr, X_va, y_va, w_tr, w_va, rounds=rounds, early_stop=early_stop)
    bu = fit_booster(PARAMS_PLAIN_3, X_tr, y_tr, X_va, y_va, rounds=rounds, early_stop=early_stop)
    info["iters_weighted"], info["iters_unweighted"] = bw.best_iteration, bu.best_iteration
    for tag, b in (("w", bw), ("u", bu)):
        p_va, p_te = softmax(raw_scores(b, X_va), axis=1), softmax(raw_scores(b, X_te), axis=1)
        P[f"{tag}_raw"] = p_te
        P[f"{tag}_vector"] = fit_vector_scaling(np.log(_clip_norm(p_va)), y_va)(np.log(_clip_norm(p_te)))
        if tag == "w":
            P["w_cal_current"] = current_calibration(p_va, y_va, p_te)
    log(f"      weighted/unweighted boosters done ({time.time() - t0:.0f}s; best iterations "
        f"{bw.best_iteration}/{bu.best_iteration})")

    # ---- market-only logistic (is the market itself miscalibrated?) ----
    lm = LogisticRegression(C=1e3, max_iter=2000).fit(np.log(_clip_norm(m_tr)), y_tr)
    P["market_logit"] = lm.predict_proba(np.log(_clip_norm(m_te)))

    # ---- anchored: start from the market, learn only corrections ----
    t0 = time.time()
    init_tr, init_va, init_te = np.log(_clip_norm(m_tr)), np.log(_clip_norm(m_va)), np.log(_clip_norm(m_te))
    ba = fit_booster(PARAMS_ANCHOR_3, X_tr, y_tr, X_va, y_va, init_tr=init_tr, init_val=init_va,
                     rounds=max(rounds, 600), early_stop=early_stop)
    ll_best = per_match_ll(softmax(raw_scores(ba, X_va, init_va), axis=1), y_va).mean()
    ll_zero = per_match_ll(softmax(init_va, axis=1), y_va).mean()
    iters_a = ba.best_iteration if ll_best < ll_zero else 0           # zero trees = exactly the market
    P["anchored"] = softmax(raw_scores(ba, X_te, init_te, iterations=iters_a), axis=1)
    info["iters_anchored"] = iters_a
    log(f"      anchored booster done ({time.time() - t0:.0f}s; trees kept {iters_a}; "
        f"validation log loss {ll_best:.4f} vs market-only {ll_zero:.4f})")

    # ---- pool: goal model x market, 2 weights fitted on earlier seasons ----
    pool_fn, w = fit_pool(np.log(_clip_norm(pool_hist[["pP_H", "pP_D", "pP_A"]].to_numpy())),
                          np.log(_clip_norm(pool_hist[["mH", "mD", "mA"]].to_numpy())), pool_hist["y"].to_numpy(int))
    pt = poisson_probs(test_mu[:, 0], test_mu[:, 1])
    P["pool"] = pool_fn(np.log(_clip_norm(pt[:, :3])), np.log(_clip_norm(m_te)))
    info["pool_w_goal"], info["pool_w_market"] = w

    # ---- O/U 2.5 ----
    bwo = fit_booster(PARAMS_PLAIN_2, X_tr, o_tr, X_va, o_va, wo_tr, wo_va, rounds=rounds, early_stop=early_stop)
    buo = fit_booster(PARAMS_PLAIN_2, X_tr, o_tr, X_va, o_va, rounds=rounds, early_stop=early_stop)
    info["iters_ou_weighted"], info["iters_ou_unweighted"] = bwo.best_iteration, buo.best_iteration
    PO["ou_w_raw"] = expit(raw_scores(bwo, X_te))
    PO["ou_u_raw"] = expit(raw_scores(buo, X_te))
    platt = fit_platt(raw_scores(buo, X_va), o_va)
    PO["ou_u_platt"] = platt(raw_scores(buo, X_te))
    ia_tr, ia_va, ia_te = logit(np.clip(mo_tr, EPS, 1 - EPS)), logit(np.clip(mo_va, EPS, 1 - EPS)), logit(np.clip(mo_te, EPS, 1 - EPS))
    bao = fit_booster(PARAMS_ANCHOR_2, X_tr, o_tr, X_va, o_va, init_tr=ia_tr, init_val=ia_va, rounds=max(rounds, 600), early_stop=early_stop)
    ll_b = per_match_ll_bin(expit(raw_scores(bao, X_va, ia_va)), o_va).mean()
    ll_0 = per_match_ll_bin(expit(ia_va), o_va).mean()
    iters_ao = bao.best_iteration if ll_b < ll_0 else 0
    PO["ou_anchored"] = expit(raw_scores(bao, X_te, ia_te, iterations=iters_ao))
    info["iters_ou_anchored"] = iters_ao
    pool_o, wo = fit_pool_bin(logit(np.clip(pool_hist["pP_O"].to_numpy(), EPS, 1 - EPS)),
                              logit(np.clip(pool_hist["mO"].to_numpy(), EPS, 1 - EPS)), pool_hist["y_ou"].to_numpy(int))
    PO["ou_pool"] = pool_o(logit(np.clip(pt[:, 3], EPS, 1 - EPS)), ia_te)
    info["ou_pool_w_goal"], info["ou_pool_w_market"] = wo
    return P, PO, info


# ──────────────────────────────────────────────────────────────────────────── #
# driver
# ──────────────────────────────────────────────────────────────────────────── #

def _pool_history(featured_valid: pd.DataFrame, oof: pd.DataFrame, fold: int, back: int = 3) -> pd.DataFrame:
    """Out-of-fold goal-model probabilities + market probabilities for the `back` seasons before `fold`."""
    h = oof[(oof["season"] >= fold - back) & (oof["season"] < fold)][["match_id", "mu_h", "mu_a"]]
    h = h.merge(featured_valid[["match_id", "odds_H", "odds_D", "odds_A", "ou_over", "ou_under", "y", "y_ou"]], on="match_id")
    pp = poisson_probs(h["mu_h"].to_numpy(), h["mu_a"].to_numpy())
    m1, mo = market_probs(h)
    return pd.DataFrame({"pP_H": pp[:, 0], "pP_D": pp[:, 1], "pP_A": pp[:, 2], "pP_O": pp[:, 3],
                         "mH": m1[:, 0], "mD": m1[:, 1], "mA": m1[:, 2], "mO": mo,
                         "y": h["y"].to_numpy(int), "y_ou": h["y_ou"].to_numpy(int)})


def _summarise(name_to_ll: dict, ref_ll: np.ndarray, folds: np.ndarray, extra: dict) -> pd.DataFrame:
    rows = []
    for name, ll in name_to_ll.items():
        d = ll - ref_ll
        row = {"variant": name, "n": len(ll), "log_loss": float(ll.mean()), "gap_vs_market": float(d.mean()),
               "se": float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")}
        for f in sorted(set(folds)):
            row[f"gap_{int(f)}"] = float(d[folds == f].mean())
        row.update(extra.get(name, {}))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def run_classifier_ablation(featured: pd.DataFrame, features_1x2: list, preds_outer: pd.DataFrame, oof: pd.DataFrame,
                            seasons: list, out_dir: str, rounds: int = 2000, early_stop: int = 100):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = featured[valid_odds_mask(featured) & featured["played"].astype(bool)].copy()
    df["y"] = df["y"].astype(int)

    P_all, PO_all, meta, infos = {}, {}, [], []
    for f in seasons:
        pf = preds_outer[preds_outer["fold"] == f].reset_index(drop=True)
        if pf.empty:
            print(f"  fold {f}: no stage-5 predictions, skipped")
            continue
        train = df[df["season"] < f]
        test = df.set_index("match_id").loc[pf["match_id"]].reset_index()
        print(f"  fold {f}: train={len(train):,}  test={len(test):,}", flush=True)
        hist = _pool_history(df, oof, f)
        P, PO, info = fit_predict_fold(train, test, features_1x2, hist, pf[["pred_gh", "pred_ga"]].to_numpy(float),
                                       rounds, early_stop, log=lambda s: print(s, flush=True))
        P["current"] = pf[["prob_H", "prob_D", "prob_A"]].to_numpy(float)
        PO["ou_current"] = pf["prob_over25"].to_numpy(float)
        m1, mo = market_probs(test)
        P["market"], PO["ou_market"] = m1, mo
        for k, v in P.items():
            P_all.setdefault(k, []).append(v)
        for k, v in PO.items():
            PO_all.setdefault(k, []).append(v)
        meta.append(pd.DataFrame({"fold": f, "y": test["y"].to_numpy(int), "over": test["y_ou"].to_numpy(int)}))
        infos.append({"fold": f, **info})

    if not meta:
        print("nothing to evaluate (no outer predictions) - run stage 5 first")
        return None
    meta = pd.concat(meta, ignore_index=True)
    y, over, folds = meta["y"].to_numpy(int), meta["over"].to_numpy(int), meta["fold"].to_numpy(int)
    P_all = {k: np.vstack(v) for k, v in P_all.items()}
    PO_all = {k: np.concatenate(v) for k, v in PO_all.items()}

    ll = {k: per_match_ll(v, y) for k, v in P_all.items()}
    extra = {k: {"accuracy": float((v.argmax(axis=1) == y).mean()),
                 "brier": float(((_clip_norm(v) - np.eye(3)[y]) ** 2).sum(axis=1).mean())} for k, v in P_all.items()}
    s1 = _summarise(ll, ll["market"], folds, extra)
    llo = {k: per_match_ll_bin(v, over) for k, v in PO_all.items()}
    s2 = _summarise(llo, llo["ou_market"], folds, {})
    info_df = pd.DataFrame(infos)
    s1.to_csv(out / "clf_ablation_1x2.csv", index=False)
    s2.to_csv(out / "clf_ablation_ou.csv", index=False)
    info_df.to_csv(out / "clf_ablation_info.csv", index=False)
    _print_report(s1, s2, info_df)
    return s1, s2, info_df


def _fmt(table: pd.DataFrame, folds: list) -> str:
    lines = [f"  {'variant':<16}{'n':>7}{'log_loss':>10}{'gap vs mkt':>12}{'95% hi':>8}" + "".join(f"{'gap ' + str(f):>10}" for f in folds)]
    for _, r in table.iterrows():
        lines.append(f"  {r['variant']:<16}{int(r['n']):>7}{r['log_loss']:>10.4f}{r['gap_vs_market']:>+12.4f}{1.96 * r['se']:>8.4f}"
                     + "".join(f"{r[f'gap_{f}']:>+10.4f}" for f in folds))
    return "\n".join(lines)


def _print_report(s1: pd.DataFrame, s2: pd.DataFrame, info: pd.DataFrame):
    folds = [int(c.split("_")[1]) for c in s1.columns if c.startswith("gap_") and c != "gap_vs_market"]
    line = "=" * 104
    print(f"\n{line}\n1X2 - classifier ablation (log loss; gap = variant minus market, negative = better than the market)\n{line}")
    print(_fmt(s1, folds))
    g = s1.set_index("variant")["log_loss"]
    print(f"\n  what each change is worth (log loss; negative = it helps):")
    print(f"    removing today's calibration step (weighted):   {g['w_raw'] - g['w_cal_current']:+.4f}")
    print(f"    proper calibration instead (weighted):          {g['w_vector'] - g['w_cal_current']:+.4f}")
    print(f"    removing the sample weights (no calibration):   {g['u_raw'] - g['w_raw']:+.4f}")
    print(f"    sanity: 'current' vs re-trained w_cal_current:  {g['w_cal_current'] - g['current']:+.4f}  (should be about 0)")
    best = s1[s1["variant"] != "market"].iloc[0]
    ci = 1.96 * best["se"]
    verdict = ("BEATS the market" if best["gap_vs_market"] + ci < 0 else
               "is worse than the market" if best["gap_vs_market"] - ci > 0 else "is statistically tied with the market")
    print(f"\n  best variant: {best['variant']}  gap {best['gap_vs_market']:+.4f} +/- {ci:.4f} (95%)  -> {verdict}")
    print(f"  trees kept (weighted / unweighted / anchored) per fold:")
    for _, r in info.iterrows():
        print(f"    {int(r['fold'])}: {int(r['iters_weighted'])} / {int(r['iters_unweighted'])} / {int(r['iters_anchored'])}"
              f"   pool weights: goal model {r['pool_w_goal']:+.2f}, market {r['pool_w_market']:+.2f}")
    print("  (anchored with 0 trees = it found nothing beyond the market; pool goal-model weight near 0 = same)")
    print(f"\n{line}\nO/U 2.5 - same idea\n{line}")
    print(_fmt(s2, folds))
    bo = s2[s2["variant"] != "ou_market"].iloc[0]
    print(f"\n  best O/U variant: {bo['variant']}  gap {bo['gap_vs_market']:+.4f} +/- {1.96 * bo['se']:.4f} (95%)")
    print(f"{line}\n")


# ──────────────────────────────────────────────────────────────────────────── #
# CLI
# ──────────────────────────────────────────────────────────────────────────── #

def main(argv=None):
    """Reads the artefacts stages 1-5 already wrote; trains nothing that lives on."""
    import argparse
    import json as _json

    ap = argparse.ArgumentParser(
        prog="ablation.py",
        description="Why is the classifier worse than the market? One change at a time, walk-forward.")
    ap.add_argument("--rounds", type=int, default=2000, help="max boosting rounds (default 2000)")
    ap.add_argument("--early-stop", type=int, default=100, help="early-stopping patience (default 100)")
    ap.add_argument("--seasons", type=int, nargs="+", default=None,
                    help="outer folds to test (default: every OUTER_TEST_SEASON with stage-5 predictions)")
    ap.add_argument("--out-dir", default=None, help="where to write the CSVs (default frontend_data/ablation)")
    args = ap.parse_args(argv)

    import joblib
    from parquet import OUTER_TEST_SEASONS

    root = Path(__file__).resolve().parent
    state, fd = root / "pipeline_state", root / "frontend_data"
    inputs = {
        "stage 1 (features)": state / "featured.joblib",
        "stage 3 (feature lists)": state / "feature_lists.json",
        "stage 4 (oof goals)": state / "oof_goal_predictions.parquet",
        "stage 5 (outer predictions)": fd / "eval_predictions_outer.parquet",
    }
    missing = [f"{k}: {v}" for k, v in inputs.items() if not v.exists()]
    if missing:
        raise SystemExit("missing inputs - run the pipeline first:\n  " + "\n  ".join(missing))

    print("loading stage 1-5 artefacts (nothing is retrained or overwritten in the pipeline) ...", flush=True)
    featured = joblib.load(state / "featured.joblib")
    features_1x2 = _json.loads((state / "feature_lists.json").read_text())["1x2"]
    preds_outer = pd.read_parquet(fd / "eval_predictions_outer.parquet")
    oof = pd.read_parquet(state / "oof_goal_predictions.parquet")

    have = set(preds_outer["fold"].astype(int).unique())
    seasons = args.seasons or [int(s) for s in OUTER_TEST_SEASONS if int(s) in have]
    skipped = [int(s) for s in (args.seasons or OUTER_TEST_SEASONS) if int(s) not in have]
    if not seasons:
        raise SystemExit(f"no outer folds to test (stage 5 covers {sorted(have)}; OUTER_TEST_SEASONS={OUTER_TEST_SEASONS})")
    if skipped:
        print(f"note: no stage-5 predictions for {skipped}, skipped")

    print(f"features_1x2={len(features_1x2)}  folds={seasons}  rounds={args.rounds}  "
          f"train rows per fold ~{len(featured):,}", flush=True)
    out_dir = Path(args.out_dir) if args.out_dir else fd / "ablation"

    t0 = time.time()
    res = run_classifier_ablation(featured, features_1x2, preds_outer, oof, seasons, str(out_dir),
                                  rounds=args.rounds, early_stop=args.early_stop)
    if res is None:
        raise SystemExit("nothing was evaluated")
    print(f"wrote {out_dir / 'clf_ablation_1x2.csv'}, clf_ablation_ou.csv, clf_ablation_info.csv "
          f"({time.time() - t0:.0f}s total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())