"""
staking.py — ONE source of truth for stake sizing.

Used by:
  parquet.py  (backtest)   -> dynamic_adjust(), league_trust(), constants
  bet.py      (live)       -> Ledger.plan_and_record()
  grader.py   (live)       -> Ledger.settle()

Why this exists
  Stake = Kelly fraction x CURRENT bankroll.  A loss therefore shrinks tomorrow's stakes
  automatically; the model still picks the same bets (picks depend on probability vs odds,
  not on yesterday's result).  On top of that the "pain penalty" looks at the last 25 settled
  bets of each tier and, if ROI is bad, halves the Kelly multiplier AND raises the minimum edge
  (so a few marginal picks get dropped).

CLI
  python staking.py init --bankroll 50000 [--tiers xg clf] [--min-bet 20] [--currency NGN]
  python staking.py show
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ──────────────────────────────────────────────────────────────────────────── #
# Constants (values identical to the backtest in parquet.py)
# ──────────────────────────────────────────────────────────────────────────── #
BANKROLL_START = 5000.0
MIN_BET = 20.0
KELLY_FRACTION = 0.10
MAX_BET_FRAC = 0.05

HISTORY_WINDOW = 25           # settled bets that define "recent performance"
PAIN_ROI = -0.15              # recent ROI below this  -> pain mode
HOT_ROI = 0.10                # recent ROI above this  -> hot mode
PAIN_KELLY_MULT = 0.5
PAIN_EDGE_BUMP = 0.02
HOT_KELLY_MULT = 1.25
# True  = exactly what the validated backtest does (stake x1.25 after a hot streak).
# False = never stake above the base fraction. Flip it, then re-run stage 7 to see the effect.
ALLOW_BOOST = True
LEAGUE_TRUST_MIN_STAKED = 200.0

# Live-only safety (NOT in the backtest, which settles every match instantly):
# all of a day's stakes are sized from the same bankroll, so cap total open exposure.
MAX_OPEN_EXPOSURE_FRAC = 0.25   # None disables


# ──────────────────────────────────────────────────────────────────────────── #
# Pure functions (used by backtest AND live)
# ──────────────────────────────────────────────────────────────────────────── #

def adjust_state(bet_history: list, allow_boost: Optional[bool] = None) -> dict:
    """Recent-performance state from the last HISTORY_WINDOW settled bets."""
    allow_boost = ALLOW_BOOST if allow_boost is None else allow_boost
    state = {"mode": "NORMAL", "kelly_mult": 1.0, "edge_bump": 0.0, "recent_roi": None, "n_recent": 0}
    if len(bet_history) >= HISTORY_WINDOW:
        recent = bet_history[-HISTORY_WINDOW:]
        staked = sum(b["stake"] for b in recent)
        roi = sum(b["pnl"] for b in recent) / staked if staked > 0 else 0.0
        state.update(recent_roi=roi, n_recent=len(recent))
        if roi < PAIN_ROI:
            state.update(mode="PAIN", kelly_mult=PAIN_KELLY_MULT, edge_bump=PAIN_EDGE_BUMP)
        elif roi > HOT_ROI and allow_boost:
            state.update(mode="HOT", kelly_mult=HOT_KELLY_MULT)
    return state


def dynamic_adjust(kelly_base: float, edge_bases: dict, bet_history: list,
                   allow_boost: Optional[bool] = None):
    """Drop-in replacement for the old parquet._dynamic_adjust (same inputs/outputs)."""
    st = adjust_state(bet_history, allow_boost)
    return kelly_base * st["kelly_mult"], {k: v + st["edge_bump"] for k, v in edge_bases.items()}


def league_trust(league_memory: dict, div: str) -> float:
    m = league_memory.setdefault(div, {"staked": 0.0, "pnl": 0.0})
    if m["staked"] >= LEAGUE_TRUST_MIN_STAKED:
        return max(0.1, min(1.5, 1.0 + (m["pnl"] / m["staked"])))
    return 1.0


def kelly_stake(bank: float, prob: float, odds: float, kelly_mult: float,
                max_bet_frac: float = MAX_BET_FRAC, min_bet: float = MIN_BET,
                cap_to_bank: bool = False, round_to: float = 0.0) -> float:
    """Stake for one single bet. cap_to_bank=False reproduces the backtest formula exactly."""
    b = odds - 1.0
    if b <= 0:
        return 0.0
    k = (prob * b - (1.0 - prob)) / b
    if k <= 0:
        return 0.0
    stake = bank * min(k * kelly_mult, max_bet_frac)
    if round_to and round_to > 0:
        stake = math.floor(stake / round_to) * round_to
    stake = max(stake, min_bet)
    if cap_to_bank:
        if bank < min_bet:
            return 0.0
        stake = min(stake, bank)
    return float(stake)


# ──────────────────────────────────────────────────────────────────────────── #
# Ledger
# ──────────────────────────────────────────────────────────────────────────── #

def _default_path() -> str:
    from settings import OUTPUT_DIR
    return str(Path(OUTPUT_DIR) / "live_bankroll_state.json")


def _new_bank(amount: float) -> dict:
    return {"bankroll": float(amount), "start": float(amount), "peak": float(amount),
            "history": [], "league_memory": {}, "n_settled": 0}


def _ticket_id(run_date: str, tier: str, match: str, pick: str) -> str:
    return hashlib.sha1(f"{run_date}|{tier}|{match}|{pick}".encode()).hexdigest()[:12]


class Ledger:
    """JSON ledger. Bank only changes when bets are SETTLED (not when they are placed)."""

    def __init__(self, path: str, state: dict):
        self.path, self.state = str(path), state

    # ---- persistence -------------------------------------------------------
    @classmethod
    def init(cls, path: str, bankroll: float, tiers=("xg", "clf"), min_bet: float = MIN_BET,
             currency: str = "NGN", round_to: float = 1.0, overwrite: bool = False) -> "Ledger":
        if Path(path).exists() and not overwrite:
            raise FileExistsError(f"{path} already exists (use --overwrite to reset; this erases history).")
        per_tier = bankroll / len(tiers)
        state = {
            "version": 1,
            "created": datetime.now().isoformat(timespec="seconds"),
            "config": {"kelly_fraction": KELLY_FRACTION, "max_bet_frac": MAX_BET_FRAC, "min_bet": min_bet,
                       "round_to": round_to, "currency": currency,
                       "max_open_exposure_frac": MAX_OPEN_EXPOSURE_FRAC},
            "banks": {t.lower(): _new_bank(per_tier) for t in tiers},
            "pending": [],
            "settled_log": [],
        }
        led = cls(path, state)
        led.save()
        return led

    @classmethod
    def load(cls, path: str) -> "Ledger":
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(
                f"Ledger not found: {p}\n   Create it once with:  python run.py v3 staking init --bankroll <amount> --min-bet <min>\n"
                f"   (or, inside the version folder:  python staking.py init --bankroll <amount>)")
        return cls(path, json.loads(p.read_text(encoding="utf-8")))

    def save(self):
        """Atomic write + one-step backup, so a crash can never leave a half-written ledger."""
        p = Path(self.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            shutil.copy2(p, p.with_suffix(p.suffix + ".bak"))
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(self.state, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, p)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    # ---- helpers -----------------------------------------------------------
    @property
    def cfg(self) -> dict:
        return self.state["config"]

    def bank(self, tier: str) -> dict:
        t = tier.lower()
        if t not in self.state["banks"]:
            # unknown tier: start it with the average existing bank
            banks = self.state["banks"].values()
            self.state["banks"][t] = _new_bank(sum(b["start"] for b in banks) / max(len(banks), 1))
        return self.state["banks"][t]

    def open_stake(self, tier: str) -> float:
        return sum(p["stake"] for p in self.state["pending"] if p["tier"].lower() == tier.lower())

    # ---- placing (bet.py) --------------------------------------------------
    def plan_and_record(self, candidates: List[dict], run_date: str) -> Tuple[List[dict], List[dict]]:
        """candidates: dicts with Match, League, Pick, Tier, Odds, Prob, Edge and (optionally)
        Min_Edge, Home, Away, Date. One bet per match per tier (highest edge wins).
        Returns (placed, skipped). Stakes are NOT deducted until the grader settles them."""
        cfg = self.cfg
        placed, skipped = [], []
        existing = {p["id"] for p in self.state["pending"]}

        def score(c):   # v5: rank by edge t-statistic when the SE is known, else by raw edge
            return c["Edge"] / c["Edge_SE"] if c.get("Edge_SE") else c["Edge"]

        by_key: Dict[Tuple[str, str], dict] = {}
        for c in candidates:
            key = (c["Tier"].lower(), c["Match"])
            if key not in by_key or score(c) > score(by_key[key]):
                by_key[key] = c

        for tier in sorted({k[0] for k in by_key}):
            bank = self.bank(tier)
            st = adjust_state(bank["history"])
            tier_new: List[dict] = []
            for (t, _), c in sorted(by_key.items(), key=lambda kv: -score(kv[1])):
                if t != tier:
                    continue
                reason = None
                min_edge = c.get("Min_Edge")
                if min_edge is not None and c["Edge"] < min_edge + st["edge_bump"]:
                    reason = f"edge {c['Edge']:.3f} below pain-mode floor {min_edge + st['edge_bump']:.3f}"
                tid = _ticket_id(run_date, tier, c["Match"], c["Pick"])
                if tid in existing:
                    skipped.append({**c, "reason": "already pending (re-run)"})
                    continue
                shrink = 1.0
                if reason is None and c.get("Edge_SE"):
                    # v5: an edge known only to t standard errors gets Kelly x t^2/(1+t^2)
                    tstat = c["Edge"] / max(float(c["Edge_SE"]), 1e-9)
                    shrink = tstat * tstat / (1.0 + tstat * tstat) if tstat > 0 else 0.0
                if reason is None:
                    mult = (cfg["kelly_fraction"] * st["kelly_mult"] * shrink *
                            league_trust(bank["league_memory"], c["League"]))
                    stake = kelly_stake(bank["bankroll"], c["Prob"], c["Odds"], mult,
                                        cfg["max_bet_frac"], cfg["min_bet"], cap_to_bank=True,
                                        round_to=cfg.get("round_to", 0.0))
                    if stake <= 0:
                        reason = "Kelly stake non-positive or bankroll below minimum bet"
                if reason:
                    skipped.append({**c, "reason": reason})
                    continue
                tier_new.append({
                    "id": tid, "run_date": run_date, "match_date": c.get("Date", run_date),
                    "tier": tier, "league": c["League"], "match": c["Match"],
                    "home": c.get("Home"), "away": c.get("Away"), "pick": c["Pick"],
                    "odds": float(c["Odds"]), "prob": float(c["Prob"]), "edge": float(c["Edge"]),
                    "stake": float(stake), "bank_at_placement": float(bank["bankroll"]),
                    "mode": st["mode"], "kelly_mult_used": float(mult), "edge_se": c.get("Edge_SE"),
                    "variance_shrink": round(float(shrink), 4),
                    "placed_at": datetime.now().isoformat(timespec="seconds"),
                })

            cap = cfg.get("max_open_exposure_frac")
            if cap and tier_new:
                room = max(cap * bank["bankroll"] - self.open_stake(tier), 0.0)
                total = sum(b["stake"] for b in tier_new)
                if total > room:
                    scale = room / total if total > 0 else 0.0
                    rt = cfg.get("round_to", 0.0)
                    kept = []
                    for b in tier_new:
                        s = b["stake"] * scale
                        s = math.floor(s / rt) * rt if rt else s
                        if s >= cfg["min_bet"]:
                            b["stake"] = float(s)
                            b["scaled_for_exposure_cap"] = True
                            kept.append(b)
                        else:
                            skipped.append({**b, "reason": f"open-exposure cap ({cap:.0%} of bankroll)"})
                    tier_new = kept
            placed.extend(tier_new)

        self.state["pending"].extend(placed)
        return placed, skipped

    # ---- settling (grader.py) ---------------------------------------------
    def settle(self, ticket_id: str, outcome: str, score: Optional[str] = None,
               source: Optional[str] = None) -> Optional[dict]:
        """outcome: 'win' | 'loss' | 'void'. Updates bank, history, league memory, settled_log."""
        idx = next((i for i, p in enumerate(self.state["pending"]) if p["id"] == ticket_id), None)
        if idx is None:
            return None
        t = self.state["pending"].pop(idx)
        bank = self.bank(t["tier"])
        if outcome == "void":
            pnl = 0.0
        elif outcome == "win":
            pnl = t["stake"] * (t["odds"] - 1.0)
        elif outcome == "loss":
            pnl = -t["stake"]
        else:
            self.state["pending"].insert(idx, t)
            raise ValueError(f"bad outcome {outcome!r}")
        bank["bankroll"] += pnl
        bank["peak"] = max(bank["peak"], bank["bankroll"])
        if outcome != "void":                      # voids never count toward ROI memory
            bank["history"].append({"stake": t["stake"], "pnl": pnl})
            bank["history"] = bank["history"][-200:]
            lm = bank["league_memory"].setdefault(t["league"], {"staked": 0.0, "pnl": 0.0})
            lm["staked"] += t["stake"]
            lm["pnl"] += pnl
            bank["n_settled"] += 1
        rec = {**t, "outcome": outcome, "pnl": pnl, "score": score, "score_source": source,
               "bank_after": bank["bankroll"], "settled_at": datetime.now().isoformat(timespec="seconds")}
        self.state["settled_log"].append(rec)
        return rec

    # ---- reporting ---------------------------------------------------------
    def summary(self) -> List[dict]:
        out = []
        for name, b in self.state["banks"].items():
            st = adjust_state(b["history"])
            dd = 1.0 - b["bankroll"] / b["peak"] if b["peak"] > 0 else 0.0
            out.append({"tier": name, "bankroll": b["bankroll"], "start": b["start"], "peak": b["peak"],
                        "drawdown_from_peak": dd, "mode": st["mode"], "recent_roi": st["recent_roi"],
                        "n_settled": b["n_settled"], "open_stake": self.open_stake(name)})
        return out


def print_summary(led: Ledger):
    cur = led.cfg.get("currency", "")
    print(f"\n{'tier':<6}{'bankroll':>14}{'peak':>14}{'drawdown':>10}{'mode':>8}{'recent ROI':>12}{'settled':>9}{'open stake':>12}")
    for s in led.summary():
        roi = f"{s['recent_roi']:+.1%}" if s["recent_roi"] is not None else "n/a(<25)"
        print(f"{s['tier']:<6}{s['bankroll']:>14,.2f}{s['peak']:>14,.2f}{s['drawdown_from_peak']:>10.1%}"
              f"{s['mode']:>8}{roi:>12}{s['n_settled']:>9}{s['open_stake']:>12,.2f}")
    print(f"currency: {cur} | pending tickets: {len(led.state['pending'])}\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--bankroll", type=float, required=True, help="TOTAL starting bankroll (split evenly over tiers)")
    i.add_argument("--tiers", nargs="+", default=["xg", "clf"])
    i.add_argument("--min-bet", type=float, default=MIN_BET)
    i.add_argument("--round-to", type=float, default=1.0, help="stake increment (1 = whole currency units)")
    i.add_argument("--currency", default="NGN")
    i.add_argument("--path", default=None)
    i.add_argument("--overwrite", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("--path", default=None)
    a = ap.parse_args(argv)
    path = a.path or _default_path()
    if a.cmd == "init":
        led = Ledger.init(path, a.bankroll, a.tiers, a.min_bet, a.currency, a.round_to, a.overwrite)
        print(f"✓ ledger created: {path}")
    else:
        led = Ledger.load(path)
    print_summary(led)


if __name__ == "__main__":
    main()
