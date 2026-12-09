"""
settings.py - the ONE place that reads the environment and defines shared paths.

Importing this module loads ./.env (next to this file) exactly once. Variables already set in
your shell win over the .env file. Every other module does:

    from settings import GROQ_API_KEY, LLM_MODEL, DATA_DIR, OUTPUT_DIR, ...

instead of calling a loader and os.getenv() on its own.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_env_file(env_path=None) -> None:
    """Minimal .env reader (KEY=VALUE lines, # comments, optional quotes). No extra dependency.

    Looks in this folder first, then one folder up (a shared sporty/.env for every version).
    A variable that is already set - in your shell or by an earlier file - is never overwritten."""
    targets = [Path(env_path)] if env_path else [HERE / ".env", HERE.parent / ".env"]
    for target in targets:
        if not target.exists():
            continue
        for raw in target.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file()

# ── LLM ────────────────────────────────────────────────────────────────────── #
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")


# ── Paths (relative to the version folder the scripts run from) ────────────── #
def _first_existing_dir(name: str) -> str:
    """./name if it exists, else ../name (a folder shared by all versions), else ./name."""
    for cand in (f"./{name}", f"../{name}"):
        if os.path.isdir(cand):
            return cand
    return f"./{name}"


DATA_DIR = _first_existing_dir("leagues_data")      # football-data.co.uk CSVs
PQ_DIR = _first_existing_dir("soccer_data")         # parquet layer (teams / fixtures / lineups)
OUTPUT_DIR = "./frontend_data"                      # telemetry, tickets, ledger, models' side files

LIVE_CSV_PATH = "live_sportybet_odds.csv"           # written by live_Scraper.py
TEAM_MAP_CACHE_PATH = "team_mapping_cache.json"     # written by mapping.py, read by bet.py
ELO_PATH = Path(OUTPUT_DIR) / "latest_team_elo.json"
