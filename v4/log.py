"""Runs any script and saves everything it prints to logs/<script>_<date_time>.txt

    python run_with_log.py bet.py
    python run_with_log.py check_data.py N1 "PSV Eindhoven"
"""
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def audit_details() -> str:
    """The AI's full reasoning for each pick, taken from frontend_data/ai_audit.json."""
    data = json.loads(Path("frontend_data/ai_audit.json").read_text(encoding="utf-8"))
    out = ["", "=" * 70, f"FULL AI AUDIT ({data.get('run_date')})", "=" * 70]
    for p in data.get("picks", []):
        a = p.get("llm_audit") or {}
        out.append(f"\n{p['match']} | {p['pick']} @ {p['odds']:.2f} | prob {p['prob']:.0%} | {str(p.get('verdict')).upper()}")
        if a.get("original_pick") not in (None, p["pick"]):
            out.append(f"  switched from: {a['original_pick']}")
        out.append(f"  remark : {a.get('remark', '-')}")
        for label, key in (("for    ", "for"), ("against", "against")):
            points = a.get(key) or []
            for point in points if isinstance(points, list) else [points]:
                out.append(f"  {label}: {point}")
        for model, j in (a.get("judges") or {}).items():
            out.append(f"  judge  : {model} -> {j.get('verdict')} (score {j.get('score')})")
    return "\n".join(out) + "\n"


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    Path("logs").mkdir(exist_ok=True)
    started = datetime.now()
    log_path = Path("logs") / f"{Path(sys.argv[1]).stem}_{started:%Y-%m-%d_%H-%M-%S}.txt"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")      # old Windows consoles can't show emojis
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with open(log_path, "w", encoding="utf-8-sig") as log:
        proc = subprocess.Popen([sys.executable, *sys.argv[1:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                env=env, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        proc.wait()
        audit = Path("frontend_data/ai_audit.json")
        # only append an audit written by this run, never an older one
        if Path(sys.argv[1]).name == "bet.py" and audit.exists() and audit.stat().st_mtime >= started.timestamp() - 1:
            log.write(audit_details())
        log.write(f"\n[exit code {proc.returncode}]\n")
    print(f"\n📝 Log saved: {log_path.resolve()}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())