#!/usr/bin/env python
"""
restore_data.py - copy your DATA back from the old sporty folder into the cleaned folders.

You zipped only the code, so the cleaned copy has no .json / .csv / .txt files or data folders
(models, feature lists, team-name cache, leagues_data, frontend_data, pipeline_state, ledger, .env ...).
This copies them from the OLD folder into the matching new version folder.

SAFE BY DESIGN
  * never overwrites a file that already exists in the new folder (your cleaned code stays as it is)
  * never copies .py files (so old code, and code the cleanup removed on purpose, is not brought back)
  * skips folders that are rebuilt on demand (node_modules, .next, __pycache__, .venv, .git)
  * skips code folders the cleanup removed or quarantined (v1/ov2_pipeline) and v1/README.md,
    v2/v3 parquet_changes.diff
  * keeps file timestamps, so run_pipeline.py still shows finished stages as DONE
  * the old folder is only read, never changed

USAGE (PowerShell, from the new folder that contains run.py)
  python restore_data.py --dry-run        # show what would be copied, copy nothing
  python restore_data.py                  # show the plan, ask, copy
  python restore_data.py --yes            # copy without asking
  python restore_data.py --old "D:\\somewhere\\sporty"     # if the old folder is not C:\\Users\\PC\\Downloads\\sporty
"""
import argparse
import os
import shutil
import sys
from pathlib import Path

DEFAULT_OLD = r"C:\Users\PC\Downloads\sporty"
VERSIONS = ("v1", "v2", "v3")

SKIP_DIR_NAMES = {"__pycache__", ".git", ".venv", "venv", ".idea", ".vscode", "node_modules", ".next"}
SKIP_REL_DIRS = {"v1/ov2_pipeline", "v1/_unused_candidates"}          # code removed / quarantined on purpose
SKIP_REL_FILES = {"v1/README.md", "v2/parquet_changes.diff", "v3/parquet_changes.diff"}
SKIP_EXT = {".py", ".pyc"}                                            # code is never restored
SKIP_ROOT_EXT = {".zip"}                                              # e.g. the sporty_v1_v3_code.zip you made


def fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def should_skip(rel: Path, is_root_level: bool) -> bool:
    r = rel.as_posix()
    if r in SKIP_REL_FILES:
        return True
    if any(r == d or r.startswith(d + "/") for d in SKIP_REL_DIRS):
        return True
    if rel.suffix.lower() in SKIP_EXT:
        return True
    if is_root_level and rel.suffix.lower() in SKIP_ROOT_EXT:
        return True
    return False


def build_plan(old: Path, new: Path):
    """Returns (to_copy [(src, dst, size)], already_there_count, skipped_count)."""
    to_copy, exists, skipped = [], 0, 0
    for dirpath, dirnames, filenames in os.walk(old):
        here = Path(dirpath)
        rel_dir = here.relative_to(old)
        # prune whole folders we never copy (and never descend into version folders' skipped dirs)
        keep = []
        for d in dirnames:
            rel = rel_dir / d
            if d in SKIP_DIR_NAMES or rel.as_posix() in SKIP_REL_DIRS:
                skipped += 1
                continue
            keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            rel = rel_dir / name
            parts = rel.parts
            root_level = len(parts) == 1 or parts[0] not in VERSIONS
            if should_skip(rel, root_level):
                skipped += 1
                continue
            dst = new / rel
            if dst.exists():
                exists += 1
                continue
            src = old / rel
            to_copy.append((src, dst, src.stat().st_size))
    return to_copy, exists, skipped


def group_label(rel: Path) -> str:
    parts = rel.parts
    if parts[0] in VERSIONS:
        return f"{parts[0]}/" + (parts[1] + ("/" if len(parts) > 2 else "") if len(parts) > 1 else "")
    return parts[0] + ("/" if len(parts) > 1 else "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", default=DEFAULT_OLD, help=f"old sporty folder (default {DEFAULT_OLD})")
    ap.add_argument("--new", default=str(Path(__file__).resolve().parent), help="cleaned folder that contains run.py (default: this script's folder)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    old, new = Path(a.old).resolve(), Path(a.new).resolve()

    if not old.is_dir():
        sys.exit(f"Old folder not found: {old}\n   Pass it with --old \"C:\\path\\to\\sporty\"")
    if old == new:
        sys.exit("Old and new folders are the same folder.")
    missing = [v for v in VERSIONS if not (new / v).is_dir()]
    if missing or not (new / "run.py").exists():
        sys.exit(f"{new} does not look like the cleaned folder (needs run.py and v1/v2/v3). Missing: {missing or 'run.py'}\n"
                 f"   Run this script from inside the folder that contains run.py, or pass --new.")

    print(f"old : {old}\nnew : {new}\n")
    to_copy, exists, skipped = build_plan(old, new)

    groups = {}
    for src, dst, size in to_copy:
        g = groups.setdefault(group_label(dst.relative_to(new)), [0, 0])
        g[0] += 1
        g[1] += size
    if not to_copy:
        print("Nothing to copy: every data file already exists in the new folder.")
    else:
        print(f"{'will copy':<38}{'files':>8}{'size':>12}")
        for label in sorted(groups):
            n, size = groups[label]
            print(f"  {label:<36}{n:>8}{fmt(size):>12}")
        print(f"  {'TOTAL':<36}{len(to_copy):>8}{fmt(sum(s for _, _, s in to_copy)):>12}")
    print(f"\nalready in the new folder (left untouched): {exists} files | skipped by rule (code, caches, removed folders): {skipped}")

    if a.dry_run or not to_copy:
        if a.dry_run:
            print("\n(dry run - nothing copied)")
        return
    if not a.yes and input("\nCopy these files now? [y/N] ").strip().lower() != "y":
        print("cancelled")
        return

    done = failed = 0
    for src, dst, _ in to_copy:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)          # copy2 keeps the modified-time
            done += 1
        except OSError as e:
            failed += 1
            print(f"  could not copy {src}: {e}")
    print(f"\nCopied {done} file(s)" + (f", {failed} failed (see above)." if failed else "."))
    print("Next:\n  python run.py list\n  python run.py v3 pipeline status      (finished stages should show DONE)"
          "\n  If the dashboard has no node_modules yet:  cd v1\\telemetry-dashboard ; npm install")


if __name__ == "__main__":
    main()
