"""Fixes the CSV loader in every parquet.py under this folder (keeps a .bak copy of each).
    python fix_parquet.py
"""
from pathlib import Path

FIXES = [
    (b'df.columns = [c.strip().strip("\\ufeff") for c in df.columns]',
     b'df.columns = [c.replace("\\u00ef\\u00bb\\u00bf", "").replace("\\ufeff", "").strip() for c in df.columns]'),
    (b'raw["div"] = raw["Div"].astype(str).str.strip() if "Div" in raw.columns else "UNK"',
     b'raw["div"] = raw["Div"].fillna("UNK").astype(str).str.strip() if "Div" in raw.columns else "UNK"'),
]

found = list(Path(".").rglob("parquet.py"))
if not found:
    print("No parquet.py found. Run this from the folder that holds v1, v2, v3 and v4.")
for path in found:
    data = path.read_bytes()
    new = data
    missing = []
    for old, repl in FIXES:
        if repl in new:
            continue
        if old in new:
            new = new.replace(old, repl, 1)
        else:
            missing.append(old.decode()[:45])
    if new != data:
        backup = path.with_name("parquet.py.bak")
        if not backup.exists():
            backup.write_bytes(data)
        path.write_bytes(new)
    state = "FIXED" if new != data else "unchanged"
    print(f"{state:<10} {path}" + (f"   !! line not found, check by hand: {missing}" if missing else ""))
