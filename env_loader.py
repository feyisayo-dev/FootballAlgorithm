from __future__ import annotations

import os
from pathlib import Path


def load_env_file(env_path: str | Path | None = None) -> None:
    """Load environment variables from a local .env file without external deps."""
    base_dir = Path(__file__).resolve().parent
    target = Path(env_path) if env_path else base_dir / ".env"

    if not target.exists():
        return

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        os.environ.setdefault(key, value)
