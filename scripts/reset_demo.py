"""Reset local demo state safely.

Usage:
  python scripts/reset_demo.py
  python scripts/reset_demo.py --yes
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
DEFAULT_DB = REPO / "monitoring.db"


def main() -> int:
    parser = argparse.ArgumentParser(description="Reset the local SQLite demo database.")
    parser.add_argument("--yes", action="store_true", help="Delete monitoring.db without prompting.")
    args = parser.parse_args()

    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))

    configured = os.environ.get("DATABASE_URL")
    env_file = REPO / ".env"
    if not configured and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and line.startswith("DATABASE_URL="):
                configured = line.split("=", 1)[1].strip().strip("\"'")
                break
    if configured and not configured.startswith("sqlite"):
        print("Refusing reset because DATABASE_URL points outside the local demo SQLite database.")
        return 2
    if not DEFAULT_DB.exists():
        print("No monitoring.db exists; migrations will initialize a fresh demo database.")
    elif not args.yes:
        answer = input(f"Delete {DEFAULT_DB}? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Reset cancelled.")
            return 1
    elif DEFAULT_DB.exists():
        DEFAULT_DB.unlink()

    completed = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=REPO,
        check=False,
    )
    if completed.returncode:
        return completed.returncode
    print("Demo database reset complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
