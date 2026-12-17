"""Start the backend and frontend for a local live demonstration.

Usage:
  python scripts/start_demo.py
  python scripts/start_demo.py --backend-only
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def find_node() -> str | None:
    node = shutil.which("node")
    if node:
        return node
    local_node = Path.home() / ".local" / "node22" / "bin" / "node"
    return str(local_node) if local_node.exists() else None


def find_npm(node: str) -> str | None:
    npm = shutil.which("npm")
    if npm:
        return npm
    npm_candidate = Path(node).with_name("npm")
    return str(npm_candidate) if npm_candidate.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the local sentiment demo.")
    parser.add_argument("--backend-only", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    sys.path.insert(0, str(REPO / "src"))

    required_model = REPO / "artifacts" / "model_trainer" / "model_LinearSVC.pkl"
    required_vectorizer = REPO / "artifacts" / "data_transformation" / "preprocessor.pkl"
    if not required_model.exists() or not required_vectorizer.exists():
        print("Startup stopped: served model assets are missing.")
        print("Expected: artifacts/model_trainer/model_LinearSVC.pkl")
        print("Expected: artifacts/data_transformation/preprocessor.pkl")
        print("Run the training pipeline with `python main.py` in a training environment.")
        return 2

    node = find_node()
    npm = find_npm(node) if node else None
    if not args.backend_only and (not node or not npm):
        print("Startup stopped: Node/npm is required for the React frontend.")
        print("Install Node 22, or use `python scripts/start_demo.py --backend-only`.")
        return 2

    processes: list[subprocess.Popen] = []
    env = os.environ.copy()
    if node:
        env["PATH"] = str(Path(node).parent) + os.pathsep + env.get("PATH", "")
    try:
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", "8000"],
            cwd=REPO,
            env=env,
        ))
        if not args.backend_only:
            processes.append(subprocess.Popen(
                [npm, "run", "dev"],
                cwd=REPO / "frontend",
                env=env,
            ))

        print("Demo startup active.")
        print("- Backend: http://127.0.0.1:8000")
        if not args.backend_only:
            print("- React:   http://127.0.0.1:5173/app")
        print("Press Ctrl+C to stop.")
        for process in processes:
            process.wait()
        return 0
    except KeyboardInterrupt:
        print("\nStopping demo...")
        return 0
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
