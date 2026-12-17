"""Run a local, credential-free end-to-end smoke check against the running demo."""

from __future__ import annotations

import io
import sys

import httpx


BASE_URL = "http://127.0.0.1:8000"


def main() -> int:
    client = httpx.Client(base_url=BASE_URL, timeout=30)
    failures: list[str] = []

    for name, method, path, kwargs in (
        ("health", "GET", "/health", {}),
        ("model info", "GET", "/api/model-info", {}),
        ("analytics", "GET", "/api/analytics", {}),
        ("prediction", "POST", "/api/predict", {"json": {"text": "I absolutely love this excellent update!"}}),
        ("blank input", "POST", "/api/predict", {"json": {"text": "   "}}),
        ("batch CSV", "POST", "/api/upload-csv", {
            "files": {"file": ("demo.csv", io.BytesIO(b"text\nI love this update\nThe service was okay\nThis is terrible\n"), "text/csv")}
        }),
    ):
        try:
            response = client.request(method, path, **kwargs)
            expected = 400 if name == "blank input" else 200
            if response.status_code != expected:
                failures.append(f"{name}: HTTP {response.status_code}: {response.text[:200]}")
            elif name == "prediction":
                body = response.json()
                if not body.get("decision_source") or not body.get("prediction"):
                    failures.append("prediction: missing prediction or decision_source")
            elif name == "batch CSV":
                body = response.json()
                if body.get("total_processed") != 3:
                    failures.append(f"batch CSV: processed {body.get('total_processed')}, expected 3")
        except Exception as exc:
            failures.append(f"{name}: {exc}")

    client.close()
    if failures:
        print("DEMO SMOKE FAILED")
        for failure in failures:
            print("- " + failure)
        return 1
    print("DEMO SMOKE PASSED")
    print("- health, model status, analytics, prediction, validation, and batch CSV verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
