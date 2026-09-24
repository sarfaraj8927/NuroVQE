"""Shared helpers for the stage scripts: paths, seeding, JSON output."""

from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

#: geometries used by the stages that do not sweep the whole curve
DEFAULT_GEOMETRY_INDICES = (2, 8, 14, 20)


def save(name: str, payload: dict) -> str:
    from neurovqe_cudaq.backend import describe
    os.makedirs(RESULTS, exist_ok=True)
    payload = dict(payload)
    payload["_backend"] = describe()
    payload["_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    path = os.path.join(RESULTS, name)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=float)
    print(f"[written] {path}")
    return path


class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.t0


def banner(text: str) -> None:
    print("=" * 70)
    print(text)
    print("=" * 70)
