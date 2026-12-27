"""Fail when a newly trained model is not good enough to replace the current one.

    python -m complaints.gate --metrics docs/metrics.json --limits gate.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CHECKS = {"macro_f1": "macro_f1_min", "answered_accuracy": "answered_accuracy_min",
          "coverage": "coverage_min"}


def failures(metrics: dict, limits: dict) -> list[str]:
    found = []
    for metric, limit in CHECKS.items():
        value = metrics.get(metric)
        if value is None:
            found.append(f"{metric} is missing")
        elif value < limits[limit]:
            found.append(f"{metric} {value:.3f} is below {limits[limit]:.3f}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("docs/metrics.json"))
    parser.add_argument("--limits", type=Path, default=Path("gate.json"))
    args = parser.parse_args()
    chosen = json.loads(args.metrics.read_text(encoding="utf-8"))["chosen"]
    found = failures(chosen, json.loads(args.limits.read_text(encoding="utf-8")))
    for line in found:
        print("gate:", line)
    raise SystemExit(1 if found else 0)


if __name__ == "__main__":
    main()
