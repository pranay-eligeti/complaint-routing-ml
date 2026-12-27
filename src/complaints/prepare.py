"""Archives to train, validation and test sets: split by date, with no repeated text across them.

    python -m complaints.prepare --raw data/raw --out data/processed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

TRAIN_END, VALIDATION_END = "2026-04-30", "2026-05-31"  # test is everything received after
REDACTION = re.compile(r"x{2,}")
NOT_LETTERS = re.compile(r"[^a-z]+")


def duplicate_key(text: str) -> str:
    """The same for texts that differ only in case, redacted spans, numbers, spacing or punctuation."""
    letters = NOT_LETTERS.sub(" ", REDACTION.sub(" ", text.lower())).strip()
    return hashlib.md5(letters.encode()).hexdigest()


def load(paths: list[Path]) -> pd.DataFrame:
    """Every complaint that has a narrative. Only the columns the project needs are kept."""
    csv.field_size_limit(10**7)
    rows = []
    for path in paths:
        with zipfile.ZipFile(path) as archive, archive.open(archive.infolist()[0]) as handle:
            for row in csv.DictReader(io.TextIOWrapper(handle, encoding="utf-8-sig", errors="replace")):
                text = (row["Consumer complaint narrative"] or "").strip()
                if text:
                    rows.append((row["Date received"], row["Product"], text, int(row["Complaint ID"])))
    frame = pd.DataFrame(rows, columns=["received", "product", "text", "complaint_id"])
    frame["received"] = pd.to_datetime(frame["received"])
    return frame


def split(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The earliest copy of each text is kept, so nothing seen in training can reappear later."""
    ordered = frame.sort_values(["received", "complaint_id"], kind="stable")
    unique = ordered[~ordered["text"].map(duplicate_key).duplicated()]
    train_end, validation_end = pd.Timestamp(TRAIN_END), pd.Timestamp(VALIDATION_END)
    day = unique["received"]
    parts = {
        "train": unique[day <= train_end],
        "validation": unique[(day > train_end) & (day <= validation_end)],
        "test": unique[day > validation_end],
    }
    return {name: part.reset_index(drop=True) for name, part in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    frame = load(sorted(args.raw.glob("*.zip")))
    parts = split(frame)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"narratives": len(frame), "after_removing_duplicates": sum(map(len, parts.values()))}
    for name, part in parts.items():
        part.to_parquet(args.out / f"{name}.parquet", index=False)
        summary[name] = {"rows": len(part), "from": str(part.received.min().date()),
                         "to": str(part.received.max().date())}
    Path("data/split_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
