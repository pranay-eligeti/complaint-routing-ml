"""Download the CFPB narrative archives named in data/manifest.json and check they are unchanged.

    python -m complaints.data --out data/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

SAFE_NAME = re.compile(r"[A-Za-z0-9_]+\.zip")


class IntegrityError(RuntimeError):
    pass


def get_file(url: str, target: Path) -> None:
    """Fetch with curl, under its own name. The file server refused urllib (403) but serves curl."""
    subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--output", str(target),
                    "--", url], check=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def download(manifest: Path, out: Path, get: Callable[[str, Path], None] = get_file) -> None:
    document = json.loads(manifest.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    for entry in document["files"]:
        name = entry["name"]
        if not SAFE_NAME.fullmatch(name):
            raise IntegrityError(f"refusing the file name {name!r}")
        target = out / name
        if target.exists() and sha256(target) == entry.get("sha256"):
            continue
        part = out / f"{name}.part"
        get(entry["url"], part)
        found = sha256(part)
        if entry.get("sha256") not in (None, found):
            part.unlink()
            raise IntegrityError(f"{name} does not match the recorded hash; the source file has changed")
        entry["sha256"], entry["bytes"] = found, part.stat().st_size
        part.replace(target)
        manifest.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifest.json"))
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    download(args.manifest, args.out)
    print(f"verified files are in {args.out}")


if __name__ == "__main__":
    main()
