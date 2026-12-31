"""Recover historical Student manifests using the local archive or Git history."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
INDEX = ROOT / "distillation/results/reports/runs/historical_student_manifest.json"


def check(raw, entry):
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {entry['path']}")


def restore(entry, revision, archive):
    path = ROOT / entry["path"]
    if path.exists():
        check(path.read_bytes(), entry)
        return
    if archive.is_file():
        with ZipFile(archive) as source:
            raw = source.read(entry["path"])
    else:
        raw = subprocess.check_output(["git", "show", f"{revision}:{entry['path']}"], cwd=ROOT)
    check(raw, entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        out.write(raw)
    print(entry["path"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", help="Exact artifact_id from the index, or all")
    args = parser.parse_args()
    index = json.loads(INDEX.read_text(encoding="utf-8"))
    entries = [e for e in index["entries"] if args.artifact in ("all", e["artifact_id"])]
    if not entries:
        parser.error("Unknown artifact_id")
    for entry in entries:
        restore(entry, index["source_commit"], ROOT / index["local_archive"])
    print(f"Verified {len(entries)} manifest(s).")


if __name__ == "__main__":
    main()
