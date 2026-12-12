"""Package curated checkpoints and auxiliary evaluation files for Kaggle dataset `nguyentwinhter/track_1_data`.

Usage:
    python3 distillation/tools/pack_track1_data.py
    python3 distillation/tools/pack_track1_data.py --out distillation/experiments/evaluation/track_1_data_upload --slug nguyentwinhter/track-1-data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDENT_ROOT = REPO_ROOT / "distillation/results/student"

# Curated best checkpoints for Track 1 Eval Suite
CHECKPOINT_SOURCES = {
    "v31_lf": STUDENT_ROOT
    / "student-qwen3-1.7b-v3.1-label-first-teacher-gpt0611-evidence-semantic-2026-11-08-complete-k900-w1"
    / "checkpoints/Qwen3-1.7B_sem_v31_lf_e3_261108-062916Z",
    "v31_rat": STUDENT_ROOT
    / "student-qwen3-1.7b-v3.1-rationale-teacher-gpt0611-evidence-semantic-2026-11-08-complete-k1660-w1"
    / "checkpoints/Qwen3-1.7B_sem_v31_rat_e3_261108-080259Z",
    "v33_4ch": STUDENT_ROOT
    / "student-qwen3-1.7b-v3.3-rationale-rund-gpt0611-semantic-2026-11-22-seed42-4ch"
    / "checkpoint-best-e2",
    "v33_ord": STUDENT_ROOT
    / "student-qwen3-1.7b-v3.3-rationale-4ch-ordinal-gpt0611-semantic-2026-11-23-seed42"
    / "checkpoint-best-e3",
    "v31_ord": STUDENT_ROOT
    / "student-qwen3-1.7b-v3.1-rationale-ordinal-gpt0611-semantic-2026-11-23-seed42"
    / "checkpoint-best-e2",
    "v34_rag2": STUDENT_ROOT
    / "student-qwen3-1.7b-v3.4-rationale-rag2-gpt0611-semantic-2026-11-20-complete-k1660-w1-seed42-sv371870728"
    / "checkpoint-best-e3",
    "v9_b2": STUDENT_ROOT
    / "student-qwen3-1.7b-v9-b2-gpt0611-semantic-2026-11-22-seed42-sv372602603"
    / "checkpoints/Qwen3-1.7B_sem_v9_student_B2_e3_261122-153126Z",
    "v91_ord": STUDENT_ROOT
    / "student-qwen3-1.7b-v9.1-ordinal-b2-gpt0611-semantic-2026-11-23-seed42"
    / "checkpoints/Qwen3-1.7B_sem_v9.1_student_B2_e3_261122-215754Z",
    "v81_a1": STUDENT_ROOT
    / "student-qwen3-1.7b-v8.1-a1-gpt0611-semantic-2026-11-23-seed42"
    / "checkpoints/Qwen3-1.7B_sem_v8.1_A1_e3_261122-203001Z",
    "v8_a1": STUDENT_ROOT
    / "student-qwen3-1.7b-v8-a1-gpt0611-semantic-2026-11-22-seed42"
    / "checkpoints/Qwen3-1.7B_sem_v8_A1_e3_261121-192256Z",
}

DATA_FILES = {
    "data/beer-com-reviews_train.csv": REPO_ROOT / "data/sudo/data/reviews/beer-com-reviews_train.csv",
    "data/beer-com-reviews_validation.csv": REPO_ROOT / "data/sudo/data/reviews/beer-com-reviews_validation.csv",
    "data/beer-com-reviews_test.csv": REPO_ROOT / "data/sudo/data/reviews/beer-com-reviews_test.csv",
    "rag/sudo-rag-v34-index.json": REPO_ROOT / "distillation/experiments/resources/sudo-rag-v34-index.json",
}

SKIP_CKPT_FILES = {
    "optimizer.pt",
    "scheduler.pt",
    "scaler.pt",
    "training_state.pt",
    "rng_state.pth",
    "rng_rank0.pt",
    "rng_rank1.pt",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pack_dataset(out_dir: Path, slug: str, models: list[str], overwrite: bool = False):
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory exists: {out_dir}. Pass --overwrite to rebuild.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    manifest = {
        "schema": "sudo-track1-data-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "kaggle_slug": slug,
        "checkpoints": {},
        "files": {},
    }
    total_bytes = 0

    for mkey in models:
        src = CHECKPOINT_SOURCES[mkey]
        if not src.is_dir():
            raise FileNotFoundError(f"Checkpoint source missing for {mkey}: {src}")
        dst = out_dir / "checkpoints" / mkey
        dst.mkdir(parents=True)
        copied = []
        ckpt_bytes = 0
        for f in sorted(src.iterdir()):
            if f.is_file() and f.name not in SKIP_CKPT_FILES:
                shutil.copy2(f, dst / f.name)
                sz = f.stat().st_size
                ckpt_bytes += sz
                copied.append(f.name)
        total_bytes += ckpt_bytes
        manifest["checkpoints"][mkey] = {
            "source_rel": str(src.relative_to(REPO_ROOT)),
            "bytes": ckpt_bytes,
            "files": copied,
        }
        print(f"  [CKPT] {mkey:10s} -> checkpoints/{mkey} ({ckpt_bytes/1024/1024:5.1f} MB, {len(copied)} files)")

    for rel_dst, src in DATA_FILES.items():
        if not src.is_file():
            print(f"  [WARN] Optional data file missing, skipped: {src}")
            continue
        dst = out_dir / rel_dst
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        sz = dst.stat().st_size
        total_bytes += sz
        manifest["files"][rel_dst] = {"bytes": sz, "sha256": sha256_file(dst)}
        print(f"  [DATA] {rel_dst:58s} ({sz/1024/1024:5.2f} MB)")

    (out_dir / "track1_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    meta = {
        "title": "SUDO Track 1 Eval Suite Data",
        "id": slug,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"\nPacked {out_dir} | Total: {total_bytes/1024/1024:.1f} MB ({len(models)} checkpoints)")
    print("Upload to Kaggle via UI (zip or folder) or CLI:")
    print(f"  kaggle datasets create -p {out_dir} --dir-mode zip   # first upload")
    print(f"  kaggle datasets version -p {out_dir} --dir-mode zip -m 'update track1 data'  # subsequent updates")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(REPO_ROOT / "distillation/experiments/evaluation/track_1_data_upload"))
    p.add_argument("--slug", default="nguyentwinhter/track-1-data")
    p.add_argument("--models", nargs="+", default=list(CHECKPOINT_SOURCES.keys()))
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    pack_dataset(Path(args.out), args.slug, args.models, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
