"""Pack, upload, verify, and safely prune heavy checkpoint binaries in `distillation/results/student/`.

Usage:
    python3 distillation/tools/offload_checkpoints_to_drive.py --pack
    python3 distillation/tools/offload_checkpoints_to_drive.py --upload
    python3 distillation/tools/offload_checkpoints_to_drive.py --prune
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STUDENT_ROOT = REPO_ROOT / "distillation" / "results" / "student"
DEFAULT_STAGING_DIR = Path("/tmp/sudo_ckpt_offload")

HEAVY_EXTENSIONS = {".safetensors", ".pt", ".pth", ".bin", ".npz", ".zip"}
HEAVY_FILENAMES = {"tokenizer.json", "vocab.json", "merges.txt"}

BUNDLE_NAMES = (
    "sudo_student_ckpts_v0_v2.tar.gz",
    "sudo_student_ckpts_v3.tar.gz",
    "sudo_student_ckpts_v4_v7.tar.gz",
    "sudo_student_ckpts_v8_v10_other.tar.gz",
)

KNOWN_V7_CHILD_DRIVE_ID = "132SgXu66Ap7HGo7QEW3CGY1Fv2pqsHGn"
ARCHIVE_FOLDER_NAME = "archive_checkpoints"

_STUDENT_VER_RE = re.compile(r"^student-[^-]+-[^-]+-(v\d+)")


def is_target_heavy_file(path: Path) -> bool:
    """Return True iff `path` matches the strict heavy-checkpoint/tokenizer rule."""
    if path.is_symlink() or not path.is_file():
        return False
    return path.suffix.lower() in HEAVY_EXTENSIONS or path.name in HEAVY_FILENAMES


def classify_run_bundle(run_folder_name: str) -> str:
    """Assign a top-level run folder under `distillation/results/student/` to a bundle."""
    match = _STUDENT_VER_RE.match(run_folder_name)
    if match:
        major = int(match.group(1)[1:])
        if major in (0, 1, 2):
            return "sudo_student_ckpts_v0_v2.tar.gz"
        if major == 3:
            return "sudo_student_ckpts_v3.tar.gz"
        if major in (4, 5, 6, 7):
            return "sudo_student_ckpts_v4_v7.tar.gz"
        return "sudo_student_ckpts_v8_v10_other.tar.gz"

    lower = run_folder_name.lower()
    if "rag-v5" in lower:
        return "sudo_student_ckpts_v4_v7.tar.gz"
    if any(tok in lower for tok in ("-v0", "-v1", "-v2", "baseline", "legacy")):
        return "sudo_student_ckpts_v0_v2.tar.gz"
    if "-v3" in lower:
        return "sudo_student_ckpts_v3.tar.gz"
    if any(tok in lower for tok in ("-v4", "-v5", "-v6", "-v7")):
        return "sudo_student_ckpts_v4_v7.tar.gz"
    return "sudo_student_ckpts_v8_v10_other.tar.gz"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using 4 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(4 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def format_gib(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.3f} GiB ({num_bytes:,} bytes)"


def dir_size_bytes(root: Path) -> int:
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink() and fpath.is_file():
                total += fpath.stat().st_size
    return total


def cmd_pack(staging_dir: Path) -> int:
    if not STUDENT_ROOT.is_dir():
        print(f"ERROR: Student results directory not found: {STUDENT_ROOT}", file=sys.stderr)
        return 1

    staging_dir.mkdir(parents=True, exist_ok=True)
    verified_file = staging_dir / "DRIVE_VERIFIED.json"
    if verified_file.exists():
        verified_file.unlink()

    grouped: dict[str, list[Path]] = defaultdict(list)
    for dirpath, dirnames, filenames in os.walk(STUDENT_ROOT):
        dirnames.sort()
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if not is_target_heavy_file(fpath):
                continue
            rel_student = fpath.relative_to(STUDENT_ROOT)
            if len(rel_student.parts) < 2:
                bundle = "sudo_student_ckpts_v8_v10_other.tar.gz"
            else:
                bundle = classify_run_bundle(rel_student.parts[0])
            grouped[bundle].append(fpath)

    manifest_files: list[dict[str, object]] = []
    bundle_summaries: dict[str, dict[str, object]] = {}
    sha_lines: list[str] = []

    total_source_bytes = 0
    total_archive_bytes = 0

    for bundle_name in BUNDLE_NAMES:
        paths = sorted(grouped.get(bundle_name, []))
        bundle_path = staging_dir / bundle_name
        if not paths:
            if bundle_path.exists():
                bundle_path.unlink()
            print(f"[pack] Skipping empty bundle: {bundle_name}", flush=True)
            continue

        source_bytes = 0
        print(f"[pack] Creating {bundle_name} ({len(paths)} files)...", flush=True)
        with tarfile.open(bundle_path, mode="w:gz", compresslevel=1) as tar:
            for fpath in paths:
                rel_repo = fpath.relative_to(REPO_ROOT).as_posix()
                fsize = fpath.stat().st_size
                tar.add(fpath, arcname=rel_repo, recursive=False)
                manifest_files.append(
                    {
                        "path": rel_repo,
                        "size": fsize,
                        "bundle": bundle_name,
                    }
                )
                source_bytes += fsize

        archive_bytes = bundle_path.stat().st_size
        archive_sha = sha256_file(bundle_path)
        sha_lines.append(f"{archive_sha}  {archive_bytes}  {bundle_name}")
        bundle_summaries[bundle_name] = {
            "files": len(paths),
            "source_bytes": source_bytes,
            "archive_bytes": archive_bytes,
            "sha256": archive_sha,
        }
        total_source_bytes += source_bytes
        total_archive_bytes += archive_bytes
        print(
            f"[pack] Built {bundle_name}: {len(paths)} files, "
            f"raw={format_gib(source_bytes)}, tar.gz={format_gib(archive_bytes)}",
            flush=True,
        )

    sha_path = staging_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    manifest_path = staging_dir / "OFFLOAD_MANIFEST.json"
    manifest = {
        "schema": "sudo-ckpt-offload-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(REPO_ROOT),
        "student_root": str(STUDENT_ROOT),
        "total_files": len(manifest_files),
        "total_source_bytes": total_source_bytes,
        "total_archive_bytes": total_archive_bytes,
        "bundles": bundle_summaries,
        "files": manifest_files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"[pack] Done: {len(manifest_files)} files, "
        f"raw={format_gib(total_source_bytes)}, "
        f"packed={format_gib(total_archive_bytes)} in {staging_dir}",
        flush=True,
    )
    return 0


def run_gdrive(args: list[str], expect_json: bool = True) -> object:
    cmd = ["gdrive", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Command {' '.join(cmd)} failed (rc={proc.returncode}): {msg}")
    out = proc.stdout.strip()
    if not expect_json:
        return out
    if not out or out == "null" or out.startswith("No files"):
        return []
    return json.loads(out)


def find_sudo_folder_id() -> str:
    results = run_gdrive(
        ["readonly", "search", "--name-contains", "SUDO", "--type", "folder", "--json"]
    )
    if isinstance(results, list):
        exact = [item for item in results if item.get("name") == "SUDO"]
        if len(exact) == 1:
            return str(exact[0]["id"])

    child_info = run_gdrive(["readonly", "info", KNOWN_V7_CHILD_DRIVE_ID, "--json"])
    if isinstance(child_info, dict) and child_info.get("parents"):
        v7_parent_id = str(child_info["parents"][0])
        v7_info = run_gdrive(["readonly", "info", v7_parent_id, "--json"])
        if isinstance(v7_info, dict) and v7_info.get("parents"):
            return str(v7_info["parents"][0])

    raise RuntimeError("Could not uniquely locate MyDrive/SUDO folder ID on Google Drive.")


def ensure_archive_folder(sudo_folder_id: str) -> str:
    items = run_gdrive(["readonly", "ls", sudo_folder_id, "--json"])
    if isinstance(items, list):
        matches = [
            item
            for item in items
            if item.get("name") == ARCHIVE_FOLDER_NAME
            and item.get("mimeType") == "application/vnd.google-apps.folder"
        ]
        if len(matches) == 1:
            return str(matches[0]["id"])
        if len(matches) > 1:
            raise RuntimeError(
                f"Multiple '{ARCHIVE_FOLDER_NAME}' folders found under SUDO ({sudo_folder_id})."
            )

    raw = str(
        run_gdrive(
            ["mutate", "mkdir", ARCHIVE_FOLDER_NAME, "--parent", sudo_folder_id, "--json"],
            expect_json=False,
        )
    )
    if raw.startswith("{") or raw.startswith("["):
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed:
            parsed = parsed[0]
        if isinstance(parsed, dict) and parsed.get("id"):
            return str(parsed["id"])

    # `gdrive mutate mkdir` prints plain text even with --json; confirm ID via ls.
    items = run_gdrive(["readonly", "ls", sudo_folder_id, "--json"])
    if isinstance(items, list):
        matches = [
            item
            for item in items
            if item.get("name") == ARCHIVE_FOLDER_NAME
            and item.get("mimeType") == "application/vnd.google-apps.folder"
        ]
        if len(matches) == 1:
            return str(matches[0]["id"])
    raise RuntimeError(f"Unexpected mkdir response from gdrive: {raw!r}")


def cmd_upload(staging_dir: Path, sudo_folder_id_override: str | None) -> int:
    manifest_path = staging_dir / "OFFLOAD_MANIFEST.json"
    sha_path = staging_dir / "SHA256SUMS.txt"
    verified_path = staging_dir / "DRIVE_VERIFIED.json"
    if verified_path.exists():
        verified_path.unlink()

    if not manifest_path.is_file() or not sha_path.is_file():
        print(
            f"ERROR: Missing manifest or SHA256SUMS in {staging_dir}. Run --pack first.",
            file=sys.stderr,
        )
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle_names = list(manifest.get("bundles", {}).keys())
    upload_paths: list[Path] = [staging_dir / b for b in bundle_names] + [sha_path, manifest_path]

    for p in upload_paths:
        if not p.is_file():
            print(f"ERROR: Missing staged file: {p}", file=sys.stderr)
            return 1

    try:
        sudo_folder_id = sudo_folder_id_override or find_sudo_folder_id()
        archive_folder_id = ensure_archive_folder(sudo_folder_id)
        print(
            f"[upload] Target Drive folder: {ARCHIVE_FOLDER_NAME} "
            f"(id={archive_folder_id}, parent={sudo_folder_id})",
            flush=True,
        )

        existing_items = run_gdrive(["readonly", "ls", archive_folder_id, "--json"]) or []
        by_name: dict[str, list[dict[str, object]]] = defaultdict(list)
        for item in existing_items:
            if item.get("name"):
                by_name[str(item["name"])].append(item)

        for local_path in upload_paths:
            fname = local_path.name
            local_size = local_path.stat().st_size
            existing = by_name.get(fname, [])
            if len(existing) > 1:
                raise RuntimeError(
                    f"Duplicate remote files named '{fname}' in folder {archive_folder_id}."
                )
            if len(existing) == 1:
                remote_size = int(existing[0].get("size", -1))
                remote_id = str(existing[0]["id"])
                if remote_size == local_size:
                    print(
                        f"[upload] Already verified on Drive (skip): {fname} ({local_size:,} bytes)",
                        flush=True,
                    )
                    continue
                print(
                    f"[upload] Updating mismatched remote file {fname} "
                    f"(id={remote_id}, remote={remote_size}, local={local_size})...",
                    flush=True,
                )
                res = run_gdrive(
                    ["mutate", "update", remote_id, str(local_path), "--json"],
                    expect_json=False,
                )
                if res:
                    print(f"[upload] {res}", flush=True)
            else:
                print(
                    f"[upload] Uploading {fname} ({format_gib(local_size)})...",
                    flush=True,
                )
                res = run_gdrive(
                    [
                        "mutate",
                        "upload",
                        str(local_path),
                        "--parent",
                        archive_folder_id,
                        "--json",
                    ],
                    expect_json=False,
                )
                if res:
                    print(f"[upload] {res}", flush=True)

        # Strict post-upload verification via fresh Drive listing
        remote_items = run_gdrive(["readonly", "ls", archive_folder_id, "--json"]) or []
        remote_by_name: dict[str, list[dict[str, object]]] = defaultdict(list)
        for item in remote_items:
            if item.get("name"):
                remote_by_name[str(item["name"])].append(item)

        verified_files: list[dict[str, object]] = []
        for local_path in upload_paths:
            fname = local_path.name
            local_size = local_path.stat().st_size
            matches = remote_by_name.get(fname, [])
            if len(matches) != 1:
                raise RuntimeError(
                    f"Verification failed for '{fname}': expected 1 remote file, found {len(matches)}."
                )
            remote = matches[0]
            remote_size = int(remote.get("size", -1))
            if remote_size != local_size:
                raise RuntimeError(
                    f"Verification size mismatch for '{fname}': "
                    f"local={local_size} vs remote={remote_size}."
                )
            verified_files.append(
                {
                    "name": fname,
                    "drive_id": str(remote["id"]),
                    "bytes": local_size,
                    "sha256": sha256_file(local_path),
                }
            )
            print(
                f"[verify] OK {fname} -> id={remote['id']} ({local_size:,} bytes)",
                flush=True,
            )

        verified_payload = {
            "schema": "sudo-ckpt-drive-verified-v1",
            "verified": True,
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "sudo_folder_id": sudo_folder_id,
            "folder_id": archive_folder_id,
            "files": verified_files,
        }
        verified_path.write_text(json.dumps(verified_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[upload] All {len(verified_files)} files verified. Wrote {verified_path}", flush=True)
        return 0
    except Exception as exc:
        if verified_path.exists():
            verified_path.unlink()
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


def cmd_prune(staging_dir: Path) -> int:
    verified_path = staging_dir / "DRIVE_VERIFIED.json"
    manifest_path = staging_dir / "OFFLOAD_MANIFEST.json"

    if not verified_path.is_file():
        print(
            f"ERROR: Verification file missing: {verified_path}. Refusing to delete local files.",
            file=sys.stderr,
        )
        return 1
    if not manifest_path.is_file():
        print(
            f"ERROR: Manifest file missing: {manifest_path}. Refusing to delete local files.",
            file=sys.stderr,
        )
        return 1

    verified_data = json.loads(verified_path.read_text(encoding="utf-8"))
    if verified_data.get("verified") is not True:
        print("ERROR: DRIVE_VERIFIED.json does not have verified=true. Refusing to prune.", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    verified_names = {entry["name"]: entry for entry in verified_data.get("files", [])}
    for bundle_name, bmeta in manifest.get("bundles", {}).items():
        ventry = verified_names.get(bundle_name)
        if not ventry or int(ventry.get("bytes", -1)) != int(bmeta.get("archive_bytes", -2)):
            print(
                f"ERROR: Bundle '{bundle_name}' not verified in DRIVE_VERIFIED.json. Refusing to prune.",
                file=sys.stderr,
            )
            return 1

    student_root_resolved = STUDENT_ROOT.resolve()
    deleted_files = 0
    freed_bytes = 0

    for entry in manifest.get("files", []):
        rel_path = Path(str(entry["path"]))
        target = (REPO_ROOT / rel_path).resolve()
        if student_root_resolved not in target.parents:
            print(f"ERROR: Unsafe path outside student root: {target}", file=sys.stderr)
            return 1
        if not target.exists():
            continue
        if not is_target_heavy_file(target):
            print(f"ERROR: Refusing to delete non-target file: {target}", file=sys.stderr)
            return 1
        fsize = target.stat().st_size
        target.unlink()
        deleted_files += 1
        freed_bytes += fsize

    removed_dirs = 0
    for dirpath, _, _ in os.walk(STUDENT_ROOT, topdown=False):
        dpath = Path(dirpath)
        if dpath == STUDENT_ROOT:
            continue
        rel = dpath.relative_to(STUDENT_ROOT)
        # Never remove top-level run directories; only empty `checkpoint-*` subdirs inside runs.
        if len(rel.parts) < 2:
            continue
        if dpath.name.startswith("checkpoint-") and dpath.is_dir():
            if not any(dpath.iterdir()):
                dpath.rmdir()
                removed_dirs += 1

    shutil.rmtree(staging_dir)
    remaining_bytes = dir_size_bytes(STUDENT_ROOT)

    print(
        f"[prune] Deleted {deleted_files} files ({format_gib(freed_bytes)}), "
        f"removed {removed_dirs} empty checkpoint-* dirs, "
        f"removed staging dir {staging_dir}.",
        flush=True,
    )
    print(f"[prune] Remaining size of {STUDENT_ROOT}: {format_gib(remaining_bytes)}", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack, upload, verify, and prune heavy checkpoint binaries in distillation/results/student/."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pack", action="store_true", help="Pack heavy checkpoints into .tar.gz bundles.")
    mode.add_argument("--upload", action="store_true", help="Upload bundles to Google Drive and verify sizes.")
    mode.add_argument("--prune", action="store_true", help="Delete verified local heavy files and staging dir.")
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help=f"Staging directory (default: {DEFAULT_STAGING_DIR})",
    )
    parser.add_argument(
        "--sudo-folder-id",
        type=str,
        default=None,
        help="Optional override for MyDrive/SUDO Google Drive folder ID.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.pack:
        return cmd_pack(args.staging_dir)
    if args.upload:
        return cmd_upload(args.staging_dir, args.sudo_folder_id)
    if args.prune:
        return cmd_prune(args.staging_dir)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
