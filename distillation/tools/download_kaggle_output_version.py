#!/usr/bin/env python3
"""Download and extract the output of one exact Kaggle notebook version.

This bypasses a Kaggle CLI 1.7.x issue where ``kernels output owner/slug/N``
parses N but does not pass it to the output API, causing the latest version to
be downloaded instead.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import (
    ApiDownloadKernelOutputRequest,
)


def safe_extract(archive: zipfile.ZipFile, destination: Path) -> None:
    root = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != root and root not in target.parents:
            raise ValueError(f"Unsafe ZIP member: {member.filename}")
    archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel", help="owner/kernel-slug")
    parser.add_argument("version", type=int, help="Kaggle version number")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        owner, slug = args.kernel.split("/", 1)
    except ValueError as exc:
        raise SystemExit("kernel must have the form owner/kernel-slug") from exc

    destination = args.destination.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()) and not args.force:
        raise SystemExit(
            f"Destination is not empty: {destination}\n"
            "Use --force to overwrite matching files, or choose a new directory."
        )

    api = KaggleApi()
    api.authenticate()
    request = ApiDownloadKernelOutputRequest()
    request.owner_slug = owner
    request.kernel_slug = slug
    request.version_number = args.version

    print(f"Downloading {args.kernel}, exact version {args.version} ...", flush=True)
    with api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.download_kernel_output(request)
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            temporary_zip = Path(tmp.name)
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                tmp.write(chunk)
                downloaded += len(chunk)
                if total:
                    print(
                        f"\r{downloaded / 1024**2:.1f}/{total / 1024**2:.1f} MiB",
                        end="",
                        flush=True,
                    )
        response.close()
    if total:
        print()

    try:
        if not zipfile.is_zipfile(temporary_zip):
            raise RuntimeError("Kaggle response is not a ZIP archive")
        with zipfile.ZipFile(temporary_zip) as archive:
            safe_extract(archive, destination)
    finally:
        temporary_zip.unlink(missing_ok=True)

    file_count = sum(path.is_file() for path in destination.rglob("*"))
    print(f"Extracted {file_count} files to {destination}")


if __name__ == "__main__":
    main()
