#!/usr/bin/env python3
"""
Download the official AASIST / AASIST-L pretrained checkpoints.

Fetches AASIST.pth and AASIST-L.pth from the official clovaai/aasist
repository into models/audio_spoof/weights/ (git-ignored).

Three strategies are tried in order:
  1. Direct download from raw.githubusercontent.com (fastest on normal
     networks).
  2. GitHub Contents API (api.github.com) base64 download - works for
     files under 1 MB and on restricted networks.
  3. Repository tarball from codeload.github.com - fallback for larger
     files whose Contents API response omits the inline content.

Each checkpoint is verified against its known byte size and torch-save zip
magic bytes ("PK\x03\x04") before being accepted.

Usage:
    python download_weights.py                       # both variants
    python download_weights.py --variant aasist-l   # one variant
    python download_weights.py --dest /path/weights --force
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import tarfile
import urllib.request
from pathlib import Path

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
REPO = "clovaai/aasist"
BRANCH = "main"

# variant -> (filename, expected byte size, direct URL, API path)
CHECKPOINTS = {
    "aasist": (
        "AASIST.pth",
        1281532,
        f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/models/weights/AASIST.pth",
        f"https://api.github.com/repos/{REPO}/contents/models/weights/AASIST.pth",
    ),
    "aasist-l": (
        "AASIST-L.pth",
        426428,
        f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/models/weights/AASIST-L.pth",
        f"https://api.github.com/repos/{REPO}/contents/models/weights/AASIST-L.pth",
    ),
}


def _verify(data: bytes, expected_size: int, name: str) -> None:
    if len(data) != expected_size:
        raise ValueError(
            f"{name}: size mismatch - got {len(data)} bytes, expected {expected_size}")
    if not data.startswith(b"PK\x03\x04"):
        raise ValueError(f"{name}: not a valid torch-save zip archive "
                         f"(missing PK\\x03\\x04 magic)")


def _download_direct(url: str, name: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "voiceguard-downloader"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def _download_api(api_url: str, name: str) -> bytes:
    req = urllib.request.Request(api_url, headers={"User-Agent": "voiceguard-downloader"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "content" not in payload or not payload["content"]:
        raise ValueError(
            f"{name}: Contents API returned no inline content "
            f"(file >= 1 MB); falling back to tarball strategy")
    return base64.b64decode(payload["content"])


def _download_tarball(name: str) -> bytes:
    """Extract a checkpoint from the repo tarball via codeload.github.com."""
    tarball_url = f"https://codeload.github.com/{REPO}/tar.gz/refs/heads/{BRANCH}"
    req = urllib.request.Request(tarball_url, headers={"User-Agent": "voiceguard-downloader"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        tar_bytes = resp.read()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            base = Path(member.name).name
            if base == name and member.isfile():
                fobj = tf.extractfile(member)
                return fobj.read()
    raise ValueError(f"{name}: not found inside repository tarball")


def download_weights(variant: str, dest_dir: Path | None = None,
                     force: bool = False) -> Path:
    """Download one checkpoint. Returns the path to the .pth file."""
    if variant not in CHECKPOINTS:
        raise ValueError(f"unknown variant '{variant}' (choose from {sorted(CHECKPOINTS)})")
    name, expected_size, direct_url, api_url = CHECKPOINTS[variant]
    dest = (dest_dir or WEIGHTS_DIR) / name
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        if dest.stat().st_size == expected_size:
            print(f"{name}: already present ({dest.stat().st_size} bytes), skipping.")
            return dest
        print(f"{name}: present but wrong size, re-downloading.")

    errors = []
    for strategy, fetch in (
        ("direct", lambda: _download_direct(direct_url, name)),
        ("github-api", lambda: _download_api(api_url, name)),
        ("tarball", lambda: _download_tarball(name)),
    ):
        try:
            data = fetch()
            _verify(data, expected_size, name)
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            print(f"{name}: downloaded via {strategy} ({len(data)} bytes) -> {dest}")
            return dest
        except Exception as exc:  # noqa: BLE001 - try next strategy, report at end
            errors.append(f"{strategy}: {exc}")
    raise RuntimeError(f"{name}: all download strategies failed:\n  " +
                       "\n  ".join(errors))


def main() -> int:
    parser = argparse.ArgumentParser(description="Download AASIST checkpoints.")
    parser.add_argument("--variant", default="both",
                        choices=["both", "aasist", "aasist-l"])
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--force", action="store_true",
                        help="re-download even if the file already exists")
    args = parser.parse_args()

    variants = ["aasist", "aasist-l"] if args.variant == "both" else [args.variant]
    try:
        for variant in variants:
            download_weights(variant, args.dest, args.force)
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
