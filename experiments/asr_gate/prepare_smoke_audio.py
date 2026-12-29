#!/usr/bin/env python3
"""
Prepare paired clean/telephone audio for the ASR feasibility gate.

Reads 16 kHz mono WAVs from audio_clean/ (one per prompt ID in
smoke_prompts.json) and uses ffmpeg to generate 8 kHz narrowband WAVs
in audio_8khz/, so clean vs. telephone conditions can be compared
identically. With --mulaw, also writes a G.711 mu-law encode/decode
round-trip version to audio_mulaw/.

Usage:
    python prepare_smoke_audio.py            # clean -> 8 kHz
    python prepare_smoke_audio.py --mulaw    # also mu-law round-trip
    python prepare_smoke_audio.py --overwrite

Requires ffmpeg on PATH (https://ffmpeg.org/download.html).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load_prompt_ids(prompts_path: Path) -> list[str]:
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    return [p["id"] for p in prompts]


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def probe(path: Path) -> tuple[int | None, int | None]:
    """Return (sample_rate, channels) via ffprobe, or (None, None)."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None, None
    out = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
    try:
        return int(lines[0]), int(lines[1])
    except (IndexError, ValueError):
        return None, None


def convert_8khz(src: Path, dst: Path) -> None:
    run_ffmpeg(["-i", str(src), "-ar", "8000", "-ac", "1",
                "-acodec", "pcm_s16le", str(dst)])


def convert_mulaw(src: Path, dst: Path) -> None:
    """G.711 mu-law encode -> decode round-trip at 8 kHz."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        run_ffmpeg(["-i", str(src), "-ar", "8000", "-ac", "1",
                    "-acodec", "pcm_mulaw", str(tmp_path)])
        run_ffmpeg(["-i", str(tmp_path), "-acodec", "pcm_s16le", str(dst)])
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare paired clean/telephone audio for the ASR gate.")
    parser.add_argument("--prompts", type=Path, default=BASE / "smoke_prompts.json")
    parser.add_argument("--clean-dir", type=Path, default=BASE / "audio_clean")
    parser.add_argument("--out-dir", type=Path, default=BASE / "audio_8khz")
    parser.add_argument("--mulaw", action="store_true",
                        help="also write G.711 mu-law round-trip WAVs to audio_mulaw/")
    parser.add_argument("--overwrite", action="store_true",
                        help="re-convert files that already exist")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found on PATH. "
              "Install it from https://ffmpeg.org/download.html", file=sys.stderr)
        return 2

    ids = load_prompt_ids(args.prompts)
    mulaw_dir = BASE / "audio_mulaw"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mulaw:
        mulaw_dir.mkdir(parents=True, exist_ok=True)

    converted = skipped = failed = missing = 0
    for pid in ids:
        src = args.clean_dir / f"{pid}.wav"
        if not src.exists():
            print(f"  MISSING  {src.name} (record it in audio_clean/)")
            missing += 1
            continue
        rate, _ch = probe(src)
        if rate is not None and rate != 16000:
            print(f"  WARN     {src.name} is {rate} Hz (expected 16000) - converting anyway")

        dst = args.out_dir / f"{pid}.wav"
        if dst.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            convert_8khz(src, dst)
            converted += 1
            print(f"  OK       {pid}.wav -> audio_8khz/")
            if args.mulaw:
                convert_mulaw(src, mulaw_dir / f"{pid}.wav")
        except subprocess.CalledProcessError as exc:
            failed += 1
            print(f"  FAILED   {pid}.wav: ffmpeg exited {exc.returncode}")

    print(f"\nDone: {converted} converted, {skipped} skipped (exists), "
          f"{missing} missing input, {failed} failed.")
    if missing:
        print("Record the missing clips in audio_clean/ (see README.md), then re-run.")
    return 1 if (failed or missing) else 0


if __name__ == "__main__":
    raise SystemExit(main())
