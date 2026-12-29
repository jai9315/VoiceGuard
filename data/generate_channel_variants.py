#!/usr/bin/env python3
"""
Generate deterministic channel-degraded variants (C0-C5) for VoiceGuard.

Takes clean 16 kHz mono WAVs from data/raw_dual_track/ and data/cloned/
and writes paired degraded copies into data/channel_degraded/{C0..C5}/:

  C0  Clean 16 kHz PCM copy
  C1  8 kHz narrowband telephone resample
  C2  G.711 mu-law round-trip (optional AMR-NB with --amr)
  C3  Opus 12 kbps round-trip
  C4  Additive noise at --snr-db (white/pink synthetic, or MUSAN if given)
  C5  Simulated packet loss (--loss-rate of 20 ms frames dropped to silence)

C0-C3 use ffmpeg; C4/C5 are pure-Python (numpy) for exact, seeded
determinism. Same seed + same input => identical output.

Usage:
    python generate_channel_variants.py                  # all conditions
    python generate_channel_variants.py --priority-only  # C0, C1, C2 only
    python generate_channel_variants.py --only C4,C5 --snr-db 10 --loss-rate 0.1
    python generate_channel_variants.py --musan-dir /path/to/musan --overwrite

Output filenames are prefixed with the source dir to avoid collisions:
    raw_dual_track__call_001.wav, cloned__call_001.wav
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import wave
import zlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
ALL_CONDITIONS = ["C0", "C1", "C2", "C3", "C4", "C5"]
PRIORITY_CONDITIONS = ["C0", "C1", "C2"]
FFMPEG_CONDITIONS = {"C0", "C1", "C2", "C3"}


def run_ffmpeg(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def ffmpeg_has_encoder(name: str) -> bool:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                         capture_output=True, text=True)
    return name in out.stdout


# --- pure-Python helpers (C4/C5) -------------------------------------------

def read_pcm16(path: Path):
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        rate = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    return samples, rate


def write_pcm16(path: Path, samples, rate: int) -> None:
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


def resample(samples, src_rate: int, dst_rate: int):
    import numpy as np

    if src_rate == dst_rate or len(samples) == 0:
        return samples
    n_new = max(1, int(len(samples) * dst_rate / src_rate))
    x_old = np.linspace(0.0, 1.0, len(samples))
    x_new = np.linspace(0.0, 1.0, n_new)
    return np.interp(x_new, x_old, samples)


def pink_noise(n: int, rng):
    import numpy as np

    white = rng.standard_normal(n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n)
    if len(freqs) > 1:
        freqs[0] = freqs[1]
    spectrum = spectrum / np.sqrt(freqs)
    return np.fft.irfft(spectrum, n)


def load_musan_noise(musan_dir: Path, n: int, rng):
    """Concatenate MUSAN noise wavs (cycled) to length n at 16 kHz."""
    import numpy as np

    files = sorted(musan_dir.glob("*.wav"))
    if not files:
        return None
    chunks, total, idx = [], 0, 0
    while total < n:
        samples, rate = read_pcm16(files[idx % len(files)])
        samples = resample(samples, rate, 16000)
        chunks.append(samples)
        total += len(samples)
        idx += 1
    noise = np.concatenate(chunks)
    if len(noise) > n:
        start = int(rng.integers(0, len(noise) - n + 1))
        noise = noise[start:start + n]
    return noise


def add_noise(src: Path, dst: Path, snr_db: float, noise_type: str,
              musan_dir: Path | None, seed: int) -> None:
    import numpy as np

    rng = np.random.default_rng(seed)
    samples, rate = read_pcm16(src)
    samples = resample(samples, rate, 16000)
    n = len(samples)

    noise = None
    if musan_dir is not None and musan_dir.exists():
        noise = load_musan_noise(musan_dir, n, rng)
    if noise is None:
        noise = pink_noise(n, rng) if noise_type == "pink" else rng.standard_normal(n)

    signal_rms = float(np.sqrt(np.mean(samples ** 2))) or 1e-9
    noise_rms = float(np.sqrt(np.mean(noise ** 2))) or 1e-9
    target_noise_rms = signal_rms / (10 ** (snr_db / 20.0))
    noise = noise * (target_noise_rms / noise_rms)
    write_pcm16(dst, samples + noise, 16000)


def packet_loss(src: Path, dst: Path, loss_rate: float, seed: int) -> tuple[int, int]:
    import numpy as np

    rng = np.random.default_rng(seed)
    samples, rate = read_pcm16(src)
    samples = resample(samples, rate, 16000)
    frame = int(0.020 * 16000)  # 20 ms @ 16 kHz = 320 samples
    n_frames = int(np.ceil(len(samples) / frame)) if len(samples) else 0
    out = samples.copy()
    dropped = 0
    for i in range(n_frames):
        if rng.random() < loss_rate:
            out[i * frame:(i + 1) * frame] = 0.0
            dropped += 1
    write_pcm16(dst, out, 16000)
    return dropped, n_frames


# --- ffmpeg conditions (C0-C3) ----------------------------------------------

def convert_c0(src: Path, dst: Path) -> None:
    run_ffmpeg(["-i", str(src), "-ar", "16000", "-ac", "1",
                "-acodec", "pcm_s16le", str(dst)])


def convert_c1(src: Path, dst: Path) -> None:
    run_ffmpeg(["-i", str(src), "-ar", "8000", "-ac", "1",
                "-acodec", "pcm_s16le", str(dst)])


def convert_c2(src: Path, dst: Path, use_amr: bool) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "stage.wav"
        if use_amr:
            run_ffmpeg(["-i", str(src), "-ar", "8000", "-ac", "1",
                        "-c:a", "libopencore_amrnb", "-b:a", "12.2k", str(tmp)])
        else:
            run_ffmpeg(["-i", str(src), "-ar", "8000", "-ac", "1",
                        "-acodec", "pcm_mulaw", str(tmp)])
        run_ffmpeg(["-i", str(tmp), "-acodec", "pcm_s16le", str(dst)])


def convert_c3(src: Path, dst: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "stage.opus"
        run_ffmpeg(["-i", str(src), "-ar", "16000", "-ac", "1",
                    "-c:a", "libopus", "-b:a", "12k", str(tmp)])
        run_ffmpeg(["-i", str(tmp), "-ar", "16000", "-ac", "1",
                    "-acodec", "pcm_s16le", str(dst)])


# --- main --------------------------------------------------------------------

def file_seed(base_seed: int, stem: str) -> int:
    """Deterministic per-file seed (stable across runs, unlike hash())."""
    return base_seed + zlib.crc32(stem.encode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate channel variants C0-C5.")
    parser.add_argument("--input-dirs", default="raw_dual_track,cloned",
                        help="comma-separated input dirs (relative to data/)")
    parser.add_argument("--output-dir", type=Path, default=BASE / "channel_degraded")
    parser.add_argument("--priority-only", action="store_true",
                        help="run only C0, C1, C2")
    parser.add_argument("--only", default=None,
                        help="comma-separated conditions, e.g. C0,C1 (overrides --priority-only)")
    parser.add_argument("--snr-db", type=float, default=15.0)
    parser.add_argument("--noise-type", choices=["white", "pink"], default="white")
    parser.add_argument("--musan-dir", type=Path, default=None)
    parser.add_argument("--loss-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amr", action="store_true",
                        help="use AMR-NB round-trip for C2 instead of G.711 mu-law")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.only:
        conditions = [c.strip().upper() for c in args.only.split(",") if c.strip()]
        unknown = [c for c in conditions if c not in ALL_CONDITIONS]
        if unknown:
            print(f"ERROR: unknown conditions {unknown} (valid: {ALL_CONDITIONS})",
                  file=sys.stderr)
            return 2
    elif args.priority_only:
        conditions = list(PRIORITY_CONDITIONS)
    else:
        conditions = list(ALL_CONDITIONS)

    if set(conditions) & FFMPEG_CONDITIONS and not shutil.which("ffmpeg"):
        print("ERROR: ffmpeg not found on PATH (required for C0-C3). "
              "Install from https://ffmpeg.org/download.html", file=sys.stderr)
        return 2
    if set(conditions) & {"C4", "C5"}:
        try:
            import numpy  # noqa: F401
        except ImportError:
            print("ERROR: numpy not installed (required for C4/C5)", file=sys.stderr)
            return 2

    use_amr = args.amr
    if use_amr and "C2" in conditions and not ffmpeg_has_encoder("libopencore_amrnb"):
        print("WARN: libopencore_amrnb encoder not found - C2 will use G.711 mu-law")
        use_amr = False
    if "C3" in conditions and not ffmpeg_has_encoder("libopus"):
        print("WARN: libopus encoder not found - C3 will be skipped")
        conditions.remove("C3")

    input_dirs = [BASE / d.strip() for d in args.input_dirs.split(",") if d.strip()]
    for cond in conditions:
        (args.output_dir / cond).mkdir(parents=True, exist_ok=True)

    counts = {c: {"ok": 0, "skipped": 0, "failed": 0} for c in conditions}
    for in_dir in input_dirs:
        if not in_dir.exists():
            print(f"WARN: input dir not found: {in_dir}")
            continue
        for src in sorted(in_dir.glob("*.wav")):
            out_name = f"{in_dir.name}__{src.stem}.wav"
            seed = file_seed(args.seed, out_name)
            for cond in conditions:
                dst = args.output_dir / cond / out_name
                if dst.exists() and not args.overwrite:
                    counts[cond]["skipped"] += 1
                    continue
                try:
                    if cond == "C0":
                        convert_c0(src, dst)
                    elif cond == "C1":
                        convert_c1(src, dst)
                    elif cond == "C2":
                        convert_c2(src, dst, use_amr)
                    elif cond == "C3":
                        convert_c3(src, dst)
                    elif cond == "C4":
                        add_noise(src, dst, args.snr_db, args.noise_type,
                                  args.musan_dir, seed)
                    elif cond == "C5":
                        packet_loss(src, dst, args.loss_rate, seed)
                    counts[cond]["ok"] += 1
                except (subprocess.CalledProcessError, OSError, wave.Error) as exc:
                    counts[cond]["failed"] += 1
                    print(f"  FAILED {cond} {out_name}: {exc}")

    print("\nSummary:")
    for cond in conditions:
        c = counts[cond]
        print(f"  {cond}: {c['ok']} written, {c['skipped']} skipped, {c['failed']} failed")
    failed = sum(c["failed"] for c in counts.values())
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
