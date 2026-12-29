#!/usr/bin/env python3
"""
Shared data loading for VoiceGuard E0/E1 audio-authenticity experiments.

Reads call metadata from data/annotations/*.json (one file per call
variant, per the Phase 2 schema) and resolves the corresponding audio
files on disk.

Audio layout (from the Phase 2 dataset protocol):
- Clean recordings: data/raw_dual_track/{call_id}.wav (genuine) and
  data/cloned/{call_id}.wav (tts_clone / offline_vc / live_vc).
- Degraded copies: data/channel_degraded/{C0..C5}/{source}__{call_id}.wav
  (source is "raw_dual_track" or "cloned", as written by
  generate_channel_variants.py).

C0 annotations resolve to the raw source directories; C1-C5 resolve to
channel_degraded. Missing files are reported and skipped, not fatal.
"""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE.parents[1] / "data"
ANNOTATIONS_DIR = DATA_DIR / "annotations"
CHANNEL_DIR = DATA_DIR / "channel_degraded"
RAW_DIR = DATA_DIR / "raw_dual_track"
CLONED_DIR = DATA_DIR / "cloned"

# audio_type -> source directory name (resolved relative to the data root
# at call time, so the loader stays correct when DATA_DIR is overridden)
SOURCE_DIR_NAMES = {
    "genuine": "raw_dual_track",
    "tts_clone": "cloned",
    "offline_vc": "cloned",
    "live_vc": "cloned",
}


def load_annotations(annotations_dir: Path | None = None) -> list[dict]:
    """Load every annotation JSON (skips schema.json and invalid files)."""
    directory = annotations_dir or ANNOTATIONS_DIR
    if not directory.exists():
        return []
    records = []
    for path in sorted(directory.glob("*.json")):
        if path.name == "schema.json":
            continue
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"WARN: skipping unreadable annotation {path.name}: {exc}")
    return records


def resolve_audio_path(ann: dict, data_dir: Path | None = None) -> Path | None:
    """Resolve the audio file for a call annotation, or None if absent."""
    data = data_dir or DATA_DIR
    call_id = ann.get("call_id", "")
    condition = ann.get("channel_condition", "C0")
    audio_type = ann.get("audio_type", "genuine")
    source_name = SOURCE_DIR_NAMES.get(audio_type, "raw_dual_track")

    if condition == "C0":
        candidates = [data / source_name / f"{call_id}.wav"]
    else:
        candidates = [
            data / "channel_degraded" / condition / f"{source_name}__{call_id}.wav",
            data / "channel_degraded" / condition / f"{call_id}.wav",
        ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def group_by_call(anns: list[dict]) -> dict[str, list[dict]]:
    """Group annotations by call_id (all channel variants of a source)."""
    out: dict[str, list[dict]] = {}
    for ann in anns:
        out.setdefault(ann.get("call_id", ""), []).append(ann)
    return out


def iter_channel_sets(anns: list[dict]) -> dict[str, list[str]]:
    """call_id -> sorted list of channel conditions present for that call."""
    return {
        call_id: sorted(a.get("channel_condition", "C0") for a in group)
        for call_id, group in group_by_call(anns).items()
    }
