#!/usr/bin/env python3
"""
Shared helpers for E2 / E3 experiments: sample loading and report writing.

A *sample* is one conversation with a human reference transcript and the
ASR hypothesis transcript, plus the ground-truth critical spans and the
expected B0 (reference) scam label.

Sample dict schema:
    {
        "id": "te-en-001",
        "language": "te-en",              # en / te-en / hi-en
        "reference": "<human transcript>",
        "hypothesis": "<asr transcript>",
        "spans": [{"span_type": ..., "text": ...}],
        "b0_is_scam": true/false,         # expected B0 decision
    }
"""

from __future__ import annotations

import json
from pathlib import Path

from models.fraud_intent.fraud_classifier import get_classifier

LANGUAGES = ["en", "te-en", "hi-en"]


def load_samples(path: str | Path) -> list[dict]:
    """Load samples from a JSON file (list of sample dicts)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of samples")
    for sample in data:
        for key in ("id", "language", "reference", "hypothesis", "spans",
                    "b0_is_scam"):
            if key not in sample:
                raise ValueError(f"sample {sample.get('id')} missing key '{key}'")
    return data


def split_by_language(samples: list[dict], languages: list[str]) -> dict[str, list[dict]]:
    """Split samples into {language: [samples]} (skips other languages)."""
    out: dict[str, list[dict]] = {lang: [] for lang in languages}
    for s in samples:
        lang = s.get("language")
        if lang in out:
            out[lang].append(s)
    return out


def run_classifier(
    samples: list[dict],
    backend: str = "heuristic",
    threshold: float = 0.5,
    classifier=None,
) -> tuple[list[bool], list[dict]]:
    """Run the same classifier on each sample's transcript.

    Returns (is_scam_list, predictions). Same classifier + threshold for
    every sample ensures B0/B1 decisions are comparable.
    """
    if classifier is None:
        classifier = get_classifier(backend, threshold=threshold)
    decisions: list[bool] = []
    preds: list[dict] = []
    for sample in samples:
        pred = classifier.predict(sample["reference"])
        decisions.append(bool(pred.is_scam))
        preds.append({
            "id": sample["id"],
            "is_scam": pred.is_scam,
            "active_labels": pred.active_labels,
            "risk_score": pred.risk_score,
            "latency_ms": pred.latency_ms,
        })
    return decisions, preds


def run_classifier_on_text(
    texts: list[str],
    backend: str = "heuristic",
    threshold: float = 0.5,
    classifier=None,
) -> list[bool]:
    """Run classifier over a list of transcripts, return is_scam list."""
    if classifier is None:
        classifier = get_classifier(backend, threshold=threshold)
    return [bool(classifier.predict(t).is_scam) for t in texts]


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def write_markdown(path: str | Path, lines: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def maybe_log_mlflow(payload: dict, experiment: str, tracking_uri: str) -> bool:
    """Log the payload to MLflow; return True on success, False otherwise."""
    try:
        import mlflow
        mlflow.set_experiment(experiment)
        mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_name="e2_e3"):
            for key, value in payload.items():
                if isinstance(value, (int, float, str, bool)) or value is None:
                    mlflow.log_param(key, value)
            mlflow.log_dict(payload, "experiment_results.json")
        return True
    except Exception:
        return False
