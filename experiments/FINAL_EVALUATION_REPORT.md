# VoiceGuard — Final Evaluation Report

- **Generated:** 2026-12-09 18:03:39 UTC
- **Backend:** `heuristic` · threshold `0.5` · device `auto`
- **Bootstrap:** n=200, seed=0, conf_threshold=None
- **torch available:** False
- **MLflow:** disabled

## Summary

| # | Experiment | Status | Calls | Critical spans | Notes |
|---|------------|:------:|------:|----------------:|-------|
| 1 | Annotation validation & leakage audit | **PASS** | — | — | — |
| 2 | E0 — AASIST clean domain validation (C0) | **SKIP** | — | — | no annotated data in /home/user/VoiceGuard/data/annotations |
| 3 | E1 — AASIST channel degradation (C0–C5) | **SKIP** | — | — | no annotated data in /home/user/VoiceGuard/data/annotations |
| 4 | E2 — ASR error propagation | **SKIP** | — | — | missing input data: /home/user/VoiceGuard/data/e2_samples.json |
| 5 | E3 — te-en vs hi-en language breakdown | **SKIP** | — | — | missing input data: /home/user/VoiceGuard/data/e3_samples.json |
| 6 | E4/E5 — 2×2 matrix, B0–B4 baselines, lead time, CIs | **SKIP** | — | — | missing input data: /home/user/VoiceGuard/data/conversations.json |

## Detailed Results

### Annotation validation & leakage audit

- **Status:** PASS
- **Runner exit code:** 0

### E0 — AASIST clean domain validation (C0)

- **Status:** SKIP
- **Reason:** no annotated data in /home/user/VoiceGuard/data/annotations

### E1 — AASIST channel degradation (C0–C5)

- **Status:** SKIP
- **Reason:** no annotated data in /home/user/VoiceGuard/data/annotations

### E2 — ASR error propagation

- **Status:** SKIP
- **Reason:** missing input data: /home/user/VoiceGuard/data/e2_samples.json

### E3 — te-en vs hi-en language breakdown

- **Status:** SKIP
- **Reason:** missing input data: /home/user/VoiceGuard/data/e3_samples.json

### E4/E5 — 2×2 matrix, B0–B4 baselines, lead time, CIs

- **Status:** SKIP
- **Reason:** missing input data: /home/user/VoiceGuard/data/conversations.json

## Skipped Experiments

The following experiments were skipped (prerequisites not met in this environment). They will run on a full GPU + data setup:

- **E0 — AASIST clean domain validation (C0)** — no annotated data in /home/user/VoiceGuard/data/annotations
- **E1 — AASIST channel degradation (C0–C5)** — no annotated data in /home/user/VoiceGuard/data/annotations
- **E2 — ASR error propagation** — missing input data: /home/user/VoiceGuard/data/e2_samples.json
- **E3 — te-en vs hi-en language breakdown** — missing input data: /home/user/VoiceGuard/data/e3_samples.json
- **E4/E5 — 2×2 matrix, B0–B4 baselines, lead time, CIs** — missing input data: /home/user/VoiceGuard/data/conversations.json

**B3 baseline note:** B3 (Genuine N-best consensus) is skipped whenever the selected ASR backend does not provide genuine N-best hypotheses. It is never fabricated — a missing N-best yields a graceful skip, not a fabricated consensus.

## Reproducing

```bash
python experiments/run_full_evaluation.py \
    --annotations-dir /home/user/VoiceGuard/data/annotations \
    --e2-input /home/user/VoiceGuard/data/e2_samples.json \
    --e3-input /home/user/VoiceGuard/data/e3_samples.json \
    --e4e5-input /home/user/VoiceGuard/data/conversations.json \
    --backend heuristic --device auto --n-boot 200
```
