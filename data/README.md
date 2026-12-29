# VoiceGuard — Dataset Protocol (Phase 2)

Dataset tools and templates for the 24-script pilot (scaling to 96 calls):
script generation, channel degradation (C0–C5), and 3-level annotation with
leakage auditing.

## Layout

```
data/
├── scripts_24.json                  # 24 dual-speaker scripts (6 scenarios × scam/legit × 2 languages)
├── generate_channel_variants.py     # deterministic C0–C5 degradation pipeline
├── CONSENT_TEMPLATE.md              # participant consent (recording + cloning)
├── raw_dual_track/                  # clean 16 kHz genuine recordings (git-ignored)
├── cloned/                          # TTS/VC clone recordings (git-ignored)
├── channel_degraded/{C0..C5}/       # degraded copies (WAVs git-ignored)
└── annotations/
    ├── schema.json                  # strict 3-level annotation schema
    ├── validate_annotations.py      # schema validation + leakage audit
    └── *.json                       # one annotation file per call variant
```

Raw audio stays local (git-ignored); only scripts, schemas, and tools are versioned.

## Scripts (`scripts_24.json`)

24 scripts: 6 scenarios × (scam + matched legitimate) × (te-en, hi-en).
Each script has speaker turns (`caller`/`recipient`), pre-tagged critical
spans (NEGATION, AMOUNT, IDENTITY_CLAIM, CREDENTIAL_REQUEST,
PAYMENT_REQUEST, REMOTE_ACCESS_REQUEST, URGENCY_SECRECY), and a planned
`t_harm_sec` marker for scam scripts (null for legitimate). Scenario 6
(technical support) scripts are flagged `held_out: true` — they must appear
only in the test split (template-leakage control).

## Pilot protocol: 24 calls → 96 calls

**Pilot (24 calls):** 1 speaker pair per script (24 scripts × 1 pair).
**Full (96 calls):** 4 speaker pairs per script (24 × 4 = 96).

### Step-by-step

1. **Consent.** Every participant signs `CONSENT_TEMPLATE.md` before any
   recording (separate opt-in for AI voice cloning).
2. **Setup.** Quiet room, 16 kHz mono recording (phone mic or USB mic,
   15–20 cm). Record the clean "dual-track" master.
3. **Record.** Each pair reads one script per call, alternating
   caller/recipient roles as written. One take per script per pair for the
   pilot; keep takes that are complete and intelligible.
4. **Name files.** `call_id` scheme:
   `C{scenario:02d}_{S|L}_{te|hi}_{pair_id}_{take:02d}`
   (e.g. `C01_S_te_pair01_t01`). Save genuine audio to `raw_dual_track/`,
   clones to `cloned/`.
5. **Clone (if consented).** Generate TTS/offline-VC/live-VC clones of
   consented speakers; store in `cloned/` with the same `call_id` stems.
6. **Degrade channels.**
   `python generate_channel_variants.py --priority-only` (C0–C2 first),
   then full `C0–C5` once the pilot is validated.
7. **Annotate (3 levels).** One JSON per call variant in `annotations/`,
   named `{call_id}_{channel_condition}.json`, following `schema.json`:
   call level (scenario, scam flag, speakers, audio type, split),
   turn level (timings, transcript, scam progression), critical spans
   (type, text, timings), and `first_harmful_action_sec` (`t_harm`;
   null for legitimate calls). All channel variants of a source call
   share the same `call_id` and split.
8. **Validate + audit.**
   `python annotations/validate_annotations.py`
   Enforces: schema validity, zero speaker overlap dev/test, held-out
   scripts test-only, channel variants in one split.
9. **Assign splits.** Speaker-disjoint: a speaker pair (and its members)
   appears in exactly one split. Held-out scripts (S06) go to test only.
   Keep dev/test speaker-disjoint even when scaling to 96 calls.
10. **Scale to 96.** Add pairs 02–04 per script, repeat steps 3–9.
    Re-run the audit after every batch — leakage is cheapest to fix early.

## Channel conditions

| Code | Degradation |
|---|---|
| C0 | Clean 16 kHz PCM |
| C1 | 8 kHz narrowband resample |
| C2 | G.711 mu-law round-trip (optional AMR-NB via `--amr`) |
| C3 | Opus 12 kbps round-trip |
| C4 | Additive noise at `--snr-db` (white/pink, or MUSAN via `--musan-dir`) |
| C5 | Packet loss: `--loss-rate` of 20 ms frames dropped to silence |

Degradation is deterministic (seeded); re-running with the same seed
reproduces identical outputs.

## Quality checklist (per batch)

- [ ] Consent forms signed and filed (cloning opt-in tracked per speaker)
- [ ] All 24 scripts recorded (pilot) / 96 calls (full)
- [ ] `validate_annotations.py` passes with zero errors
- [ ] No speaker overlap dev/test; held-out scripts test-only
- [ ] Channel variants of each call share one split
- [ ] `t_harm` set for scam calls, null for legitimate calls
