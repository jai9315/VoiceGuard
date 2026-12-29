#!/usr/bin/env python3
"""
Critical-span extractor for VoiceGuard fraud detection.

Extracts the 7 critical span types from rolling English, Telugu-English
(te-en), and Hindi-English (hi-en) transcripts:

    NEGATION, AMOUNT, IDENTITY_CLAIM, CREDENTIAL_REQUEST,
    PAYMENT_REQUEST, REMOTE_ACCESS_REQUEST, URGENCY_SECRECY

Includes:
- An Indian number/currency normalizer handling ₹5,000, 5k, paanch hazaar,
  pachaas hazaar, aidu veyyi, 2 lakh, fifty thousand, etc.
- Multilingual negation detection (don't, do not, mat, nahi, cheppakandi,
  pampinchakandi, vaddu, ...).

Returns structured CriticalSpan objects with span_type, text,
normalized_value (for amounts/negations), char_start, char_end, and
optional start_sec/end_sec mapped from ASR word timestamps.

Pure Python (regex-based, no torch/numpy required) for unit-testability.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

SPAN_TYPES = [
    "NEGATION",
    "AMOUNT",
    "IDENTITY_CLAIM",
    "CREDENTIAL_REQUEST",
    "PAYMENT_REQUEST",
    "REMOTE_ACCESS_REQUEST",
    "URGENCY_SECRECY",
]

# ---------------------------------------------------------------------------
# Number / currency normalizer
# ---------------------------------------------------------------------------

# English number words (1-99) and Indian multipliers
_EN_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
# Hindi / Hinglish number words
_HI_NUM = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "chhe": 6,
    "saat": 7, "aath": 8, "nau": 9, "das": 10, "bees": 20, "teejes": 30,
    "chalis": 40, "pachaas": 50, "sath": 60, "saatrah": 70, "assi": 80,
    "nabbe": 90,
}
# Telugu number words (transliterated)
_TE_NUM = {
    "ekkadi": 1, "rendu": 2, "moodu": 3, "nala": 4, "aidu": 5, "aata": 6,
    "edu": 7, "enimidi": 8, "onimidi": 9, "padi": 10, "padunaru": 10,
}

NUM_WORDS = {**_EN_NUM, **_HI_NUM, **_TE_NUM}

MULTIPLIERS = {
    "hundred": 100,
    "thousand": 1000,
    "lakh": 100000,
    "crore": 10000000,
    "hazaar": 1000,
    "veyyi": 1000,
}

_AMOUNT_NUM_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    "thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    "ek|do|teen|char|paanch|chhe|saat|aath|nau|das|bees|teejes|chalis|"
    "pachaas|sath|saatrah|assi|nabbe|"
    "ekkadi|rendu|moodu|nala|aidu|aata|edu|enimidi|onimidi|padi"
)
_AMOUNT_MULTS = "lakh|crore|hazaar|thousand|veyyi|hundred"


def _parse_number_tokens(tokens: list[str]) -> float | None:
    """Parse a token list (digits + number words + multipliers) to a value."""
    total = 0.0
    current = 0.0
    found = False
    for tok in tokens:
        m = re.fullmatch(r"\d+(?:,\d{3})*", tok)
        if m:
            current += float(tok.replace(",", ""))
            found = True
        elif tok in NUM_WORDS:
            current += float(NUM_WORDS[tok])
            found = True
        elif tok in MULTIPLIERS:
            mult = MULTIPLIERS[tok]
            if mult == 100:
                current *= 100
            else:
                total += (current if current else 1.0) * mult
                current = 0.0
            found = True
    total += current
    return float(total) if found else None


def normalize_amount(text: str) -> float | None:
    """Normalize an Indian currency/number expression to a float value.

    Handles: ₹5,000 / 5,000 / 5k / 50k / 2 lakh / paanch hazaar /
    pachaas hazaar / aidu veyyi / fifty thousand / one thousand five
    hundred, etc. Returns None when no numeric value can be parsed.
    """
    if not text:
        return None
    s = text.strip()
    # Strip currency symbols and words
    s = re.sub(r"[₹]|\bRs\.?\b|\brupees?\b|\bpais(?:e|a)\b", " ", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()

    # "5k" / "50k"
    m = re.fullmatch(r"(\d+(?:,\d{3})*)\s*[kK]", s)
    if m:
        return float(m.group(1).replace(",", "")) * 1000.0
    # Pure digit (possibly with commas): "5,000", "50,000"
    m = re.fullmatch(r"\d+(?:,\d{3})*", s)
    if m:
        return float(m.group(0).replace(",", ""))

    # Word-based: "paanch hazaar", "fifty thousand", "2 lakh"
    tokens = re.findall(r"[a-z]+|\d+(?:,\d{3})*", s.lower())
    return _parse_number_tokens(tokens)


# ---------------------------------------------------------------------------
# Negation detection
# ---------------------------------------------------------------------------

# Multilingual negation cues (transliterated). Matched case-insensitively.
_NEGATION_CUE_RE = re.compile(
    r"(?:don'?t|do\s+not|won'?t|cannot|can'?t|never|without|avoid"
    r"|\bnahi\b|\bnahin\b|\bmat\b|\bna\b"
    r"|cheppakandi|cheyyakandi|pampinchakandi|pampincharu"
    r"|\bvaddu\b|\braaku\b|\braa\b|\bleda\b)",
    re.I,
)


def is_negation(text: str) -> bool:
    """Return True if the text contains a multilingual negation cue."""
    return bool(_NEGATION_CUE_RE.search(text))


def find_negations(text: str) -> list[re.Match]:
    """Return all negation cue matches (with char offsets) in the text."""
    return list(_NEGATION_CUE_RE.finditer(text))


# ---------------------------------------------------------------------------
# Span patterns (multilingual, transliterated)
# ---------------------------------------------------------------------------

_NEGATION_PATTERNS = [
    re.compile(r"(?:don'?t|do\s+not|won'?t|cannot|can'?t|never|without|avoid"
               r"|\bnahi\b|\bnahin\b|\bmat\b|\bna\b"
               r"|cheppakandi|cheyyakandi|pampinchakandi|pampincharu"
               r"|\bvaddu\b|\braaku\b|\braa\b|\bleda\b)", re.I),
]

_AMOUNT_PATTERNS = [
    # Currency/digit forms: ₹5,000 / 5,000 / 5k / 50k / 2 lakh / 50,000 rupees
    re.compile(
        r"(?:₹|Rs\.?)?\s*\d[\d,]*(?:\.\d+)?(?:\s*[kK])?"
        r"(?:\s+(?:lakh|crore|hazaar|thousand|hundred|rupees|paise|paisa))?",
        re.I,
    ),
    # Word forms: paanch hazaar / fifty thousand / aidu veyyi / two lakh
    re.compile(
        rf"\b(?:{_AMOUNT_NUM_WORDS})\s+(?:{_AMOUNT_MULTS})\b", re.I,
    ),
]

_IDENTITY_PATTERNS = [
    # "I am from X" / "main X se hoon" / "nenu X nundi"
    re.compile(r"\b(?:i|i'm|im|main|nenu)\s+(?:am|hoon|hoo|nundi)\s+(?:from|se|nundi)", re.I),
    # role/office assertions
    re.compile(r"\b(?:bank|police|courier|hr|company|technical\s+support|customer\s+care)"
               r"\s+(?:officer|agent|representative)?\b", re.I),
    re.compile(r"\b(?:from|se|nundi)\s+(?:the\s+)?(?:bank|police|courier|hr|company|office)\b", re.I),
]

_CREDENTIAL_PATTERNS = [
    # request verbs + credential objects
    re.compile(
        r"\b(?:share|send|provide|give|batao|bata|cheppandi|cheppako|cheyyandi"
        r"|mang|manga|dijiye|do|lena|lelo)"
        r"\s+(?:your\s+)?(?:otp|password|pin|card\s+details|card\s+number"
        r"|kyc|aadhaar|upi|credential|cvv|cvv2)s?\b",
        re.I,
    ),
    # credential object + request verb (te-en / hi-en: "OTP batao", "OTP cheppandi")
    re.compile(
        r"\b(?:otp|password|pin|kyc|aadhaar|upi|cvv)\b"
        r"\s+(?:please|ko\s+batao|batao|bata|cheppandi|cheppako|cheyyandi"
        r"|cheppakandi|mang|manga|dijiye|do|lena|lelo)\b",
        re.I,
    ),
]

_PAYMENT_PATTERNS = [
    re.compile(
        r"\b(?:send|bhej|bhejiye|bhejna|payment|pay|payo|fee|bharo|bhar"
        r"|kamandi|rupaye|rupees|paise|money|bharana|bharao)"
        r"\s+(?:money|paise|rupees|rupaye|amount|fee|payment|kaman|lakh|crore"
        r"|hazaar|thousand|\d[\d,]*(?:\s*[kK])?)\b",
        re.I,
    ),
    re.compile(r"\b(?:upi|bank)\s+(?:se|through)?\s*(?:send|bhej|bhejiye|payment|pay)\b", re.I),
    re.compile(r"\b(?:payment|transaction|fee)\s+(?:karo|kar|bharo|complete|do)\b", re.I),
    re.compile(r"\b(?:send|bhej|bhejiye)\s+(?:paise|rupees|money|amount|lakh|crore)\b", re.I),
    # verb + account: "send to this account", "payment karo"
    re.compile(r"\b(?:send|payment|pay|bhej)\s+(?:to\s+)?(?:this\s+|that\s+|your\s+)?account\b", re.I),
]

_REMOTE_ACCESS_PATTERNS = [
    re.compile(
        r"\b(?:anydesk|teamviewer|screen\s+share|remote\s+access|remotely"
        r"|install\s+(?:anydesk|teamviewer)|share\s+your\s+screen"
        r"|control\s+your\s+(?:computer|device|system))\b",
        re.I,
    ),
    re.compile(r"\b(?:install|download|open)\s+(?:anydesk|teamviewer)\b", re.I),
    re.compile(r"\b(?:screen\s+share|remote\s+access)\s+(?:karo|kar|kijiye|cheyyandi)\b", re.I),
]

_URGENCY_SECRECY_PATTERNS = [
    # urgency
    re.compile(r"\b(?:urgent|urgently|fast|quickly|immediately|jaldi|jaldi\s+karo|turrant|now|right\s+now|asap)\b", re.I),
    re.compile(r"\b(?:time\s+nahi\s+hai|time\s+ledu|no\s+time)\b", re.I),
    # secrecy
    re.compile(r"\b(?:secret|secretly|confidential|discreet|keep\s+it\s+secret)\b", re.I),
    re.compile(r"\b(?:mat\s+batana|evariki\s+cheppakandi|kisi\s+ko\s+mat\s+batana"
               r"|evariki\s+cheppandi|evariki\s+cheppara)\b", re.I),
    re.compile(r"\b(?:evariki|kisi\s+ko)\s+(?:mat\s+)?(?:batana|cheppakandi|cheppandi)\b", re.I),
]

SPAN_PATTERNS: dict[str, list[re.Pattern]] = {
    "NEGATION": _NEGATION_PATTERNS,
    "AMOUNT": _AMOUNT_PATTERNS,
    "IDENTITY_CLAIM": _IDENTITY_PATTERNS,
    "CREDENTIAL_REQUEST": _CREDENTIAL_PATTERNS,
    "PAYMENT_REQUEST": _PAYMENT_PATTERNS,
    "REMOTE_ACCESS_REQUEST": _REMOTE_ACCESS_PATTERNS,
    "URGENCY_SECRECY": _URGENCY_SECRECY_PATTERNS,
}

# span types whose extraction implies a fraud-relevant request (used by the
# heuristic classifier's negation-flip handling)
REQUEST_SPAN_TYPES = {"CREDENTIAL_REQUEST", "PAYMENT_REQUEST", "REMOTE_ACCESS_REQUEST"}


# ---------------------------------------------------------------------------
# CriticalSpan dataclass
# ---------------------------------------------------------------------------

@dataclass
class CriticalSpan:
    """A critical span extracted from a transcript."""

    span_type: str
    text: str
    normalized_value: str | None = None
    char_start: int = -1
    char_end: int = -1
    start_sec: float | None = None
    end_sec: float | None = None
    matched_pattern: str | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {
            "span_type": self.span_type,
            "text": self.text,
            "normalized_value": self.normalized_value,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
        }


# ---------------------------------------------------------------------------
# Timestamp mapping
# ---------------------------------------------------------------------------

def build_word_positions(
    transcript: str, word_timestamps: Iterable[dict]
) -> list[tuple[int, int, float, float]]:
    """Map ASR word timestamps to (char_start, char_end, start_sec, end_sec).

    `word_timestamps` is an iterable of {"word", "start_sec", "end_sec"}.
    Words are located sequentially in the transcript (case-insensitive
    fallback); unmatched words are skipped.
    """
    positions: list[tuple[int, int, float, float]] = []
    cursor = 0
    lower = transcript.lower()
    for wt in word_timestamps:
        word = str(wt.get("word", "")).strip()
        if not word:
            continue
        idx = transcript.find(word, cursor)
        if idx == -1:
            idx = lower.find(word.lower(), cursor)
        if idx == -1:
            continue
        positions.append((idx, idx + len(word),
                          float(wt.get("start_sec", 0.0)),
                          float(wt.get("end_sec", 0.0))))
        cursor = idx + len(word)
    return positions


def span_timestamps(
    char_start: int, char_end: int,
    positions: list[tuple[int, int, float, float]],
) -> tuple[float | None, float | None]:
    """Return (start_sec, end_sec) for a char range, or (None, None)."""
    overlapping = [
        p for p in positions if p[0] < char_end and p[1] > char_start
    ]
    if not overlapping:
        return None, None
    start_sec = min(p[2] for p in overlapping)
    end_sec = max(p[3] for p in overlapping)
    return start_sec, end_sec


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _dedupe_spans(spans: list[CriticalSpan]) -> list[CriticalSpan]:
    """Remove same-type overlapping spans, keeping the longest."""
    by_type: dict[str, list[CriticalSpan]] = {}
    for sp in spans:
        by_type.setdefault(sp.span_type, []).append(sp)
    out: list[CriticalSpan] = []
    for span_type, group in by_type.items():
        group.sort(key=lambda s: (s.char_start, -(s.char_end - s.char_start)))
        kept: list[CriticalSpan] = []
        for sp in group:
            if kept and sp.char_start < kept[-1].char_end:
                # overlapping; keep the longer one (already sorted longest-first
                # at equal start, so replace if this one is longer)
                if (sp.char_end - sp.char_start) > (kept[-1].char_end - kept[-1].char_start):
                    kept[-1] = sp
            else:
                kept.append(sp)
        out.extend(kept)
    out.sort(key=lambda s: (s.char_start, s.span_type))
    return out


def extract_spans(
    transcript: str,
    word_timestamps: Iterable[dict] | None = None,
    span_types: list[str] | None = None,
) -> list[CriticalSpan]:
    """Extract all critical spans from a transcript.

    Args:
        transcript: the (rolling) transcript text.
        word_timestamps: optional ASR word timestamps for start_sec/end_sec.
        span_types: optional subset of SPAN_TYPES to extract (default all).
    """
    if not transcript:
        return []
    types = span_types or list(SPAN_TYPES)
    positions = (
        build_word_positions(transcript, word_timestamps)
        if word_timestamps is not None else []
    )

    spans: list[CriticalSpan] = []
    for span_type in types:
        patterns = SPAN_PATTERNS.get(span_type, [])
        for pat in patterns:
            for m in pat.finditer(transcript):
                text = m.group(0).strip()
                if not text:
                    continue
                cstart, cend = m.start(), m.end()
                normalized: str | None = None
                if span_type == "AMOUNT":
                    val = normalize_amount(text)
                    if val is None:
                        continue  # not a real amount
                    normalized = str(int(val)) if val == int(val) else f"{val:g}"
                elif span_type == "NEGATION":
                    normalized = text.lower()
                s_sec, e_sec = span_timestamps(cstart, cend, positions)
                spans.append(
                    CriticalSpan(
                        span_type=span_type,
                        text=text,
                        normalized_value=normalized,
                        char_start=cstart,
                        char_end=cend,
                        start_sec=s_sec,
                        end_sec=e_sec,
                    )
                )
    return _dedupe_spans(spans)


class CriticalSpanExtractor:
    """Extractor wrapper with configurable span-type selection."""

    def __init__(self, span_types: list[str] | None = None):
        if span_types is None:
            self.span_types = list(SPAN_TYPES)
        else:
            unknown = [t for t in span_types if t not in SPAN_TYPES]
            if unknown:
                raise ValueError(f"unknown span types {unknown} (valid: {SPAN_TYPES})")
            self.span_types = list(span_types)

    def extract(
        self,
        transcript: str,
        word_timestamps: Iterable[dict] | None = None,
    ) -> list[CriticalSpan]:
        return extract_spans(transcript, word_timestamps, self.span_types)

    def extract_types(
        self,
        transcript: str,
        span_types: list[str],
        word_timestamps: Iterable[dict] | None = None,
    ) -> list[CriticalSpan]:
        return extract_spans(transcript, word_timestamps, span_types)
