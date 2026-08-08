"""Unicode script detection for the writing systems used by Indian languages.

Why this exists
---------------
Two independent needs in this project depend on knowing which script a character
belongs to:

1. **Corpus validation.** Web-scraped "Hindi" corpora routinely contain English
   sentences, transliterated Hindi in Latin script, and boilerplate. Measuring
   the tokenization tax on text that is secretly half English understates the tax.
   We therefore reject sentences whose dominant script is not the expected one.

2. **Byte-vs-character accounting.** Indic scripts sit in the 3-byte range of
   UTF-8 while ASCII sits in the 1-byte range. Any metric expressed per *byte*
   is therefore structurally biased against Indic text, and any metric expressed
   per *character* is not. We need both, clearly labelled, to separate "this
   tokenizer is bad at Hindi" from "UTF-8 is verbose for Devanagari". See
   :mod:`tokfair.metrics.core`.

We use explicit codepoint ranges rather than :mod:`unicodedata` because Python's
``unicodedata`` exposes *category* (Lo, Mn, ...) but not *script*, and pulling in
a full ICU dependency for a dozen ranges is not worth it.

Ranges follow Unicode 15.1. Each script includes its combining marks and digits,
because in Indic scripts these are inseparable from the base text: stripping
them would silently change measured character counts.
"""

from __future__ import annotations

import unicodedata
from bisect import bisect_right
from dataclasses import dataclass

__all__ = [
    "Script",
    "SCRIPTS",
    "script_of",
    "script_histogram",
    "dominant_script",
    "is_predominantly",
    "utf8_bytes_per_char",
]


@dataclass(frozen=True)
class Script:
    """A writing system, identified by its ISO 15924 four-letter code."""

    code: str  # ISO 15924, e.g. "Deva"
    name: str  # human-readable, e.g. "Devanagari"
    ranges: tuple[tuple[int, int], ...]  # inclusive codepoint ranges
    # Indic scripts are abugidas: a "character" as a reader perceives it is a
    # cluster (consonant + matras + virama). Token/char metrics that ignore this
    # overcount. We flag it so metrics can optionally use grapheme clusters.
    is_abugida: bool = False
    notes: str = ""

    def contains(self, cp: int) -> bool:
        for lo, hi in self.ranges:
            if lo <= cp <= hi:
                return True
        return False


# ---------------------------------------------------------------------------
# Script table
# ---------------------------------------------------------------------------
# Ordering does not matter; lookup is via a flattened sorted index built below.

SCRIPTS: dict[str, Script] = {
    s.code: s
    for s in [
        Script(
            code="Latn",
            name="Latin",
            ranges=((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF)),
            notes="Reference script. English is the baseline every ratio is measured against.",
        ),
        Script(
            code="Deva",
            name="Devanagari",
            ranges=(
                (0x0900, 0x097F),
                (0xA8E0, 0xA8FF),  # Devanagari Extended (vedic accents)
                (0x11B00, 0x11B5F),  # Devanagari Extended-A
            ),
            is_abugida=True,
            notes="Hindi, Marathi, Nepali, Sanskrit, Konkani, Maithili, Bodo, Dogri. "
            "The single highest-leverage script: shared by ~600M speakers, so "
            "cross-language subword sharing should pay off here more than anywhere.",
        ),
        Script(
            code="Beng",
            name="Bengali",
            ranges=((0x0980, 0x09FF),),
            is_abugida=True,
            notes="Bengali, Assamese, Manipuri (Bengali orthography).",
        ),
        Script(
            code="Guru",
            name="Gurmukhi",
            ranges=((0x0A00, 0x0A7F),),
            is_abugida=True,
            notes="Punjabi.",
        ),
        Script(
            code="Gujr",
            name="Gujarati",
            ranges=((0x0A80, 0x0AFF),),
            is_abugida=True,
        ),
        Script(
            code="Orya",
            name="Odia",
            ranges=((0x0B00, 0x0B7F),),
            is_abugida=True,
        ),
        Script(
            code="Taml",
            name="Tamil",
            ranges=((0x0B80, 0x0BFF), (0x11FC0, 0x11FFF)),
            is_abugida=True,
            notes="Unusually small consonant inventory but heavy agglutination, "
            "so word-level fertility is dominated by suffix stacking.",
        ),
        Script(
            code="Telu",
            name="Telugu",
            ranges=((0x0C00, 0x0C7F),),
            is_abugida=True,
        ),
        Script(
            code="Knda",
            name="Kannada",
            ranges=((0x0C80, 0x0CFF),),
            is_abugida=True,
        ),
        Script(
            code="Mlym",
            name="Malayalam",
            ranges=((0x0D00, 0x0D7F),),
            is_abugida=True,
            notes="Most agglutinative of the Dravidian four; expect the worst fertility.",
        ),
        Script(
            code="Sinh",
            name="Sinhala",
            ranges=((0x0D80, 0x0DFF), (0x111E0, 0x111FF)),
            is_abugida=True,
        ),
        Script(
            code="Arab",
            name="Arabic",
            ranges=(
                (0x0600, 0x06FF),
                (0x0750, 0x077F),
                (0x08A0, 0x08FF),
                (0xFB50, 0xFDFF),
                (0xFE70, 0xFEFF),
            ),
            notes="Urdu, Sindhi, Kashmiri. Abjad, not abugida: vowels are largely "
            "unwritten, so character counts understate phonological content.",
        ),
        Script(
            code="Olck",
            name="Ol Chiki",
            ranges=((0x1C50, 0x1C7F),),
            notes="Santali. Added to Unicode in 2008 and almost absent from web "
            "crawls, so it is the sharpest test of byte-fallback behaviour.",
        ),
        Script(
            code="Mtei",
            name="Meetei Mayek",
            ranges=((0xABC0, 0xABFF), (0xAAE0, 0xAAFF)),
            is_abugida=True,
            notes="Manipuri (official script since 2021).",
        ),
    ]
}

# Codepoints that carry no script identity of their own. Counting these towards
# any script would let a sentence of pure punctuation "belong" to whatever script
# happened to appear once.
_NEUTRAL_CATEGORIES = frozenset(
    {"Zs", "Zl", "Zp", "Cc", "Cf", "Pd", "Ps", "Pe", "Pi", "Pf", "Po", "Pc", "Sm", "Sk", "So", "Nd"}
)

# Danda and double danda are shared sentence terminators across Indic scripts and
# live in the Devanagari block. Attributing them to Devanagari would make every
# Tamil sentence look faintly Devanagari, so they are treated as neutral.
_SHARED_INDIC_PUNCT = frozenset({0x0964, 0x0965, 0x0970})


def _build_index() -> tuple[list[int], list[tuple[int, str]]]:
    """Flatten all ranges into a sorted table for O(log n) lookup.

    Stores explicit ``(hi, code)`` pairs keyed on ``lo`` rather than a
    boundary-event list. An earlier version emitted a "range ends" event at
    ``hi + 1`` and let events sort by codepoint alone; that silently broke
    whenever one script's range ended exactly where another's began. Arabic
    Extended-A ends at U+08FF and Devanagari starts at U+0900, so Devanagari —
    the script of roughly 600M speakers and the single most important language
    in this study — resolved to ``None`` depending on nothing but dict
    insertion order.

    Keeping ``hi`` explicit means adjacent ranges cannot interfere at all: a
    lookup finds the greatest ``lo <= cp`` and then verifies ``cp <= hi``. The
    disjointness assertion below makes overlapping ranges a loud import-time
    failure rather than a silent misattribution.
    """
    spans: list[tuple[int, int, str]] = []
    for script in SCRIPTS.values():
        for lo, hi in script.ranges:
            if lo > hi:
                raise ValueError(f"{script.code}: inverted range {lo:#x}-{hi:#x}")
            spans.append((lo, hi, script.code))
    spans.sort()

    for (lo_a, hi_a, code_a), (lo_b, hi_b, code_b) in zip(spans, spans[1:], strict=False):
        if lo_b <= hi_a:
            raise ValueError(
                f"overlapping script ranges: {code_a} {lo_a:#x}-{hi_a:#x} "
                f"and {code_b} {lo_b:#x}-{hi_b:#x}"
            )

    return [s[0] for s in spans], [(s[1], s[2]) for s in spans]


_LOS, _SPANS = _build_index()


def script_of(ch: str) -> str | None:
    """Return the ISO 15924 code for a character, or ``None`` if script-neutral.

    Neutral means: whitespace, punctuation, digits, control and format
    characters, and the shared Indic dandas. These are excluded rather than
    assigned so that script detection reflects actual letters.
    """
    cp = ord(ch)
    if cp in _SHARED_INDIC_PUNCT:
        return None
    if unicodedata.category(ch) in _NEUTRAL_CATEGORIES:
        return None
    i = bisect_right(_LOS, cp) - 1
    if i < 0:
        return None
    hi, code = _SPANS[i]
    return code if cp <= hi else None


def script_histogram(text: str) -> dict[str, int]:
    """Count script-bearing characters by script. Neutral characters are dropped."""
    hist: dict[str, int] = {}
    for ch in text:
        code = script_of(ch)
        if code is not None:
            hist[code] = hist.get(code, 0) + 1
    return hist


def dominant_script(text: str) -> tuple[str | None, float]:
    """Return ``(script_code, purity)`` where purity is that script's share.

    Purity is computed over script-bearing characters only, so a sentence of
    pure Devanagari with Latin-script digits and Western punctuation still
    scores 1.0 — which is what we want, since digits and punctuation are not
    evidence of language contamination.
    """
    hist = script_histogram(text)
    if not hist:
        return None, 0.0
    total = sum(hist.values())
    code, count = max(hist.items(), key=lambda kv: kv[1])
    return code, count / total


def is_predominantly(text: str, script_code: str, threshold: float = 0.90) -> bool:
    """Whether ``text`` is at least ``threshold`` in the given script.

    The default of 0.90 rather than 1.0 admits the code-mixing that is genuinely
    normal in Indian text (English brand names, acronyms, numerals) while still
    rejecting sentences that are substantially English. Corpus filtering uses
    this; see :mod:`tokfair.corpora.base`.
    """
    code, purity = dominant_script(text)
    return code == script_code and purity >= threshold


def utf8_bytes_per_char(text: str) -> float:
    """Mean UTF-8 bytes per character.

    Reported alongside every byte-denominated metric. Latin text sits near 1.0,
    Indic text near 3.0. Without this number, a reader cannot tell how much of a
    "bytes per token" gap is the tokenizer's fault versus UTF-8's encoding of
    the script.
    """
    if not text:
        return 0.0
    return len(text.encode("utf-8")) / len(text)
