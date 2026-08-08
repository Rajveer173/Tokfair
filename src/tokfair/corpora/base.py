"""Parallel-corpus abstraction.

The methodological core of this project
---------------------------------------
Most published claims about tokenizer unfairness compare token counts on
*different* text in each language — a Hindi news dump against an English news
dump. That comparison is uninterpretable, because the two corpora do not say the
same thing. If the Hindi articles are simply longer or denser, you measure that,
not the tokenizer.

We only ever measure on **parallel** text: segments that are translations of one
another. Semantic content is then held constant by construction, so a difference
in token count is attributable to the tokenizer and the writing system, and
nothing else.

Two alignment regimes, and they support different claims:

``n-way`` (FLORES-200, IN22)
    The *same* source sentences translated into every language. Supports both
    "Hindi costs N times English" and "Hindi costs M times Tamil" — every
    cross-language comparison is valid.

``bilingual`` (OPUS-100)
    Independent English-X sentence pairs; the English side differs per language.
    Supports "Hindi costs N times English" (valid, the pair is parallel) but NOT
    "Hindi costs M times Tamil" (invalid, different underlying sentences).

:attr:`ParallelCorpus.is_n_way` carries this distinction so the reporting layer
can refuse to emit comparisons the data cannot support, rather than leaving it
to whoever reads the table.
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from tokfair import languages
from tokfair.scripts import dominant_script, is_predominantly

log = logging.getLogger(__name__)

__all__ = ["ParallelSample", "ParallelCorpus", "FilterStats", "filter_samples", "DATA_DIR"]

DATA_DIR = Path(__file__).resolve().parents[3] / "data"


@dataclass(frozen=True)
class ParallelSample:
    """One aligned unit of meaning, expressed in two or more languages."""

    corpus: str
    seg_id: str
    texts: dict[str, str]  # language code -> text

    @property
    def languages(self) -> list[str]:
        return sorted(self.texts)

    def pair(self, lang: str, reference: str = "eng_Latn") -> tuple[str, str] | None:
        """Return ``(reference_text, lang_text)`` if both sides are present."""
        if lang in self.texts and reference in self.texts:
            return self.texts[reference], self.texts[lang]
        return None


@dataclass
class FilterStats:
    """Why segments were dropped. Reported so filtering is never invisible.

    A corpus filter that silently removes 40% of Santali is itself a finding —
    it means the corpus barely covers the language — and it must not be
    mistaken for a clean run.
    """

    seen: int = 0
    kept: int = 0
    dropped_empty: int = 0
    dropped_too_short: int = 0
    dropped_too_long: int = 0
    dropped_wrong_script: int = 0
    dropped_duplicate: int = 0
    wrong_script_examples: list[tuple[str, str, float]] = field(default_factory=list)

    @property
    def keep_rate(self) -> float:
        return self.kept / self.seen if self.seen else 0.0

    def summary(self) -> str:
        return (
            f"kept {self.kept}/{self.seen} ({self.keep_rate:.1%}) | "
            f"empty={self.dropped_empty} short={self.dropped_too_short} "
            f"long={self.dropped_too_long} script={self.dropped_wrong_script} "
            f"dup={self.dropped_duplicate}"
        )


def filter_samples(
    samples: list[ParallelSample],
    *,
    min_chars: int = 20,
    max_chars: int = 2000,
    script_purity: float = 0.90,
    dedup: bool = True,
) -> tuple[list[ParallelSample], dict[str, FilterStats]]:
    """Drop segments that would corrupt the measurement.

    A sample is kept only if *every* language side passes. Partial keeps would
    silently break alignment: language A would be measured on a different
    segment set than language B, reintroducing exactly the confound this module
    exists to eliminate.

    Filters, and why each one is needed:

    ``min_chars``
        Very short segments are dominated by the tokenizer's handling of a
        single leading space and produce wild per-segment ratios.
    ``max_chars``
        Guards against unsegmented boilerplate blocks that some corpora carry.
    ``script_purity``
        The important one. Rejects segments where the supposed Hindi side is
        actually English or Latin-script transliteration. Threshold defaults to
        0.90 rather than 1.0 to permit genuine code-mixing (brand names,
        acronyms) which is normal in real Indian text.
    ``dedup``
        OPUS-100 in particular contains repeated boilerplate (subtitle credits,
        licence headers). Duplicates would weight those strings absurdly.
    """
    stats: dict[str, FilterStats] = {}
    seen_hashes: dict[str, set[str]] = {}
    kept: list[ParallelSample] = []

    # Three passes per sample, with no side effects until the sample is known to
    # survive. An earlier single-pass version registered a side's dedup hash as
    # soon as that side passed its own checks, even when a *different* language
    # in the same sample later failed. A sample dropped for an unrelated reason
    # therefore poisoned the dedup set, and the next legitimate sample carrying
    # that same text was silently discarded as a duplicate of something that was
    # never kept. Effects were corpus-order-dependent and invisible in the
    # output — the keep-rate simply looked lower than it should.
    for sample in samples:
        for lang_code in sample.texts:
            stats.setdefault(lang_code, FilterStats()).seen += 1

        # Pass 1: per-side validity. Record the first failing reason per side.
        failures: dict[str, str] = {}
        stripped_texts: dict[str, str] = {}
        for lang_code, text in sample.texts.items():
            stripped = text.strip()
            stripped_texts[lang_code] = stripped

            if not stripped:
                failures[lang_code] = "empty"
            elif len(stripped) < min_chars:
                failures[lang_code] = "too_short"
            elif len(stripped) > max_chars:
                failures[lang_code] = "too_long"
            elif not is_predominantly(
                stripped, languages.get(lang_code).script, script_purity
            ):
                failures[lang_code] = "wrong_script"

        if failures:
            for lang_code, reason in failures.items():
                st = stats[lang_code]
                setattr(st, f"dropped_{reason}", getattr(st, f"dropped_{reason}") + 1)
                if reason == "wrong_script" and len(st.wrong_script_examples) < 5:
                    found, purity = dominant_script(stripped_texts[lang_code])
                    st.wrong_script_examples.append(
                        (stripped_texts[lang_code][:80], found or "none", purity)
                    )
            continue

        # Pass 2: duplicate detection, still without mutating the seen set.
        hashes: dict[str, str] = {}
        duplicated: list[str] = []
        if dedup:
            for lang_code, stripped in stripped_texts.items():
                h = hashlib.blake2b(stripped.encode("utf-8"), digest_size=16).hexdigest()
                hashes[lang_code] = h
                if h in seen_hashes.setdefault(lang_code, set()):
                    duplicated.append(lang_code)

        if duplicated:
            for lang_code in duplicated:
                stats[lang_code].dropped_duplicate += 1
            continue

        # Pass 3: commit.
        for lang_code, h in hashes.items():
            seen_hashes[lang_code].add(h)
        kept.append(sample)
        for lang_code in sample.texts:
            stats[lang_code].kept += 1

    return kept, stats


class ParallelCorpus(ABC):
    """A source of aligned multilingual text."""

    name: str
    is_n_way: bool
    citation: str

    @abstractmethod
    def available_languages(self) -> list[str]:
        """Canonical language codes this corpus can supply."""

    @abstractmethod
    def load(
        self,
        langs: list[str],
        *,
        split: str = "dev",
        limit: int | None = None,
    ) -> list[ParallelSample]:
        """Load aligned samples for the requested languages."""

    def load_filtered(
        self,
        langs: list[str],
        *,
        split: str = "dev",
        limit: int | None = None,
        **filter_kw,
    ) -> tuple[list[ParallelSample], dict[str, FilterStats]]:
        raw = self.load(langs, split=split, limit=limit)
        kept, stats = filter_samples(raw, **filter_kw)
        for lang_code, st in sorted(stats.items()):
            if st.keep_rate < 0.80:
                log.warning("%s/%s: low keep rate — %s", self.name, lang_code, st.summary())
        return kept, stats
