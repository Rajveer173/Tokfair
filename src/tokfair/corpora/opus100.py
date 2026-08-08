"""OPUS-100 loader — the ungated fallback.

OPUS-100 is English-centric: 100 language pairs, each English-X, each with its
own independent sentence set. That makes it valid for the primary claim
("Hindi costs N times as many tokens as the same content in English") because
each pair *is* parallel, but invalid for cross-language ranking, since the Tamil
pair and the Hindi pair are built from different source sentences.

:attr:`is_n_way` is ``False`` here, and the reporting layer uses that to suppress
cross-language comparisons rather than trusting the reader to remember.

Quality caveat, stated because it affects the numbers: OPUS-100 is
crawl-derived (largely OpenSubtitles, GNOME/KDE localisation, religious texts).
It is noisier than FLORES and skews toward short conversational lines. The
script-purity and dedup filters in :mod:`tokfair.corpora.base` remove the worst
of it, and per-language keep rates are reported alongside every result.
"""

from __future__ import annotations

import logging

from tokfair import languages
from tokfair.corpora.base import ParallelCorpus, ParallelSample

log = logging.getLogger(__name__)

__all__ = ["Opus100Corpus"]

_REPO = "Helsinki-NLP/opus-100"
_SPLITS = {"train", "validation", "test"}

# Languages OPUS-100 pairs with English, restricted to our registry.
# Deliberately not derived from the Hub config list at import time: that would
# make a unit test require network access.
#
# Sindhi (sd) is absent from OPUS-100 despite being an Eighth Schedule language,
# and is therefore measurable only on FLORES. That absence is itself a data
# point about which Indian languages the standard corpora cover.
_SUPPORTED_ISO1 = {
    "as", "bn", "gu", "hi", "kn", "ml", "mr", "ne", "or", "pa", "si", "ta", "te", "ur",
}


class Opus100Corpus(ParallelCorpus):
    name = "opus100"
    is_n_way = False
    citation = (
        "Zhang et al. (2020), 'Improving Massively Multilingual Neural Machine "
        "Translation and Zero-Shot Translation'; OPUS-100 corpus."
    )

    def available_languages(self) -> list[str]:
        return [
            code
            for code, lang in languages.LANGUAGES.items()
            if lang.iso639_1 in _SUPPORTED_ISO1 and not lang.is_reference
        ]

    def load(
        self,
        langs: list[str],
        *,
        split: str = "test",
        limit: int | None = None,
    ) -> list[ParallelSample]:
        from datasets import load_dataset

        if split not in _SPLITS:
            raise ValueError(f"OPUS-100 split must be one of {sorted(_SPLITS)}, got {split!r}")

        samples: list[ParallelSample] = []
        for code in langs:
            lang = languages.get(code)
            if lang.is_reference:
                continue  # English arrives as the other half of each pair
            iso1 = lang.iso639_1
            if iso1 is None or iso1 not in _SUPPORTED_ISO1:
                log.info("OPUS-100: no pair for %s, skipping", code)
                continue

            # OPUS-100 config names sort the two codes alphabetically.
            config = f"en-{iso1}" if "en" < iso1 else f"{iso1}-en"
            try:
                ds = load_dataset(_REPO, config, split=split)
            except Exception as exc:  # noqa: BLE001
                log.warning("OPUS-100: skipping %s (%s: %s)", code, type(exc).__name__,
                            str(exc)[:100])
                continue

            rows = ds if limit is None else ds.select(range(min(limit, len(ds))))
            for i, row in enumerate(rows):
                tr = row["translation"]
                # seg_id is namespaced by language: these are NOT aligned across
                # languages, and an un-namespaced index would falsely imply they are.
                samples.append(
                    ParallelSample(
                        corpus=self.name,
                        seg_id=f"{code}:{i}",
                        texts={"eng_Latn": tr["en"], code: tr[iso1]},
                    )
                )
        return samples
