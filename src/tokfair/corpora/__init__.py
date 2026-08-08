"""Corpus registry with automatic fallback.

:func:`best_available` prefers n-way parallel data (FLORES) and degrades to
bilingual (OPUS-100) when FLORES is gated, reporting which one it chose. The
choice changes which comparisons are defensible, so it is always surfaced rather
than silently absorbed.
"""

from __future__ import annotations

import logging

from tokfair.corpora.base import (
    DATA_DIR,
    FilterStats,
    ParallelCorpus,
    ParallelSample,
    filter_samples,
)
from tokfair.corpora.flores import FloresAccessError, FloresCorpus
from tokfair.corpora.opus100 import Opus100Corpus

log = logging.getLogger(__name__)

__all__ = [
    "DATA_DIR",
    "FilterStats",
    "FloresAccessError",
    "FloresCorpus",
    "Opus100Corpus",
    "ParallelCorpus",
    "ParallelSample",
    "filter_samples",
    "CORPORA",
    "get_corpus",
    "best_available",
]

CORPORA: dict[str, type[ParallelCorpus]] = {
    "flores200": FloresCorpus,
    "opus100": Opus100Corpus,
}

# Preference order: n-way parallel first.
_PREFERENCE = ("flores200", "opus100")


def get_corpus(name: str) -> ParallelCorpus:
    try:
        return CORPORA[name]()
    except KeyError:
        raise KeyError(f"unknown corpus {name!r}; known: {sorted(CORPORA)}") from None


def best_available() -> tuple[ParallelCorpus, str]:
    """Return ``(corpus, reason)`` for the best corpus this environment can reach."""
    for name in _PREFERENCE:
        corpus = get_corpus(name)
        probe = getattr(corpus, "probe", None)
        if probe is None:
            return corpus, f"{name}: no access check required"
        ok, msg = probe()
        if ok:
            return corpus, f"{name}: {msg}"
        log.warning("corpus %s unavailable — %s", name, msg)
    raise RuntimeError("no corpus available; check network access and Hub credentials")
