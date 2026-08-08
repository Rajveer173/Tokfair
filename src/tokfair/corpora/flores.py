"""FLORES-200 / FLORES+ loader — the preferred corpus.

FLORES is professionally translated, n-way parallel across 200+ languages, and
covers 20+ Indian languages including ones no other benchmark reaches (Santali
in Ol Chiki, both Kashmiri orthographies, Bodo, Dogri). Because every language
carries translations of the *same* source sentences, it is the only corpus here
that licenses cross-language comparison.

Access: the dataset is gated on the Hub. Accepting the terms is free and takes
one click, but until it is done this loader cannot run and the harness falls
back to OPUS-100 (bilingual only). :meth:`FloresCorpus.probe` reports which
situation you are in without raising.
"""

from __future__ import annotations

import logging

from tokfair import languages
from tokfair.corpora.base import ParallelCorpus, ParallelSample

log = logging.getLogger(__name__)

__all__ = ["FloresCorpus", "FloresAccessError"]

# FLORES+ is the maintained successor (parquet, no loading script). The original
# facebook/flores is kept as a fallback because some environments have access to
# one but not the other.
_REPOS = ("openlanguagedata/flores_plus", "facebook/flores")

_SPLITS = {"dev", "devtest"}


class FloresAccessError(RuntimeError):
    """Raised when FLORES is present on the Hub but gated for this token."""


class FloresCorpus(ParallelCorpus):
    name = "flores200"
    is_n_way = True
    citation = (
        "NLLB Team et al. (2022), 'No Language Left Behind'; "
        "Open Language Data Initiative (2024), FLORES+."
    )

    def __init__(self, repo: str | None = None) -> None:
        self._repo = repo
        self._resolved: str | None = None

    # -- availability -----------------------------------------------------
    def probe(self) -> tuple[bool, str]:
        """Return ``(usable, explanation)``. Never raises.

        The harness calls this at startup so a gated dataset degrades to a
        clear message and an automatic fallback, rather than a stack trace
        halfway through a benchmark run.
        """
        from datasets import get_dataset_config_names

        candidates = (self._repo,) if self._repo else _REPOS
        problems = []
        for repo in candidates:
            try:
                get_dataset_config_names(repo)
                self._resolved = repo
                return True, f"using {repo}"
            except Exception as exc:  # noqa: BLE001 - reporting, not handling
                problems.append(f"{repo}: {type(exc).__name__}: {str(exc)[:120]}")
        return False, (
            "FLORES unavailable. Accept the terms at "
            "https://huggingface.co/datasets/openlanguagedata/flores_plus and run "
            "`huggingface-cli login`. Details -> " + " | ".join(problems)
        )

    def _repo_or_raise(self) -> str:
        if self._resolved is None:
            ok, msg = self.probe()
            if not ok:
                raise FloresAccessError(msg)
        assert self._resolved is not None
        return self._resolved

    def available_languages(self) -> list[str]:
        """Registered languages that FLORES actually exposes as configs."""
        from datasets import get_dataset_config_names

        configs = set(get_dataset_config_names(self._repo_or_raise()))
        return [code for code in languages.LANGUAGES if code in configs]

    # -- loading ----------------------------------------------------------
    def load(
        self,
        langs: list[str],
        *,
        split: str = "dev",
        limit: int | None = None,
    ) -> list[ParallelSample]:
        from datasets import load_dataset

        if split not in _SPLITS:
            raise ValueError(f"FLORES split must be one of {sorted(_SPLITS)}, got {split!r}")

        repo = self._repo_or_raise()
        per_lang: dict[str, dict[str, str]] = {}

        for code in langs:
            try:
                ds = load_dataset(repo, code, split=split)
            except Exception as exc:  # noqa: BLE001
                log.warning("FLORES: skipping %s (%s: %s)", code, type(exc).__name__,
                            str(exc)[:100])
                continue
            # FLORES+ exposes 'id'; the legacy repo uses row order as the key.
            has_id = "id" in ds.column_names
            per_lang[code] = {
                str(row["id"]) if has_id else str(i): row["text"]
                for i, row in enumerate(ds)
            }

        if not per_lang:
            raise FloresAccessError(f"no requested languages loaded from {repo}")

        # Keep only segment ids present in EVERY language, so the sample set is
        # genuinely n-way. Intersecting is what makes cross-language claims valid;
        # a union would quietly compare different sentence sets.
        common = set.intersection(*(set(v) for v in per_lang.values()))
        ordered = sorted(common, key=lambda s: (len(s), s))
        if limit is not None:
            ordered = ordered[:limit]

        dropped = {c: len(v) - len(common) for c, v in per_lang.items() if len(v) > len(common)}
        if dropped:
            log.info("FLORES: %d common segments; per-language surplus dropped: %s",
                     len(common), dropped)

        return [
            ParallelSample(
                corpus=self.name,
                seg_id=seg_id,
                texts={code: per_lang[code][seg_id] for code in per_lang},
            )
            for seg_id in ordered
        ]
