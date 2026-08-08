"""Benchmark harness: run the languages x tokenizers matrix and persist results.

Design commitments
------------------
**Per-segment records are the artefact.** The harness writes one row per
(segment, language, tokenizer), not aggregated summaries. Aggregates can always
be recomputed from rows; rows cannot be recovered from aggregates. This is what
makes bootstrap confidence intervals, post-hoc filtering, and "show me the worst
sentence" possible without re-running anything.

**Every run carries its own provenance.** A manifest records library versions,
corpus, filters, seeds, and which tokenizers failed to load. A results table
whose generating conditions are unknown is not evidence, and six months later
nobody remembers whether a run predates a bug fix.

**Partial failure degrades the matrix, not the run.** A gated repo or a network
blip removes one row and is recorded in the manifest, rather than destroying a
run that takes minutes to reach that point.
"""

from __future__ import annotations

import json
import logging
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tokfair import __version__, languages
from tokfair.corpora import ParallelCorpus, best_available, get_corpus
from tokfair.metrics.aggregate import aggregate_by_language, parity_table, to_dataframe
from tokfair.metrics.core import SegmentMetrics, measure_segment
from tokfair.tokenizers import TOKENIZERS, load_all

log = logging.getLogger(__name__)

__all__ = ["BenchmarkConfig", "BenchmarkResult", "run_benchmark", "RUNS_DIR"]

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


@dataclass
class BenchmarkConfig:
    """Everything that determines the output of a run."""

    corpus: str | None = None  # None -> best available
    split: str = "dev"
    langs: list[str] | None = None  # None -> all the corpus supports
    tokenizers: list[str] | None = None  # None -> the whole registry
    limit: int | None = 500  # segments per language
    reference: str = "eng_Latn"

    # Corpus filtering — see tokfair.corpora.base.filter_samples
    min_chars: int = 20
    max_chars: int = 2000
    script_purity: float = 0.90
    dedup: bool = True

    loss_sample: int = 60
    """Segments per (tokenizer, language) cell to run the reconstruction check on.

    The check roughly doubles measurement cost, and reconstruction loss is a
    property of the tokenizer-script pair rather than of individual sentences —
    it is near-binary in practice. Sixty segments is ample to detect a tokenizer
    that cannot represent a script, while keeping full-matrix runs to minutes.
    Set to 0 to skip entirely, or a large number to check everything.
    """

    n_boot: int = 2000
    seed: int = 20240817

    def resolved_langs(self, corpus: ParallelCorpus) -> list[str]:
        available = corpus.available_languages()
        if self.langs is None:
            chosen = list(available)
        else:
            unknown = [c for c in self.langs if c not in languages.LANGUAGES]
            if unknown:
                raise ValueError(f"unregistered language codes: {unknown}")
            missing = [c for c in self.langs if c not in available]
            if missing:
                log.warning("%s does not provide: %s", corpus.name, missing)
            chosen = [c for c in self.langs if c in available]

        # The reference language must always be measured; parity is undefined
        # without it, and it is easy to omit by accident when passing --langs.
        if self.reference not in chosen:
            chosen.append(self.reference)
        return chosen


@dataclass
class BenchmarkResult:
    config: BenchmarkConfig
    manifest: dict
    segments: pd.DataFrame
    by_language: pd.DataFrame
    parity: pd.DataFrame
    run_dir: Path | None = None
    filter_stats: dict = field(default_factory=dict)

    def save(self, root: Path | None = None) -> Path:
        root = root or RUNS_DIR
        stamp = self.manifest["started_utc"].replace(":", "").replace("-", "")[:15]
        run_dir = root / f"{stamp}-{self.manifest['corpus']}"
        run_dir.mkdir(parents=True, exist_ok=True)

        self.segments.to_parquet(run_dir / "segments.parquet", index=False)
        self.by_language.to_parquet(run_dir / "by_language.parquet", index=False)
        self.parity.to_parquet(run_dir / "parity.parquet", index=False)
        (run_dir / "manifest.json").write_text(
            json.dumps(self.manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.run_dir = run_dir
        log.info("wrote run to %s", run_dir)
        return run_dir


def _environment() -> dict:
    """Library versions that can change results. Recorded, not assumed stable."""
    def ver(mod: str) -> str:
        try:
            return __import__(mod).__version__
        except Exception:  # noqa: BLE001
            return "unavailable"

    return {
        "tokfair": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "transformers": ver("transformers"),
        "tokenizers": ver("tokenizers"),
        "tiktoken": ver("tiktoken"),
        "sentencepiece": ver("sentencepiece"),
        "datasets": ver("datasets"),
        "numpy": ver("numpy"),
        "pandas": ver("pandas"),
    }


def run_benchmark(
    config: BenchmarkConfig | None = None,
    *,
    progress: bool = True,
) -> BenchmarkResult:
    """Execute the full matrix and return per-segment plus aggregated results."""
    config = config or BenchmarkConfig()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # -- corpus ------------------------------------------------------------
    if config.corpus:
        corpus = get_corpus(config.corpus)
        corpus_reason = f"{config.corpus}: explicitly requested"
    else:
        corpus, corpus_reason = best_available()
    log.info("corpus -> %s", corpus_reason)

    langs = config.resolved_langs(corpus)
    samples, filter_stats = corpus.load_filtered(
        langs,
        split=config.split,
        limit=config.limit,
        min_chars=config.min_chars,
        max_chars=config.max_chars,
        script_purity=config.script_purity,
        dedup=config.dedup,
    )
    if not samples:
        raise RuntimeError(
            f"no segments survived filtering for {corpus.name}/{config.split}. "
            "Loosen --script-purity or --min-chars, or check corpus access."
        )
    log.info("loaded %d segments covering %d languages", len(samples), len(langs))

    # -- tokenizers --------------------------------------------------------
    requested = config.tokenizers if config.tokenizers is not None else list(TOKENIZERS)
    toks = load_all(requested)
    failed = [k for k in requested if k not in toks]
    if not toks:
        raise RuntimeError(f"no tokenizers loaded; all {len(requested)} failed")
    if failed:
        log.warning("%d tokenizer(s) unavailable and excluded: %s", len(failed), failed)

    # -- measure -----------------------------------------------------------
    # Grouped by (tokenizer, language) so each tokenizer's fragment cache warms
    # once and stays hot, rather than thrashing across 14 vocabularies per row.
    work: dict[str, list[tuple[str, str]]] = {}
    for sample in samples:
        for lang, text in sample.texts.items():
            work.setdefault(lang, []).append((sample.seg_id, text))

    metrics: list[SegmentMetrics] = []
    total_cells = len(toks) * len(work)

    ctx = _progress_ctx(progress, total_cells)
    with ctx as advance:
        for tok_key, tok in toks.items():
            for lang, items in work.items():
                for i, (seg_id, text) in enumerate(items):
                    metrics.append(
                        measure_segment(
                            text,
                            tok=tok,
                            lang=lang,
                            seg_id=seg_id,
                            corpus=corpus.name,
                            check_loss=i < config.loss_sample,
                        )
                    )
                advance(f"{tok_key} / {lang}")

    df = to_dataframe(metrics)
    by_lang = aggregate_by_language(df, n_boot=config.n_boot, seed=config.seed)
    par = parity_table(
        df, reference=config.reference, n_boot=config.n_boot, seed=config.seed
    )

    manifest = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": corpus.name,
        "corpus_selection": corpus_reason,
        "corpus_is_n_way": corpus.is_n_way,
        "corpus_citation": corpus.citation,
        "split": config.split,
        "n_segments": len(samples),
        "languages": sorted(work),
        "tokenizers_used": sorted(toks),
        "tokenizers_failed": failed,
        "config": asdict(config),
        "environment": _environment(),
        "filter_stats": {
            lang: {
                "seen": st.seen, "kept": st.kept, "keep_rate": round(st.keep_rate, 4),
                "dropped_wrong_script": st.dropped_wrong_script,
                "dropped_duplicate": st.dropped_duplicate,
                "dropped_too_short": st.dropped_too_short,
                "dropped_too_long": st.dropped_too_long,
                "dropped_empty": st.dropped_empty,
            }
            for lang, st in sorted(filter_stats.items())
        },
        # Recorded because cross-language comparisons are only defensible on
        # n-way parallel corpora; the reporting layer reads this flag.
        "cross_language_comparisons_valid": corpus.is_n_way,
    }

    return BenchmarkResult(
        config=config,
        manifest=manifest,
        segments=df,
        by_language=by_lang,
        parity=par,
        filter_stats=filter_stats,
    )


def _progress_ctx(enabled: bool, total: int):
    """Rich progress bar when enabled, otherwise a no-op with the same shape."""
    if not enabled:
        class _Null:
            def __enter__(self):
                return lambda _msg="": None

            def __exit__(self, *exc):
                return False

        return _Null()

    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeRemainingColumn,
    )

    class _Rich:
        def __enter__(self):
            self._p = Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}"),
                TimeRemainingColumn(),
            )
            self._p.start()
            self._task = self._p.add_task("measuring", total=total)

            def advance(msg: str = "") -> None:
                self._p.update(self._task, advance=1, description=f"measuring {msg}")

            return advance

        def __exit__(self, *exc):
            self._p.stop()
            return False

    return _Rich()
