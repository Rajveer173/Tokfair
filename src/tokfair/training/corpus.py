"""Training corpus assembly.

Source: Wikipedia (``wikimedia/wikipedia``), streamed. Chosen over the larger
crawl corpora for three reasons that matter to a *tokenizer* study specifically:

* **Ungated and reproducible.** Anyone can rerun this without access requests.
* **Clean enough that filtering is honest.** Crawl corpora for low-resource
  Indian languages are notoriously contaminated with the wrong language,
  machine translation, and boilerplate. Training a tokenizer on that would let
  us claim a win that came from noise rather than design.
* **Comparable across languages.** Same genre and register everywhere, so a
  vocabulary-allocation comparison is not confounded by one language being
  represented by news and another by scripture.

Its limitation, stated plainly: Wikipedia is formal encyclopedic prose and
under-represents colloquial and code-mixed usage. A production tokenizer should
be trained on more diverse text. Since the comparison here is *controlled* — all
tokenizers in an ablation see byte-identical data — this biases the absolute
fertility numbers but not the differences between conditions, which is what
every claim rests on.

Multilingual sampling
---------------------
Language data sizes differ by orders of magnitude (Hindi Wikipedia dwarfs
Santali). Sampling in proportion to available data would hand the vocabulary to
the largest languages. We use the standard temperature-sampling scheme from
mBERT/XLM-R: probabilities proportional to ``n^(1/T)``.

``T = 1`` proportional to data (favours Hindi), ``T -> inf`` uniform (favours
Santali). ``T`` is an ablation axis, because "how should a multilingual
vocabulary be allocated" is precisely the design question this project exists to
answer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from tokfair import languages
from tokfair.corpora.base import DATA_DIR
from tokfair.scripts import is_predominantly

log = logging.getLogger(__name__)

__all__ = ["WIKI_CODES", "TRAIN_CACHE", "fetch_language_text", "temperature_weights", "build_mix"]

TRAIN_CACHE = DATA_DIR / "train_text"

_WIKI_REPO = "wikimedia/wikipedia"
_WIKI_SNAPSHOT = "20231101"

# Canonical language code -> Wikipedia language code.
# Bhojpuri, Dogri, Bodo and Konkani have no usable Wikipedia in this snapshot;
# their absence is itself evidence about data availability for Indian languages
# and is reported rather than silently skipped.
WIKI_CODES: dict[str, str] = {
    "eng_Latn": "en",
    "hin_Deva": "hi",
    "ben_Beng": "bn",
    "mar_Deva": "mr",
    "tel_Telu": "te",
    "tam_Taml": "ta",
    "guj_Gujr": "gu",
    "urd_Arab": "ur",
    "kan_Knda": "kn",
    "ory_Orya": "or",
    "mal_Mlym": "ml",
    "pan_Guru": "pa",
    "asm_Beng": "as",
    "mai_Deva": "mai",
    "sat_Olck": "sat",
    "kas_Arab": "ks",
    "npi_Deva": "ne",
    "snd_Arab": "sd",
    "san_Deva": "sa",
    "mni_Beng": "mni",
    "sin_Sinh": "si",
}


@dataclass
class LanguageText:
    lang: str
    path: Path
    n_bytes: int
    """Bytes actually cached locally — capped by the fetch budget."""
    n_lines: int
    n_lines_rejected: int
    available_bytes: int = 0
    """Size of the FULL upstream corpus for this language, not the cached slice.

    Temperature sampling exists to modulate the natural disparity in how much
    text each language has. Weighting by the *cached* size destroys that: if
    every language is capped at the same 20 MB, all sizes are equal and every
    temperature produces identical weights. An earlier run did exactly this and
    returned byte-identical results for T=1, T=2 and T=5 — a silent null caused
    by the experiment design, not by the parameter having no effect.

    Populated from the Hub's dataset metadata (one cheap call, no download).
    Falls back to the cached size, which reduces to the degenerate case above
    and is logged when it happens.
    """

    @property
    def reject_rate(self) -> float:
        total = self.n_lines + self.n_lines_rejected
        return self.n_lines_rejected / total if total else 0.0


def fetch_language_text(
    lang: str,
    *,
    target_bytes: int = 20_000_000,
    min_line_chars: int = 40,
    script_purity: float = 0.85,
    cache_dir: Path | None = None,
    force: bool = False,
) -> LanguageText | None:
    """Stream Wikipedia for one language into a cached plain-text file.

    Streaming rather than downloading: English Wikipedia is ~20 GB and we need
    tens of megabytes. ``target_bytes`` is measured on kept text, so every
    language contributes a comparable amount regardless of article length.

    ``script_purity`` is looser than the evaluation filter (0.85 vs 0.90).
    Training data should reflect real orthographic practice including embedded
    Latin technical terms; the *evaluation* corpus is where strictness matters,
    because that is where contamination would corrupt a measurement.
    """
    cache_dir = cache_dir or TRAIN_CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{lang}.txt"

    wiki = WIKI_CODES.get(lang)
    if wiki is None:
        log.warning("%s: no Wikipedia edition mapped; excluded from training", lang)
        return None

    if out.exists() and not force and out.stat().st_size >= target_bytes * 0.9:
        n_lines = sum(1 for _ in out.open(encoding="utf-8"))
        log.info("%s: using cached %s (%.1f MB)", lang, out.name, out.stat().st_size / 1e6)
        return LanguageText(
            lang, out, out.stat().st_size, n_lines, 0,
            available_bytes=upstream_size(wiki) or out.stat().st_size,
        )

    from datasets import load_dataset

    try:
        ds = load_dataset(
            _WIKI_REPO, f"{_WIKI_SNAPSHOT}.{wiki}", split="train", streaming=True
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("%s: Wikipedia unavailable (%s: %s)", lang, type(exc).__name__,
                    str(exc)[:120])
        return None

    script = languages.get(lang).script
    written = 0
    kept = 0
    rejected = 0

    with out.open("w", encoding="utf-8") as fh:
        for row in ds:
            for line in row.get("text", "").split("\n"):
                line = line.strip()
                if len(line) < min_line_chars:
                    continue
                if not is_predominantly(line, script, script_purity):
                    rejected += 1
                    continue
                fh.write(line + "\n")
                written += len(line.encode("utf-8")) + 1
                kept += 1
            if written >= target_bytes:
                break

    if written == 0:
        log.warning("%s: no usable text extracted; excluded", lang)
        out.unlink(missing_ok=True)
        return None

    result = LanguageText(
        lang, out, written, kept, rejected,
        available_bytes=upstream_size(wiki) or written,
    )
    log.info(
        "%s: %.1f MB, %d lines (%.0f%% of candidate lines rejected as off-script)",
        lang, written / 1e6, kept, 100 * result.reject_rate,
    )
    return result


_UPSTREAM_SIZE_CACHE: dict[str, int | None] = {}


def upstream_size(wiki_code: str) -> int | None:
    """Total size in bytes of a full Wikipedia edition, from Hub metadata.

    One metadata call, no download. This is the quantity temperature sampling
    should weight on — the *natural* data disparity between languages, which
    spans roughly three orders of magnitude (English ~20 GB, Hindi ~1.5 GB,
    Santali ~10 MB) and which a fixed per-language fetch cap would otherwise
    flatten to nothing.

    Returns ``None`` if unavailable; callers fall back to cached size and log it.
    """
    if wiki_code in _UPSTREAM_SIZE_CACHE:
        return _UPSTREAM_SIZE_CACHE[wiki_code]

    size: int | None = None
    try:
        from datasets import load_dataset_builder

        info = load_dataset_builder(_WIKI_REPO, f"{_WIKI_SNAPSHOT}.{wiki_code}").info
        size = int(info.dataset_size) if info.dataset_size else None
    except Exception as exc:  # noqa: BLE001 - metadata is a nicety, never fatal
        log.debug("upstream size unavailable for %s (%s)", wiki_code, exc)

    _UPSTREAM_SIZE_CACHE[wiki_code] = size
    return size


def temperature_weights(sizes: dict[str, int], temperature: float) -> dict[str, float]:
    """Multilingual sampling weights proportional to ``n^(1/T)``.

    ``T = 1`` reproduces the natural data distribution; larger ``T`` flattens it
    toward uniform. ``float('inf')`` gives exactly uniform weights.
    """
    if not sizes:
        return {}
    if temperature == float("inf"):
        w = dict.fromkeys(sizes, 1.0 / len(sizes))
        return w
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")

    raw = {k: v ** (1.0 / temperature) for k, v in sizes.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()} if total else {}


def build_mix(
    texts: dict[str, LanguageText],
    *,
    temperature: float = 2.0,
    total_bytes: int = 100_000_000,
) -> dict[str, int]:
    """Bytes to draw from each language, given a sampling temperature.

    Weights are computed on each language's **upstream** corpus size, then the
    draw is capped at what is actually cached locally. Those must be separate
    quantities: weighting on the cached size makes temperature a no-op whenever
    the fetch budget caps every language equally, which is the normal case and
    which silently produced identical results for T=1, T=2 and T=5 in an earlier
    run.

    Capping the draw is still necessary — requesting more than is cached would
    repeat text, inflating a low-resource language's apparent token frequencies
    without adding information and biasing merge selection toward whatever
    happens to be in its small sample.
    """
    upstream = {lang: (t.available_bytes or t.n_bytes) for lang, t in texts.items()}
    cached = {lang: t.n_bytes for lang, t in texts.items()}

    if len(set(upstream.values())) == 1 and len(upstream) > 1:
        log.warning(
            "all languages report identical upstream size — temperature will have "
            "NO effect. Upstream metadata was probably unavailable; results across "
            "temperatures will be identical by construction, not by finding."
        )

    weights = temperature_weights(upstream, temperature)

    budget: dict[str, int] = {}
    for lang, w in weights.items():
        want = int(total_bytes * w)
        have = cached[lang]
        budget[lang] = min(want, have)
        if want > have:
            log.info(
                "%s: mix wants %.1f MB but only %.1f MB cached; using all of it",
                lang, want / 1e6, have / 1e6,
            )
    return budget
