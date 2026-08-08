"""Per-segment measurements.

Every number in this project reduces to counting four things on one segment of
text under one tokenizer: tokens, words, characters, bytes. The subtlety is
entirely in the denominators, and choosing them badly is how tokenizer studies
reach wrong conclusions.

Denominators, and what each one is and is not good for
-----------------------------------------------------

``tokens per word`` (**fertility**) — the standard measure. Interpretable
    ("how many pieces does the average word shatter into") and the right thing
    for morphological claims. Requires a defensible word segmenter; see
    :data:`WORD_RE`.

``tokens per character`` — robust, segmenter-free, and the fairest single
    number for cross-script comparison, because a character is a comparable
    unit of written content across alphabets and abugidas.

``tokens per byte`` — reported, but **structurally biased and never used for
    headline claims**. UTF-8 spends 1 byte on ASCII and 3 on every Devanagari,
    Tamil or Telugu codepoint. A "tokens per byte" table therefore flatters
    Indic tokenizers by roughly 3x for reasons that have nothing to do with the
    tokenizer. It is included only so that byte-denominated results published
    elsewhere can be reconciled with these.

``tokens per grapheme cluster`` — the abugida-aware version. In Devanagari,
    ``कि`` is two codepoints but one written unit a reader perceives. For
    scripts flagged :attr:`~tokfair.scripts.Script.is_abugida`, character counts
    overstate length relative to Latin, so this is the honest comparison.

All four are computed and stored. Analyses state which they use.
"""

from __future__ import annotations

from dataclasses import dataclass

import regex

from tokfair.tokenizers.base import Tokenizer

__all__ = [
    "WORD_RE",
    "SegmentMetrics",
    "byte_fragment_ids",
    "clear_fragment_cache",
    "count_graphemes",
    "count_words",
    "measure_segment",
]

# A word is a maximal run of letters, combining marks and digits.
#
# Combining marks (\p{M}) are essential and are the reason Python's built-in
# `re` module is unusable here: its `\w` excludes category Mn, so `re` would cut
# Devanagari words apart at every matra, inflating word counts for exactly the
# languages under study and deflating their apparent fertility. The `regex`
# module supports Unicode property classes, so we use it.
#
# Limitation, stated plainly: this assumes whitespace-delimited orthography.
# That holds for every language in this study. It would not hold for Thai,
# Khmer, or Chinese, so this metric does not transfer to them unmodified.
WORD_RE = regex.compile(r"[\p{L}\p{M}\p{N}]+")

# A grapheme cluster: what a reader counts as one character.
_GRAPHEME_RE = regex.compile(r"\X")


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text))


def count_graphemes(text: str) -> int:
    return len(_GRAPHEME_RE.findall(text))


# Per-tokenizer id -> (is_byte_fragment, is_unk). A corpus of a few thousand
# segments re-encounters the same ids constantly, and decoding each id
# individually is otherwise the dominant cost of the entire benchmark.
#
# Keyed by tokenizer key rather than by object, and holding no reference to the
# tokenizer itself, so the cache cannot pin loaded 256k-vocab models in memory.
_FRAGMENT_CACHE: dict[str, dict[int, tuple[bool, bool]]] = {}


def clear_fragment_cache() -> None:
    """Drop memoised token classifications — call between benchmark runs."""
    _FRAGMENT_CACHE.clear()


def _fragment_flags(tok: Tokenizer, tok_id: int) -> tuple[bool, bool]:
    """Return ``(is_byte_fragment, is_unk)`` for a single token id."""
    per_tok = _FRAGMENT_CACHE.setdefault(tok.key, {})
    hit = per_tok.get(tok_id)
    if hit is not None:
        return hit
    flags = _classify_token(tok, tok_id)
    per_tok[tok_id] = flags
    return flags


def _classify_token(tok: Tokenizer, tok_id: int) -> tuple[bool, bool]:
    piece = ""
    try:
        piece = tok.id_to_piece(tok_id) or ""
    except Exception:  # noqa: BLE001
        pass

    # SentencePiece byte fallback is explicit: <0xE0>, <0xA4>, ...
    if regex.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece):
        return True, False

    lowered = piece.lower()
    if lowered in {"<unk>", "[unk]", "<|unk|>", "⁇"}:
        return False, True

    # Byte-level BPE (GPT-2/4/o, Llama 3) has no explicit marker: a multi-byte
    # character simply splits into ids that are individually meaningless. Detect
    # them by decoding the id alone — an incomplete UTF-8 sequence surfaces as
    # U+FFFD, or as an empty string on backends that swallow it.
    try:
        solo = tok.decode([tok_id])
    except Exception:  # noqa: BLE001
        return True, False
    if "�" in solo:
        return True, False
    return False, False


@dataclass(frozen=True)
class SegmentMetrics:
    """Raw counts for one (segment, language, tokenizer) triple.

    Deliberately stores counts rather than ratios. Ratios are computed at
    aggregation time from summed counts, because the mean of per-segment ratios
    is not the corpus ratio — short segments would carry the same weight as long
    ones and skew the result. Keeping counts lets the aggregator choose.
    """

    corpus: str
    seg_id: str
    lang: str
    tokenizer: str

    n_tokens: int
    n_words: int
    n_chars: int
    n_bytes: int
    n_graphemes: int

    n_byte_fragments: int
    n_unk: int

    char_loss: float
    """Fraction of input characters destroyed by encode-then-decode.

    See :meth:`~tokfair.tokenizers.base.Tokenizer.reconstruction_loss`. Kept as
    a rate rather than a boolean because "loses 0.4% of characters, all of them
    curly quotes" and "loses 90% of characters because the script is unknown"
    are different findings, and a boolean collapses them.
    """
    loss_checked: bool
    """Whether reconstruction was actually measured for this segment.

    The check costs an extra encode and decode per segment, roughly doubling
    benchmark runtime, so the harness samples it. Rows where this is ``False``
    carry ``char_loss = 0.0`` as a placeholder and must be excluded from loss
    aggregates — otherwise unchecked segments would be silently counted as
    lossless and dilute the rate toward zero.
    """

    @property
    def roundtrip_ok(self) -> bool:
        return self.char_loss == 0.0

    @property
    def fertility(self) -> float:
        return self.n_tokens / self.n_words if self.n_words else float("nan")

    @property
    def tokens_per_char(self) -> float:
        return self.n_tokens / self.n_chars if self.n_chars else float("nan")

    @property
    def tokens_per_grapheme(self) -> float:
        return self.n_tokens / self.n_graphemes if self.n_graphemes else float("nan")

    @property
    def bytes_per_token(self) -> float:
        return self.n_bytes / self.n_tokens if self.n_tokens else float("nan")

    @property
    def byte_fragment_rate(self) -> float:
        return self.n_byte_fragments / self.n_tokens if self.n_tokens else float("nan")

    @property
    def unk_rate(self) -> float:
        return self.n_unk / self.n_tokens if self.n_tokens else float("nan")


def measure_segment(
    text: str,
    *,
    tok: Tokenizer,
    lang: str,
    seg_id: str,
    corpus: str,
    check_loss: bool = True,
) -> SegmentMetrics:
    """Measure one segment under one tokenizer.

    ``check_loss`` controls the reconstruction check, which is the single most
    expensive part of measurement. The harness enables it on a sample of
    segments per cell rather than all of them; :attr:`SegmentMetrics.loss_checked`
    records which is which.
    """
    ids = tok.encode(text)

    n_frag = 0
    n_unk = 0
    for tid in ids:
        is_frag, is_unk = _fragment_flags(tok, tid)
        n_frag += is_frag
        n_unk += is_unk

    return SegmentMetrics(
        corpus=corpus,
        seg_id=seg_id,
        lang=lang,
        tokenizer=tok.key,
        n_tokens=len(ids),
        n_words=count_words(text),
        n_chars=len(text),
        n_bytes=len(text.encode("utf-8")),
        n_graphemes=count_graphemes(text),
        n_byte_fragments=n_frag,
        n_unk=n_unk,
        char_loss=tok.reconstruction_loss(text) if check_loss else 0.0,
        loss_checked=check_loss,
    )


def byte_fragment_ids(tok: Tokenizer, sample_text: str) -> list[int]:
    """Ids in ``sample_text`` that are byte fragments — for qualitative figures.

    Used by the reporting layer to show *what* a bad tokenization looks like,
    not merely that it is bad: a single Hindi word exploding into a column of
    ``<0xE0>``-style fragments communicates the problem faster than any table.
    """
    return [tid for tid in tok.encode(sample_text) if _fragment_flags(tok, tid)[0]]
