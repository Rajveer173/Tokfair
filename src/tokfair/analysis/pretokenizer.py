r"""Pre-tokenizer analysis: the structural ceiling on Indic tokenization.

The finding
-----------
Before BPE merges anything, a pre-tokenizer splits text into chunks, and **merges
can never cross a chunk boundary**. So whatever the pre-tokenizer produces is a
hard *floor* on the final token count, regardless of vocabulary size.

Most byte-level BPE tokenizers grab word runs with ``\p{L}+``. Unicode combining
marks are category **M**, not L. In an abugida this is fatal: ``विशाल`` is
व(Lo) ि(Mc) श(Lo) ा(Mc) ल(Lo), so ``\p{L}+`` severs every matra from its
consonant *before BPE runs*::

    GPT-2   \p{L}++                    -> ['व', 'ि', 'श', 'ा', 'ल']   (5)
    GPT-4   [^\r\n\p{L}\p{N}]?+\p{L}++ -> ['व', 'िश', 'ाल']            (3)
    GPT-4o  ...\p{M}...                -> ['विशाल']                    (1)

GPT-4's optional leading non-letter lets exactly one mark attach — a partial,
apparently incidental improvement. GPT-4o's regex admits ``\p{M}`` explicitly and
keeps the word whole.

Why this matters for the project's argument
-------------------------------------------
It separates two explanations that the fertility table alone cannot: a tokenizer
can be bad at Hindi because its **vocabulary** lacks Hindi, or because its
**pre-tokenizer** forbids Hindi tokens from ever forming. These call for
different fixes, and the second is invisible to anyone who only counts tokens.

It also yields a falsifiable prediction: the penalty should scale with a
language's *combining-mark density*. Malayalam and Tamil stack more marks per
word than Hindi, so mark-severing tokenizers should degrade further on them —
which is exactly the Llama 3 pattern (Hindi 2.4x, Malayalam 7.0x) despite a
128k vocabulary. :func:`mark_density` measures the predictor.

And it implies a cheap fix, testable as a controlled experiment: add ``\p{M}`` to
the character class, change nothing else, and retrain at identical vocabulary
size. See :mod:`tokfair.training.ablations`.
"""

from __future__ import annotations

import json
import logging
import unicodedata
from dataclasses import dataclass
from typing import Literal

import regex as re

from tokfair.metrics.core import count_words
from tokfair.tokenizers.base import Tokenizer

log = logging.getLogger(__name__)

__all__ = [
    "GPT2_PATTERN",
    "LLAMA3_PATTERN",
    "MARK_AWARE_PATTERN",
    "MARK_PROBES",
    "PreTokenizerSpec",
    "TaxDecomposition",
    "extract_spec",
    "fragmentation",
    "mark_density",
    "pretokenize",
]

Kind = Literal["regex", "whitespace", "metaspace", "none", "unknown"]

# The three patterns the controlled experiment compares. GPT2 and LLAMA3 are
# verbatim from the shipped tokenizers; MARK_AWARE is LLAMA3 with \p{M} added to
# the letter class and nothing else changed, so any difference it produces is
# attributable to that single edit.
GPT2_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++"""
    r"""| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s"""
)
LLAMA3_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
MARK_AWARE_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


# Single words in mark-heavy scripts, used to test mark handling behaviourally.
# Each is one orthographic word whose letters are interleaved with category-M
# combining marks, so a pre-tokenizer that severs marks cannot return it whole.
MARK_PROBES: tuple[str, ...] = (
    "विशाल",      # Devanagari: व ि श ा ल
    "பெரிய",      # Tamil
    "മലയാളം",     # Malayalam
    "తెలుగు",      # Telugu
)


@dataclass(frozen=True)
class PreTokenizerSpec:
    """How a tokenizer chunks text before its subword model runs."""

    tokenizer: str
    kind: Kind
    pattern: str | None = None
    handles_marks: bool = False
    """Whether combining marks stay attached to their base consonant.

    Determined **behaviourally**, by pre-tokenizing :data:`MARK_PROBES` and
    checking whether each single word survives as one chunk. An earlier version
    inspected the pattern text for ``\\p{M}`` and got BLOOM wrong: BLOOM's regex
    is a *negated* class that splits on delimiters (including the danda ``।``)
    and never constrains to ``\\p{L}`` at all, so it has no ceiling despite
    containing no ``\\p{M}``. Its measured Hindi parity of 1.27 confirms this.
    Behaviour is what matters, and behaviour is what we measure.
    """
    detail: str = ""
    parseable: bool = True
    """Whether the chunking could be reproduced at all.

    False when a regex uses syntax Python cannot compile — BLOOM's pattern uses
    Rust's nested character classes. Such tokenizers still report correctly
    because HuggingFace backends are driven through their own pre-tokenizer
    rather than a reimplementation of their regex.
    """

    @property
    def has_structural_ceiling(self) -> bool:
        """Whether this pre-tokenizer forbids whole-word Indic tokens outright."""
        return self.parseable and not self.handles_marks


def _hf_backend(tok: Tokenizer):
    hf = getattr(tok, "_tok", None)
    return getattr(hf, "backend_tokenizer", None) or getattr(hf, "_tokenizer", None)


def _splitter_for(tok: Tokenizer):
    """Return ``(splitter, kind, pattern, detail, parseable)`` for a tokenizer.

    Prefers the tokenizer's *own* pre-tokenizer over reimplementing its regex.
    HuggingFace exposes ``pre_tokenize_str``, which is authoritative and immune
    to regex-dialect differences between Rust and Python.
    """
    # -- tiktoken: no backend object, so use the encoding pattern ----------
    enc = getattr(tok, "_enc", None)
    if enc is not None and hasattr(enc, "_pat_str"):
        pat = enc._pat_str
        try:
            rx = re.compile(pat)
        except re.error as exc:
            log.warning("%s: uncompilable tiktoken pattern (%s)", tok.key, exc)
            return None, "regex", pat, "uncompilable", False
        return (lambda s: rx.findall(s)), "regex", pat, "tiktoken encoding pattern", True

    # -- huggingface: drive the real pre-tokenizer -------------------------
    backend = _hf_backend(tok)
    if backend is None:
        return None, "unknown", None, "no backend", False

    pre = getattr(backend, "pre_tokenizer", None)
    if pre is None:
        return (lambda s: [s]), "none", None, "no pre_tokenizer", True

    # Describe the scheme by walking the serialised config, for the report.
    kinds: list[str] = []
    pattern: str | None = None
    try:
        cfg = json.loads(backend.to_str()).get("pre_tokenizer")

        def walk(n) -> None:
            nonlocal pattern
            if isinstance(n, dict):
                if t := n.get("type"):
                    kinds.append(t)
                if n.get("type") == "Split" and isinstance(n.get("pattern"), dict):
                    pattern = pattern or n["pattern"].get("Regex")
                for v in n.values():
                    walk(v)
            elif isinstance(n, list):
                for v in n:
                    walk(v)

        walk(cfg)
    except Exception:  # noqa: BLE001 - description only, never fatal
        pass

    def split(s: str) -> list[str]:
        # Slice the ORIGINAL string using the returned offsets rather than
        # taking the reported piece text. Byte-level pre-tokenizers report
        # pieces in their internal encoding — 'विशाल' comes back as
        # 'à¤µà¤¿à¤¶à¤¾à¤²' and a space as 'Ġ' — which is unreadable in reports
        # and, worse, breaks whitespace detection: 'Ġ' is Unicode category Lu,
        # so .strip() cannot tell it is a space, and standalone space chunks
        # were being counted as word fragments. Offsets sidestep all of it.
        return [s[start:end] for _piece, (start, end) in pre.pre_tokenize_str(s)]

    if pattern:
        kind: Kind = "regex"
    elif "Metaspace" in kinds:
        kind = "metaspace"
    elif kinds:
        kind = "whitespace"
    else:
        kind = "none"

    return split, kind, pattern, "+".join(dict.fromkeys(kinds)), True


# Cache of tokenizer key -> splitter callable, populated by extract_spec.
_SPLITTERS: dict[str, object] = {}


def _probe_handles_marks(splitter) -> bool:
    """Whether every mark-heavy probe word survives pre-tokenization intact."""
    if splitter is None:
        return False
    for word in MARK_PROBES:
        try:
            chunks = [c for c in splitter(word) if c.strip()]
        except Exception:  # noqa: BLE001
            return False
        if len(chunks) != 1:
            return False
    return True


def extract_spec(tok: Tokenizer) -> PreTokenizerSpec:
    """Recover the pre-tokenization scheme, and test it against combining marks."""
    splitter, kind, pattern, detail, parseable = _splitter_for(tok)
    _SPLITTERS[tok.key] = splitter
    return PreTokenizerSpec(
        tokenizer=tok.key,
        kind=kind,
        pattern=pattern,
        handles_marks=_probe_handles_marks(splitter),
        detail=detail,
        parseable=parseable,
    )


def pretokenize(text: str, spec: PreTokenizerSpec) -> list[str]:
    """Apply a pre-tokenizer's chunking, ignoring the subword model.

    Uses the cached splitter captured by :func:`extract_spec` when available,
    falling back to the recorded pattern for specs built by hand (as the tests
    and the controlled ablation do).
    """
    splitter = _SPLITTERS.get(spec.tokenizer)
    if splitter is not None:
        return splitter(text)
    if spec.kind == "regex" and spec.pattern:
        return re.findall(spec.pattern, text)
    if spec.kind in ("whitespace", "metaspace"):
        return text.split()
    return [text]


_WORD_CHAR = re.compile(r"[\p{L}\p{M}\p{N}]")


def fragmentation(text: str, spec: PreTokenizerSpec) -> float:
    """Word-bearing pre-tokens per word — the floor BPE merges cannot go below.

    A value of 1.0 means the pre-tokenizer hands whole words to the subword
    model, which is then free to represent each word as a single token. A value
    of 5.0 means the model receives five fragments per word and can emit no
    fewer than five tokens for it, whatever its vocabulary contains.

    Chunks with no word characters are excluded. Standalone whitespace chunks
    are a stylistic difference between pre-tokenizers, not word fragmentation:
    DeepSeek emits each space as its own chunk, which inflated its apparent
    floor to 1.8 and wrongly implied a structural problem, when in fact it keeps
    Indic words whole and its high fertility is purely a vocabulary shortfall.
    """
    n_words = count_words(text)
    if not n_words:
        return float("nan")
    chunks = [c for c in pretokenize(text, spec) if _WORD_CHAR.search(c)]
    return len(chunks) / n_words


@dataclass(frozen=True)
class TaxDecomposition:
    """Splits a language's token cost into its two independent causes.

    ``floor``
        Tokens per word forced by the pre-tokenizer. No vocabulary, at any size,
        can go below this. Fixing it means editing a regex.
    ``headroom``
        ``fertility - floor``: the additional cost from the vocabulary not
        containing the language's subwords. Fixing it means retraining with
        better data or allocation.

    The split matters because the two have different fixes and different costs,
    and the fertility table alone cannot distinguish them. Llama 3 on Hindi is
    almost entirely structural (floor 2.00, fertility 2.00 — the floor is
    exactly binding). Llama 2 on Hindi is almost entirely vocabulary (Metaspace
    imposes no floor, yet fertility is 5.24). They look similar in a benchmark
    and require completely different remedies.
    """

    tokenizer: str
    lang: str
    floor: float
    fertility: float

    # One pre-token per word is the ideal, not a penalty: it means the subword
    # model receives whole words and *may* emit one token each. Penalties are
    # therefore measured as excess above 1.0, not as absolute magnitude. An
    # earlier version used floor/fertility directly and credited IndicBERT with
    # "82% structural damage" for having a perfect floor of 1.0.
    IDEAL_FLOOR = 1.0

    @property
    def excess(self) -> float:
        """Tokens per word beyond the one-token-per-word ideal."""
        return max(0.0, self.fertility - self.IDEAL_FLOOR)

    @property
    def structural_penalty(self) -> float:
        """Excess forced by the pre-tokenizer. Removable by editing a regex."""
        return max(0.0, self.floor - self.IDEAL_FLOOR)

    @property
    def vocabulary_penalty(self) -> float:
        """Excess from the vocabulary lacking this language's subwords.

        Measured against ``max(floor, 1.0)``: when the pre-tokenizer already
        forces fragmentation, only the cost *above* that floor is the
        vocabulary's fault.
        """
        return max(0.0, self.fertility - max(self.floor, self.IDEAL_FLOOR))

    @property
    def structural_share(self) -> float:
        """Fraction of the excess cost attributable to the pre-tokenizer.

        1.0 means fixing the regex alone would recover everything; 0.0 means the
        pre-tokenizer is blameless and the vocabulary is the whole problem.
        """
        if self.excess <= 0:
            return 0.0
        return min(1.0, self.structural_penalty / self.excess)

    @property
    def headroom(self) -> float:
        """Raw gap between measured fertility and the floor. Must never be negative."""
        return self.fertility - self.floor

    @property
    def floor_is_binding(self) -> bool:
        """Whether fertility sits at the floor, i.e. vocabulary is not the constraint."""
        return abs(self.headroom) < 0.05 * max(self.fertility, 1e-9)


def mark_density(text: str) -> float:
    """Fraction of characters that are Unicode combining marks (category M).

    The predictor for how much a mark-severing pre-tokenizer will hurt a
    language: near 0 for Latin, ~0.25 for Devanagari, higher for Malayalam and
    Tamil, which stack more marks per syllable.
    """
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(unicodedata.category(c).startswith("M") for c in chars) / len(chars)
