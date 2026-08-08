"""Uniform adapter interface over tokenizers with incompatible APIs.

tiktoken, HuggingFace ``tokenizers``, and SentencePiece disagree about almost
everything: whether special tokens are added by default, whether unknown bytes
fall back or map to ``<unk>``, whether ``vocab_size`` counts added tokens. Those
disagreements are exactly the kind of thing that silently corrupts a benchmark —
an off-by-two from special tokens is a 30% error on a six-token sentence.

This module pins the contract:

* :meth:`Tokenizer.encode` returns content token ids ONLY. No BOS, no EOS, no
  language tags. NLLB and mT5 add these by default and would otherwise inflate
  every Indic count against GPT-2, which adds none.
* :meth:`Tokenizer.n_vocab` is the true id space, including added tokens.
* :attr:`TokenizerInfo.fallback` records what happens to unrepresentable text,
  because byte-fallback and ``<unk>`` have opposite implications: byte-fallback
  is expensive but lossless, ``<unk>`` is cheap but destroys information. A
  tokenizer that scores well on fertility by discarding Santali is not good at
  Santali, and only this field catches that.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

__all__ = ["Tokenizer", "TokenizerInfo", "Fallback", "Algorithm"]

Fallback = Literal["byte", "unk", "drop", "unknown"]
Algorithm = Literal["bpe", "unigram", "wordpiece", "byte", "unknown"]


@dataclass(frozen=True)
class TokenizerInfo:
    """Static description of a tokenizer under test."""

    key: str  # stable identifier used in results tables
    display: str  # human-readable name for plots
    family: str  # "openai" | "meta" | "google" | ... — for grouping
    n_vocab: int
    algorithm: Algorithm
    fallback: Fallback
    source: str  # repo id or tiktoken encoding name
    released: str = ""  # YYYY-MM, for the "is this improving over time?" analysis
    multilingual_intent: bool = False
    """Whether the vendor claims multilingual coverage.

    Used to separate two very different failure modes: a tokenizer that is bad
    at Hindi because it never tried (GPT-2), versus one that is bad at Hindi
    despite claiming multilingual support. Only the second is a broken promise.
    """
    notes: str = ""


class Tokenizer(ABC):
    """Minimal, strictly-specified tokenizer surface."""

    def __init__(self, info: TokenizerInfo) -> None:
        self.info = info

    @property
    def key(self) -> str:
        return self.info.key

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Encode to content token ids, with NO special tokens added."""

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Decode ids back to text, skipping special tokens."""

    @abstractmethod
    def id_to_piece(self, token_id: int) -> str:
        """Surface form of a single id, for qualitative inspection."""

    @property
    def n_vocab(self) -> int:
        return self.info.n_vocab

    # -- shared behaviour -------------------------------------------------
    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Default is a loop; fast backends override for real batching."""
        return [self.encode(t) for t in texts]

    def reconstruction_loss(self, text: str) -> float:
        """Fraction of input characters that do not survive encode-then-decode.

        This is the lossiness check that ``fallback`` only describes in the
        abstract. Run per-language it answers whether a tokenizer can represent
        a script at all — one that silently maps Ol Chiki to ``<unk>`` scores
        beautifully on fertility while being useless for Santali, and only this
        catches it.

        Loss is measured **directionally**, as a character multiset: how much of
        the input fails to appear in the output. Anything the detokenizer *adds*
        is ignored. That asymmetry is the whole point, and an earlier
        equality-based version got it wrong in both directions:

        * IndicBERT's decoder emits WordPiece continuation markers literally,
          returning ``लगा ##ओ`` for ``लगाओ``. Exact comparison called that a 55%
          failure rate on Hindi — a false accusation against one of the two
          reference tokenizers, and one that would have discredited the paper's
          own baseline. Nothing is lost there; ``#`` is merely added.
        * NLLB's SentencePiece normaliser genuinely deletes ``“`` and ``–``.
          That is real, if minor, loss and must still be reported.

        Whitespace is excluded (detokenizers legitimately renormalise it) and
        text is NFC-normalised first, since NFC/NFD are Unicode-equivalent and
        the distinction arises constantly with Indic combining marks.

        Returns 0.0 for a perfect roundtrip and 1.0 if nothing survives.
        """
        import re
        import unicodedata
        from collections import Counter

        def norm(s: str) -> Counter[str]:
            return Counter(re.sub(r"\s+", "", unicodedata.normalize("NFC", s)))

        want = norm(text)
        total = sum(want.values())
        if total == 0:
            return 0.0

        try:
            got = norm(self.decode(self.encode(text)))
        except Exception:  # noqa: BLE001 - a crash means nothing survived
            return 1.0

        # Counter subtraction keeps only positive counts: exactly the characters
        # present in the input more often than in the output.
        lost = sum((want - got).values())
        return lost / total

    def roundtrip_ok(self, text: str) -> bool:
        """Whether encode-then-decode preserves every input character."""
        return self.reconstruction_loss(text) == 0.0

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.info.key} vocab={self.n_vocab}>"
