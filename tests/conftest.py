"""Shared fixtures.

Tests use fake tokenizers with hand-verifiable behaviour rather than downloading
real ones. Metric correctness is a property of the metric code, and testing it
against a 256k-vocab model would make the suite slow, network-dependent, and
unable to assert exact expected values.
"""

from __future__ import annotations

import pytest

from tokfair.tokenizers.base import Tokenizer, TokenizerInfo


class CharTokenizer(Tokenizer):
    """One token per character. Fertility equals characters per word exactly."""

    def __init__(self, key: str = "char") -> None:
        super().__init__(
            TokenizerInfo(
                key=key, display="Char", family="test", n_vocab=1114112,
                algorithm="byte", fallback="byte", source="test",
            )
        )

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)

    def id_to_piece(self, token_id: int) -> str:
        return chr(token_id)


class WordTokenizer(Tokenizer):
    """One token per whitespace-delimited chunk. Fertility is ~1.0."""

    def __init__(self, key: str = "word") -> None:
        super().__init__(
            TokenizerInfo(
                key=key, display="Word", family="test", n_vocab=100000,
                algorithm="unigram", fallback="unk", source="test",
            )
        )
        self._vocab: dict[str, int] = {}
        self._inv: dict[int, str] = {}

    def encode(self, text: str) -> list[int]:
        ids = []
        for w in text.split():
            if w not in self._vocab:
                idx = len(self._vocab)
                self._vocab[w] = idx
                self._inv[idx] = w
            ids.append(self._vocab[w])
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._inv.get(i, "<unk>") for i in ids)

    def id_to_piece(self, token_id: int) -> str:
        return self._inv.get(token_id, "<unk>")


class LossyTokenizer(Tokenizer):
    """Deletes every character in ``drop``. Models genuine information loss."""

    def __init__(self, drop: str = "“”–") -> None:
        super().__init__(
            TokenizerInfo(
                key="lossy", display="Lossy", family="test", n_vocab=1114112,
                algorithm="unigram", fallback="drop", source="test",
            )
        )
        self._drop = set(drop)

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text if c not in self._drop]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)

    def id_to_piece(self, token_id: int) -> str:
        return chr(token_id)


class DecoratingTokenizer(Tokenizer):
    """Loses nothing but its decoder inserts '##' markers, like IndicBERT.

    Exists to pin the asymmetry in reconstruction_loss: additions are not loss.
    """

    def __init__(self) -> None:
        super().__init__(
            TokenizerInfo(
                key="decorating", display="Decorating", family="test", n_vocab=1114112,
                algorithm="wordpiece", fallback="unk", source="test",
            )
        )

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids: list[int]) -> str:
        return " ##".join(chr(i) for i in ids)

    def id_to_piece(self, token_id: int) -> str:
        return chr(token_id)


@pytest.fixture
def char_tok() -> CharTokenizer:
    return CharTokenizer()


@pytest.fixture
def word_tok() -> WordTokenizer:
    return WordTokenizer()


@pytest.fixture
def lossy_tok() -> LossyTokenizer:
    return LossyTokenizer()


@pytest.fixture
def decorating_tok() -> DecoratingTokenizer:
    return DecoratingTokenizer()
