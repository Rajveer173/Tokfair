"""Concrete adapters: tiktoken and HuggingFace.

Each adapter is responsible for normalising away its backend's defaults so that
:meth:`Tokenizer.encode` means the same thing everywhere. The per-backend
gotchas are documented inline, because every one of them is a silent
off-by-N on the headline numbers if it is missed.
"""

from __future__ import annotations

import logging

from tokfair.tokenizers.base import Tokenizer, TokenizerInfo

log = logging.getLogger(__name__)

__all__ = ["TiktokenAdapter", "HFAdapter", "load_adapter"]


class TiktokenAdapter(Tokenizer):
    """OpenAI's tiktoken (GPT-2 through GPT-4o).

    tiktoken adds no special tokens on ``encode`` and byte-falls-back by
    construction (all its vocabularies are byte-level BPE), so it needs the
    least normalisation. ``disallowed_special=()`` stops it raising when the
    corpus happens to contain a literal ``<|endoftext|>``.
    """

    def __init__(self, info: TokenizerInfo) -> None:
        import tiktoken

        super().__init__(info)
        self._enc = tiktoken.get_encoding(info.source)

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, disallowed_special=())

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self._enc.encode_batch(texts, disallowed_special=())

    def decode(self, ids: list[int]) -> str:
        return self._enc.decode(ids)

    def id_to_piece(self, token_id: int) -> str:
        return self._enc.decode_single_token_bytes(token_id).decode("utf-8", errors="replace")

    @property
    def n_vocab(self) -> int:
        return self._enc.n_vocab


class HFAdapter(Tokenizer):
    """HuggingFace ``AutoTokenizer``.

    Two corrections applied here, both load-bearing:

    1. ``add_special_tokens=False``. NLLB prepends a language tag, mT5 appends
       ``</s>``, BERT-family models add ``[CLS]``/``[SEP]``. Left on, these add
       1-2 tokens to every segment — which on a short sentence is a double-digit
       percentage error, and it lands unevenly across tokenizers.

    2. ``len(tokenizer)`` rather than ``tokenizer.vocab_size`` for the vocabulary
       size. ``vocab_size`` excludes added/special tokens on most
       implementations, understating the real id space by anywhere from 2 to
       several hundred. Since we compare fertility *at a given vocab budget*,
       getting the denominator wrong would distort the central comparison.
    """

    def __init__(self, info: TokenizerInfo) -> None:
        from transformers import AutoTokenizer

        super().__init__(info)
        self._tok = AutoTokenizer.from_pretrained(
            info.source,
            trust_remote_code=False,
            use_fast=True,
        )

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self._tok(texts, add_special_tokens=False)["input_ids"]

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)

    def id_to_piece(self, token_id: int) -> str:
        return self._tok.convert_ids_to_tokens(token_id)

    @property
    def n_vocab(self) -> int:
        return len(self._tok)

    @property
    def unk_id(self) -> int | None:
        return self._tok.unk_token_id


class LocalAdapter(Tokenizer):
    """A tokenizer trained by this project, loaded from a local ``tokenizer.json``.

    Wraps the raw ``tokenizers.Tokenizer`` rather than going through
    ``AutoTokenizer``, which would require a full model repo layout. Encoding
    adds no special tokens by default at this level, matching the contract the
    other adapters enforce explicitly.
    """

    def __init__(self, info: TokenizerInfo) -> None:
        from tokenizers import Tokenizer as HFTokenizer

        super().__init__(info)
        self._tk = HFTokenizer.from_file(info.source)

    def encode(self, text: str) -> list[int]:
        return self._tk.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [e.ids for e in self._tk.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids, skip_special_tokens=True)

    def id_to_piece(self, token_id: int) -> str:
        return self._tk.id_to_token(token_id) or ""

    @property
    def n_vocab(self) -> int:
        return self._tk.get_vocab_size()

    # Exposed under the same attribute name HFAdapter uses so that
    # tokfair.analysis.pretokenizer can drive the real pre-tokenizer for
    # locally trained tokenizers too, without special-casing them.
    @property
    def _tok(self):  # noqa: D401 - deliberate duck-typing hook
        return _BackendShim(self._tk)


class _BackendShim:
    """Presents a raw tokenizers.Tokenizer with the attribute the analysis expects."""

    def __init__(self, tk) -> None:
        self.backend_tokenizer = tk


def load_adapter(info: TokenizerInfo) -> Tokenizer:
    """Instantiate the right adapter for a registry entry."""
    if info.family == "openai":
        return TiktokenAdapter(info)
    if info.family == "local":
        return LocalAdapter(info)
    return HFAdapter(info)
