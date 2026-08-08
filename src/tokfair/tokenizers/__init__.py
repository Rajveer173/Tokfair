"""Tokenizer adapters and registry."""

from __future__ import annotations

from tokfair.tokenizers.adapters import (
    HFAdapter,
    LocalAdapter,
    TiktokenAdapter,
    load_adapter,
)
from tokfair.tokenizers.base import Algorithm, Fallback, Tokenizer, TokenizerInfo
from tokfair.tokenizers.registry import (
    MIRRORS,
    TOKENIZERS,
    get_tokenizer,
    load_all,
    register,
    verify_mirrors,
)

__all__ = [
    "Algorithm",
    "Fallback",
    "HFAdapter",
    "LocalAdapter",
    "MIRRORS",
    "TOKENIZERS",
    "TiktokenAdapter",
    "Tokenizer",
    "TokenizerInfo",
    "get_tokenizer",
    "load_adapter",
    "load_all",
    "register",
    "verify_mirrors",
]
