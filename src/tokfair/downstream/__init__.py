"""Downstream language-model evidence that fertility gains are real gains."""

from __future__ import annotations

from tokfair.downstream.lm import (
    LMConfig,
    LMResult,
    bits_per_byte,
    save_results,
    train_and_eval,
)

__all__ = [
    "LMConfig",
    "LMResult",
    "bits_per_byte",
    "save_results",
    "train_and_eval",
]
