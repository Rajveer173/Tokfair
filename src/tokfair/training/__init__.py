"""Training locally-controlled tokenizers, and registering them for evaluation."""

from __future__ import annotations

from tokfair.training.corpus import (
    TRAIN_CACHE,
    WIKI_CODES,
    build_mix,
    fetch_language_text,
    temperature_weights,
)
from tokfair.training.train import ARTIFACTS, TrainedTokenizer, TrainSpec, train_tokenizer

__all__ = [
    "ARTIFACTS",
    "TRAIN_CACHE",
    "WIKI_CODES",
    "TrainSpec",
    "TrainedTokenizer",
    "build_mix",
    "fetch_language_text",
    "register_trained",
    "temperature_weights",
    "train_tokenizer",
]


def register_trained(trained: TrainedTokenizer, *, display: str | None = None) -> str:
    """Add a trained tokenizer to the registry so the harness can evaluate it.

    Returns the registry key. Uses ``family="local"`` so the adapter loader
    routes to :class:`~tokfair.tokenizers.adapters.LocalAdapter`.
    """
    from tokfair.tokenizers.base import TokenizerInfo
    from tokfair.tokenizers.registry import TOKENIZERS, register

    key = trained.spec.name
    if key in TOKENIZERS:
        return key

    spec = trained.spec
    register(
        TokenizerInfo(
            key=key,
            display=display or spec.name,
            family="local",
            n_vocab=trained.n_vocab,
            algorithm=spec.algorithm,  # type: ignore[arg-type]
            fallback="byte" if spec.byte_fallback else "unk",
            source=str(trained.path),
            released="local",
            multilingual_intent=True,
            notes=spec.notes or f"trained locally; fingerprint={spec.fingerprint()}",
        )
    )
    return key
