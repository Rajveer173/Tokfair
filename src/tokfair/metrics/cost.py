"""Turning token counts into the two things users actually feel: money and context.

Fertility is an abstraction. "The same question costs a Malayalam speaker 4x
what it costs an English speaker, and their document fits in a quarter of the
context window" is not. This module does that translation.

Two properties worth stating up front, because they determine how much to trust
the outputs:

* **Ratios are durable, absolute dollars are not.** The cost *ratio* between two
  languages is a property of the tokenizer and does not change when a vendor
  cuts prices. Every headline claim in this project is a ratio for that reason.
  The dollar figures are illustrative and carry their pricing date.

* **Context shrinkage is a hard limit, not a cost.** No amount of budget buys a
  Malayalam user the same usable context as an English user on the same model.
  That makes it arguably the more serious of the two effects, and it is the one
  most often left out of discussions of tokenizer fairness.
"""

from __future__ import annotations

import datetime as _dt
import logging
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

__all__ = ["Pricing", "load_pricing", "CostEstimate", "DEFAULT_PRICING_PATH"]

DEFAULT_PRICING_PATH = Path(__file__).resolve().parents[3] / "configs" / "pricing.yaml"

# Vendor prices move often enough that anything older than this is a liability.
_STALE_AFTER_DAYS = 180


@dataclass(frozen=True)
class CostEstimate:
    """Cost of one workload in one language."""

    model: str
    tokenizer: str
    lang: str
    n_words: int
    n_tokens: int
    input_usd: float
    output_usd_if_equal_length: float
    as_of: str

    @property
    def usd_per_1k_words(self) -> float:
        return self.input_usd / self.n_words * 1000 if self.n_words else float("nan")


@dataclass
class Pricing:
    as_of: str
    currency: str
    models: dict[str, dict]
    context_windows: dict[str, int]

    def __post_init__(self) -> None:
        try:
            age = (_dt.date.today() - _dt.date.fromisoformat(self.as_of)).days
        except ValueError:
            log.warning("pricing as_of=%r is not an ISO date; cannot check staleness",
                        self.as_of)
            return
        if age > _STALE_AFTER_DAYS:
            log.warning(
                "pricing data is %d days old (as_of=%s). Absolute currency figures "
                "are probably wrong; cross-language RATIOS remain valid. Refresh %s.",
                age, self.as_of, DEFAULT_PRICING_PATH,
            )

    @property
    def is_stale(self) -> bool:
        try:
            return (_dt.date.today() - _dt.date.fromisoformat(self.as_of)).days > _STALE_AFTER_DAYS
        except ValueError:
            return True

    # -- lookups ----------------------------------------------------------
    def models_for_tokenizer(self, tok_key: str) -> list[str]:
        return [m for m, spec in self.models.items() if spec.get("tokenizer") == tok_key]

    def context_window(self, tok_key: str) -> int | None:
        return self.context_windows.get(tok_key)

    # -- the two user-facing quantities -----------------------------------
    def estimate(self, model: str, lang: str, n_words: int, n_tokens: int) -> CostEstimate:
        spec = self.models[model]
        return CostEstimate(
            model=model,
            tokenizer=spec["tokenizer"],
            lang=lang,
            n_words=n_words,
            n_tokens=n_tokens,
            input_usd=n_tokens / 1_000_000 * spec["input"],
            output_usd_if_equal_length=n_tokens / 1_000_000 * spec["output"],
            as_of=self.as_of,
        )

    def usable_context_words(self, tok_key: str, tokens_per_word: float) -> float | None:
        """How many words of this language fit in the model's context window.

        This is the number that makes the tax concrete for anyone who has tried
        to summarise a long document in an Indian language: the window is
        advertised in tokens, but what the user has is words.
        """
        window = self.context_window(tok_key)
        if window is None or not tokens_per_word or tokens_per_word != tokens_per_word:
            return None
        return window / tokens_per_word


def load_pricing(path: Path | str | None = None) -> Pricing:
    path = Path(path) if path else DEFAULT_PRICING_PATH
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Pricing(
        as_of=str(data["as_of"]),
        currency=data.get("currency", "USD"),
        models=data.get("models", {}),
        context_windows=data.get("context_windows", {}),
    )
