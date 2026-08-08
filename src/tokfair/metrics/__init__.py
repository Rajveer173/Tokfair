"""Metrics: per-segment counts, aggregation with uncertainty, and interpretation."""

from __future__ import annotations

from tokfair.metrics.aggregate import (
    aggregate_by_language,
    bootstrap_ratio_ci,
    parity_table,
    to_dataframe,
)
from tokfair.metrics.core import (
    SegmentMetrics,
    byte_fragment_ids,
    clear_fragment_cache,
    count_graphemes,
    count_words,
    measure_segment,
)
from tokfair.metrics.cost import CostEstimate, Pricing, load_pricing
from tokfair.metrics.renyi import (
    renyi_efficiency,
    renyi_entropy,
    token_distribution,
    vocab_utilisation,
)
from tokfair.metrics.vocab import VocabProfile, profile_vocabulary

__all__ = [
    "CostEstimate",
    "Pricing",
    "SegmentMetrics",
    "VocabProfile",
    "aggregate_by_language",
    "bootstrap_ratio_ci",
    "byte_fragment_ids",
    "clear_fragment_cache",
    "count_graphemes",
    "count_words",
    "load_pricing",
    "measure_segment",
    "parity_table",
    "profile_vocabulary",
    "renyi_efficiency",
    "renyi_entropy",
    "to_dataframe",
    "token_distribution",
    "vocab_utilisation",
]
