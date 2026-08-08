"""Rényi efficiency of a tokenizer's output distribution.

Why include this at all
-----------------------
Fertility measures how *many* tokens a tokenizer spends. It says nothing about
whether those tokens are *useful*. A tokenizer can achieve low fertility by
allocating a handful of enormous, frequent tokens and leaving everything else to
fragments — compressing well while producing a token distribution so skewed that
a language model learns poorly from it.

Zouhar et al., "Tokenization and the Noiseless Channel" (ACL 2023), show that
Rényi efficiency of the unigram token distribution correlates with downstream
machine-translation quality (Spearman ~0.78) considerably better than
compression rate does. It is the standard intrinsic quality measure that is not
just compression, which is exactly what this project needs: otherwise "my
tokenizer wins on fertility" is unfalsifiable as a quality claim.

Definition
----------
For token distribution :math:`p` over vocabulary :math:`V`, the Rényi entropy of
order :math:`\\alpha` is

.. math::
    H_\\alpha(p) = \\frac{1}{1-\\alpha} \\log \\sum_i p_i^\\alpha

and Rényi *efficiency* normalises it against the maximum achievable entropy:

.. math::
    E_\\alpha(p) = \\frac{H_\\alpha(p)}{\\log |V|}

:math:`\\alpha = 2.5` is the value the paper reports as best-correlating, and is
the default here. :math:`\\alpha > 1` down-weights the long tail, penalising
distributions dominated by a few very frequent tokens.

Normalisation caveat
--------------------
``|V|`` is the *full declared vocabulary*, not the number of token types
observed. This matters and is a deliberate choice: a 256k-vocab tokenizer that
uses only 3k types on Hindi is genuinely wasting its vocabulary on that
language, and normalising by observed types would hide precisely that failure.
:func:`renyi_efficiency` exposes ``observed_only`` for comparison with papers
that normalise the other way.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

import numpy as np

__all__ = ["renyi_entropy", "renyi_efficiency", "token_distribution", "vocab_utilisation"]

DEFAULT_ALPHA = 2.5


def token_distribution(token_ids: Iterable[int]) -> Counter[int]:
    return Counter(token_ids)


def renyi_entropy(counts: Counter[int] | dict[int, int], alpha: float = DEFAULT_ALPHA) -> float:
    """Rényi entropy in nats of the empirical token distribution."""
    total = sum(counts.values())
    if total == 0:
        return float("nan")

    p = np.fromiter(counts.values(), dtype=np.float64, count=len(counts)) / total

    if math.isclose(alpha, 1.0):
        # Shannon limit; p > 0 everywhere since these are observed counts.
        return float(-np.sum(p * np.log(p)))

    # Computed in log-space: p_i**2.5 underflows for rare tokens in a large
    # vocabulary, and naive summation would silently drop the tail that alpha>1
    # is specifically meant to weigh.
    log_sum = float(np.logaddexp.reduce(alpha * np.log(p)))
    return log_sum / (1.0 - alpha)


def renyi_efficiency(
    counts: Counter[int] | dict[int, int],
    n_vocab: int,
    alpha: float = DEFAULT_ALPHA,
    *,
    observed_only: bool = False,
) -> float:
    """Rényi entropy normalised to [0, 1] by the maximum achievable entropy.

    Set ``observed_only=True`` to normalise by the number of distinct token
    types actually seen rather than the declared vocabulary size. Doing so
    measures "how well is the tokenizer using the vocabulary it actually
    deployed here", which flatters tokenizers that ignore the language.
    """
    denom_size = len(counts) if observed_only else n_vocab
    if denom_size <= 1:
        return float("nan")
    h = renyi_entropy(counts, alpha)
    return h / math.log(denom_size)


def vocab_utilisation(counts: Counter[int] | dict[int, int], n_vocab: int) -> float:
    """Fraction of the vocabulary that appears at least once.

    Blunt but immediately interpretable, and it makes the headline finding
    concrete: a 256k-vocab model touching 1.2% of its vocabulary on Malayalam is
    carrying a quarter of a million embeddings it cannot use for that language.
    """
    return len(counts) / n_vocab if n_vocab else float("nan")
