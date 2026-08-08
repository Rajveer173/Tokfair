"""Aggregation and uncertainty.

Two statistical decisions here shape every number the project reports.

**Ratio of sums, not mean of ratios.** To get corpus-level fertility we compute
``sum(tokens) / sum(words)``, never ``mean(tokens_i / words_i)``. The two differ,
and the second is wrong for this purpose: it weights a four-word sentence
identically to a forty-word one, and short segments have both noisier and
systematically higher ratios because leading-space and sentence-initial effects
are amortised over less text. The ratio of sums is the quantity that actually
predicts a user's bill.

**Bootstrap confidence intervals over segments.** A point estimate on 997
sentences invites "is that difference real?", and the honest answer requires an
interval. We resample *segments* with replacement — not tokens, not words —
because the segment is the unit of independent sampling in a parallel corpus.
Resampling tokens would treat a 40-token sentence as 40 independent draws and
produce intervals several times too narrow.

For paired quantities like parity, the two languages are resampled **together**
on shared segment ids. Hindi and English measured on the same sentence are
positively correlated; resampling them independently would inflate the variance
of their ratio and understate the significance of the gap.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict

import numpy as np
import pandas as pd

from tokfair.metrics.core import SegmentMetrics

__all__ = [
    "to_dataframe",
    "aggregate_by_language",
    "parity_table",
    "bootstrap_ratio_ci",
    "DEFAULT_SEED",
    "DEFAULT_N_BOOT",
]

DEFAULT_SEED = 20240817
DEFAULT_N_BOOT = 2000

# Count columns that aggregate by summation.
_COUNTS = [
    "n_tokens", "n_words", "n_chars", "n_bytes", "n_graphemes",
    "n_byte_fragments", "n_unk",
]


def to_dataframe(metrics: Sequence[SegmentMetrics]) -> pd.DataFrame:
    if not metrics:
        return pd.DataFrame(
            columns=[
                "corpus", "seg_id", "lang", "tokenizer", *_COUNTS, "char_loss", "loss_checked",
            ]
        )
    return pd.DataFrame([asdict(m) for m in metrics])


def bootstrap_ratio_ci(
    numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    ci: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """Return ``(point, lo, hi)`` for ``sum(num) / sum(den)``.

    Resamples index positions once and applies the same draw to both arrays, so
    paired observations stay paired.
    """
    n = len(numerator)
    if n == 0 or denominator.sum() == 0:
        return float("nan"), float("nan"), float("nan")

    point = float(numerator.sum() / denominator.sum())
    if n == 1:
        return point, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    num_sums = numerator[idx].sum(axis=1)
    den_sums = denominator[idx].sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(den_sums > 0, num_sums / den_sums, np.nan)

    alpha = (1.0 - ci) / 2.0
    lo, hi = np.nanpercentile(ratios, [100 * alpha, 100 * (1 - alpha)])
    return point, float(lo), float(hi)


def _loss_columns(g: pd.DataFrame) -> dict[str, float]:
    """Reconstruction-loss summary over the sampled subset only.

    Segments where the check was skipped carry ``char_loss = 0.0`` as a
    placeholder. Including them would count "not measured" as "lossless" and
    drag every loss rate toward zero in proportion to the sampling rate — which
    would make a tokenizer look *better* the less we checked it.
    """
    checked = g[g["loss_checked"]] if "loss_checked" in g.columns else g.iloc[:0]
    n = len(checked)
    if n == 0:
        return {
            "n_loss_checked": 0,
            "char_loss_rate": float("nan"),
            "segments_with_loss": float("nan"),
        }
    return {
        "n_loss_checked": n,
        # Mean fraction of characters destroyed, over checked segments.
        "char_loss_rate": float(checked["char_loss"].mean()),
        # Fraction of segments that lost anything at all — separates "rare but
        # total" failures from "pervasive but tiny" ones.
        "segments_with_loss": float((checked["char_loss"] > 0).mean()),
    }


def aggregate_by_language(
    df: pd.DataFrame,
    *,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Corpus-level metrics for each (tokenizer, language) cell."""
    if df.empty:
        return pd.DataFrame()

    rows = []
    for (tok, lang), g in df.groupby(["tokenizer", "lang"], sort=True):
        tokens = g["n_tokens"].to_numpy()
        words = g["n_words"].to_numpy()
        chars = g["n_chars"].to_numpy()
        graph = g["n_graphemes"].to_numpy()
        byts = g["n_bytes"].to_numpy()

        fert, fert_lo, fert_hi = bootstrap_ratio_ci(tokens, words, n_boot=n_boot, seed=seed)
        tpc, tpc_lo, tpc_hi = bootstrap_ratio_ci(tokens, chars, n_boot=n_boot, seed=seed)

        total_tokens = int(tokens.sum())
        rows.append(
            {
                "tokenizer": tok,
                "lang": lang,
                "n_segments": len(g),
                "n_tokens": total_tokens,
                "n_words": int(words.sum()),
                "n_chars": int(chars.sum()),
                "n_bytes": int(byts.sum()),
                "fertility": fert,
                "fertility_lo": fert_lo,
                "fertility_hi": fert_hi,
                "tokens_per_char": tpc,
                "tokens_per_char_lo": tpc_lo,
                "tokens_per_char_hi": tpc_hi,
                "tokens_per_grapheme": (
                    total_tokens / graph.sum() if graph.sum() else float("nan")
                ),
                "bytes_per_token": byts.sum() / total_tokens if total_tokens else float("nan"),
                "utf8_bytes_per_char": (
                    byts.sum() / chars.sum() if chars.sum() else float("nan")
                ),
                "byte_fragment_rate": (
                    g["n_byte_fragments"].sum() / total_tokens if total_tokens else float("nan")
                ),
                "unk_rate": g["n_unk"].sum() / total_tokens if total_tokens else float("nan"),
                **_loss_columns(g),
            }
        )
    return pd.DataFrame(rows)


def parity_table(
    df: pd.DataFrame,
    *,
    reference: str = "eng_Latn",
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """The headline metric: tokens spent per token of equivalent English.

    Restricted to segment ids where *both* the language and the reference were
    measured under the *same* tokenizer, so the comparison is always on parallel
    text. Segments missing on either side are dropped rather than filled, and
    the retained count is reported so a thin overlap is visible.

    A parity of 3.0 means: the same meaning, in this language, costs three times
    as many tokens as it does in English.
    """
    if df.empty:
        return pd.DataFrame()

    out = []
    for tok, g in df.groupby("tokenizer", sort=True):
        ref = g[g["lang"] == reference].set_index("seg_id")
        if ref.empty:
            continue

        for lang, gl in g.groupby("lang", sort=True):
            if lang == reference:
                continue
            gl = gl.set_index("seg_id")
            shared = gl.index.intersection(ref.index)
            if len(shared) == 0:
                continue

            lang_tokens = gl.loc[shared, "n_tokens"].to_numpy(dtype=np.float64)
            ref_tokens = ref.loc[shared, "n_tokens"].to_numpy(dtype=np.float64)
            point, lo, hi = bootstrap_ratio_ci(
                lang_tokens, ref_tokens, n_boot=n_boot, seed=seed
            )

            # Character-normalised parity: divides out the fact that a
            # translation may legitimately need more or fewer characters to say
            # the same thing. What remains is closer to pure tokenizer effect.
            lang_chars = gl.loc[shared, "n_chars"].to_numpy(dtype=np.float64)
            ref_chars = ref.loc[shared, "n_chars"].to_numpy(dtype=np.float64)
            char_ratio = (
                lang_chars.sum() / ref_chars.sum() if ref_chars.sum() else float("nan")
            )

            out.append(
                {
                    "tokenizer": tok,
                    "lang": lang,
                    "n_segments": int(len(shared)),
                    "parity": point,
                    "parity_lo": lo,
                    "parity_hi": hi,
                    "char_ratio": char_ratio,
                    "parity_per_char": point / char_ratio if char_ratio else float("nan"),
                    "lang_tokens": int(lang_tokens.sum()),
                    "ref_tokens": int(ref_tokens.sum()),
                }
            )
    return pd.DataFrame(out)
