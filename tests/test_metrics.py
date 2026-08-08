"""Metric correctness against hand-computed values.

If these are wrong, every table in the paper is wrong, and nothing downstream
would reveal it — the numbers would simply be plausible and false.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tokfair.metrics.aggregate import (
    aggregate_by_language,
    bootstrap_ratio_ci,
    parity_table,
    to_dataframe,
)
from tokfair.metrics.core import (
    SegmentMetrics,
    clear_fragment_cache,
    count_graphemes,
    count_words,
    measure_segment,
)
from tokfair.metrics.renyi import renyi_efficiency, renyi_entropy, vocab_utilisation

# ---------------------------------------------------------------------------
# word and grapheme segmentation
# ---------------------------------------------------------------------------

def test_count_words_keeps_combining_marks_attached() -> None:
    """The reason this project cannot use the stdlib `re` module.

    Python's `re` excludes category Mn from \\w, so it splits Devanagari words at
    every matra. That would inflate word counts for exactly the languages under
    study and deflate their measured fertility — biasing the result toward the
    conclusion we are trying to test.
    """
    assert count_words("भारत एक विशाल देश है") == 5
    assert count_words("कि की कु कू के कै को कौ") == 8
    assert count_words("मैं नहीं जाऊँगा") == 3
    assert count_words("India is a vast country") == 5


def test_count_words_ignores_punctuation_and_whitespace() -> None:
    assert count_words("  hello,   world!  ") == 2
    assert count_words("भारत, एक (विशाल) देश!") == 4
    assert count_words("") == 0
    assert count_words("...!?") == 0


def test_count_graphemes_reflects_perceived_characters() -> None:
    """Codepoints overcount Indic text relative to Latin; grapheme clusters do not.

    'कि' is two codepoints (क + ि) but one written unit. 'भारत' is four
    codepoints but three clusters, because the ा matra binds to भ. Character-
    denominated metrics therefore flatter Indic text slightly, which is why
    tokens-per-grapheme is reported alongside tokens-per-character.
    """
    assert len("कि") == 2
    assert count_graphemes("कि") == 1

    assert len("भारत") == 4
    assert count_graphemes("भारत") == 3

    # Latin is unaffected: codepoints and clusters coincide.
    assert count_graphemes("India") == len("India") == 5


# ---------------------------------------------------------------------------
# per-segment measurement
# ---------------------------------------------------------------------------

def test_measure_segment_char_tokenizer_exact(char_tok) -> None:
    clear_fragment_cache()
    text = "भारत एक"  # 4 + 1 space + 2 = 7 chars, 2 words
    m = measure_segment(text, tok=char_tok, lang="hin_Deva", seg_id="s1", corpus="t")
    assert m.n_tokens == 7
    assert m.n_chars == 7
    assert m.n_words == 2
    assert m.n_bytes == len(text.encode("utf-8")) == 19  # 6 Deva chars x3 + 1 space
    assert m.fertility == pytest.approx(3.5)
    assert m.tokens_per_char == pytest.approx(1.0)
    assert m.char_loss == 0.0
    assert m.loss_checked is True


def test_measure_segment_skips_loss_check_when_disabled(lossy_tok) -> None:
    clear_fragment_cache()
    m = measure_segment(
        "he said “hi”", tok=lossy_tok, lang="eng_Latn", seg_id="s", corpus="t",
        check_loss=False,
    )
    assert m.loss_checked is False
    assert m.char_loss == 0.0  # placeholder, must be excluded from aggregates


# ---------------------------------------------------------------------------
# reconstruction loss: direction matters
# ---------------------------------------------------------------------------

def test_decoration_is_not_loss(decorating_tok) -> None:
    """IndicBERT emits '##' markers; that is added text, not destroyed text.

    An equality-based check reported a 55% Hindi failure rate for a tokenizer
    that loses nothing.
    """
    text = "भारत एक विशाल देश है।"
    assert decorating_tok.decode(decorating_tok.encode(text)) != text
    assert decorating_tok.reconstruction_loss(text) == 0.0
    assert decorating_tok.roundtrip_ok(text)


def test_deletion_is_loss(lossy_tok) -> None:
    """NLLB genuinely deletes curly quotes and en-dashes."""
    text = 'he said “hi” – then left'
    loss = lossy_tok.reconstruction_loss(text)
    assert loss > 0
    assert not lossy_tok.roundtrip_ok(text)
    # 3 dropped chars out of 20 non-whitespace characters.
    n_nonspace = len(text.replace(" ", ""))
    assert loss == pytest.approx(3 / n_nonspace)


def test_total_loss_is_one(lossy_tok) -> None:
    assert lossy_tok.reconstruction_loss("“”–") == pytest.approx(1.0)


def test_whitespace_changes_are_not_loss(char_tok) -> None:
    assert char_tok.reconstruction_loss("a b\tc\nd") == 0.0


def test_empty_text_is_lossless(lossy_tok) -> None:
    assert lossy_tok.reconstruction_loss("") == 0.0


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _seg(seg_id, lang, tok, n_tokens, n_words, n_chars=100, loss=0.0, checked=True):
    return SegmentMetrics(
        corpus="t", seg_id=seg_id, lang=lang, tokenizer=tok,
        n_tokens=n_tokens, n_words=n_words, n_chars=n_chars,
        n_bytes=n_chars, n_graphemes=n_chars,
        n_byte_fragments=0, n_unk=0, char_loss=loss, loss_checked=checked,
    )


def test_aggregate_uses_ratio_of_sums_not_mean_of_ratios() -> None:
    """The central statistical choice.

    Segment A: 10 tokens / 1 word  (ratio 10)
    Segment B: 10 tokens / 99 words (ratio ~0.101)

    mean of ratios = 5.05 — dominated by the tiny segment.
    ratio of sums  = 20/100 = 0.2 — what a user's bill actually reflects.
    """
    metrics = [
        _seg("a", "hin_Deva", "t1", n_tokens=10, n_words=1),
        _seg("b", "hin_Deva", "t1", n_tokens=10, n_words=99),
    ]
    agg = aggregate_by_language(to_dataframe(metrics), n_boot=50)
    row = agg.iloc[0]
    assert row["fertility"] == pytest.approx(0.2)
    assert row["fertility"] != pytest.approx(5.05, abs=0.01)


def test_loss_aggregate_excludes_unchecked_segments() -> None:
    """Unchecked segments must not be counted as lossless.

    Otherwise a tokenizer looks better the less of it we measured.
    """
    metrics = [
        _seg("a", "hin_Deva", "t1", 10, 5, loss=1.0, checked=True),
        *[_seg(f"u{i}", "hin_Deva", "t1", 10, 5, loss=0.0, checked=False) for i in range(99)],
    ]
    row = aggregate_by_language(to_dataframe(metrics), n_boot=50).iloc[0]
    assert row["n_loss_checked"] == 1
    assert row["char_loss_rate"] == pytest.approx(1.0)
    assert row["segments_with_loss"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def test_bootstrap_point_estimate_is_ratio_of_sums() -> None:
    num = np.array([1.0, 2.0, 3.0])
    den = np.array([2.0, 2.0, 2.0])
    point, lo, hi = bootstrap_ratio_ci(num, den, n_boot=500)
    assert point == pytest.approx(1.0)
    assert lo <= point <= hi


def test_bootstrap_is_deterministic_under_fixed_seed() -> None:
    """Reproducibility: the same run must yield byte-identical intervals."""
    rng = np.random.default_rng(0)
    num, den = rng.random(60) + 1, rng.random(60) + 1
    a = bootstrap_ratio_ci(num, den, n_boot=400, seed=123)
    b = bootstrap_ratio_ci(num, den, n_boot=400, seed=123)
    c = bootstrap_ratio_ci(num, den, n_boot=400, seed=124)
    assert a == b
    assert a[1] != c[1]


def test_bootstrap_interval_narrows_with_more_data() -> None:
    rng = np.random.default_rng(7)
    small = bootstrap_ratio_ci(rng.random(20) + 1, np.ones(20), n_boot=800, seed=1)
    rng = np.random.default_rng(7)
    big = bootstrap_ratio_ci(rng.random(2000) + 1, np.ones(2000), n_boot=800, seed=1)
    assert (big[2] - big[1]) < (small[2] - small[1])


def test_bootstrap_handles_degenerate_input() -> None:
    assert all(math.isnan(v) for v in bootstrap_ratio_ci(np.array([]), np.array([])))
    point, lo, hi = bootstrap_ratio_ci(np.array([5.0]), np.array([2.0]))
    assert point == pytest.approx(2.5)
    assert math.isnan(lo) and math.isnan(hi)


# ---------------------------------------------------------------------------
# parity
# ---------------------------------------------------------------------------

def test_parity_pairs_only_on_shared_segments() -> None:
    """Unpaired segments must be dropped, not filled — that is the whole method."""
    metrics = [
        _seg("s1", "eng_Latn", "t1", 10, 10),
        _seg("s2", "eng_Latn", "t1", 10, 10),
        _seg("s1", "hin_Deva", "t1", 30, 10),
        _seg("s3", "hin_Deva", "t1", 999, 10),  # no English counterpart
    ]
    par = parity_table(to_dataframe(metrics), n_boot=50)
    row = par[par.lang == "hin_Deva"].iloc[0]
    assert row["n_segments"] == 1
    assert row["parity"] == pytest.approx(3.0)


def test_parity_excludes_reference_language() -> None:
    metrics = [
        _seg("s1", "eng_Latn", "t1", 10, 10),
        _seg("s1", "hin_Deva", "t1", 20, 10),
    ]
    par = parity_table(to_dataframe(metrics), n_boot=50)
    assert set(par["lang"]) == {"hin_Deva"}


def test_parity_is_empty_without_reference() -> None:
    metrics = [_seg("s1", "hin_Deva", "t1", 20, 10)]
    assert parity_table(to_dataframe(metrics), n_boot=50).empty


# ---------------------------------------------------------------------------
# Renyi
# ---------------------------------------------------------------------------

def test_renyi_entropy_uniform_equals_log_n() -> None:
    counts = dict.fromkeys(range(8), 10)
    assert renyi_entropy(counts, alpha=2.5) == pytest.approx(math.log(8))
    assert renyi_entropy(counts, alpha=1.0) == pytest.approx(math.log(8))


def test_renyi_efficiency_uniform_over_full_vocab_is_one() -> None:
    counts = dict.fromkeys(range(16), 5)
    assert renyi_efficiency(counts, n_vocab=16) == pytest.approx(1.0)


def test_renyi_efficiency_penalises_unused_vocabulary() -> None:
    """A 250k-vocab tokenizer using 16 types on a language is wasting the vocab.

    Normalising by declared vocab (default) exposes that; normalising by
    observed types hides it. Both are offered; the default must be the honest one.
    """
    counts = dict.fromkeys(range(16), 5)
    declared = renyi_efficiency(counts, n_vocab=250_000)
    observed = renyi_efficiency(counts, n_vocab=250_000, observed_only=True)
    assert declared < 0.25
    assert observed == pytest.approx(1.0)
    assert declared < observed


def test_renyi_entropy_skewed_below_uniform() -> None:
    skewed = {0: 1000, 1: 1, 2: 1, 3: 1}
    uniform = dict.fromkeys(range(4), 250)
    assert renyi_entropy(skewed, 2.5) < renyi_entropy(uniform, 2.5)


def test_renyi_survives_long_tail_without_underflow() -> None:
    """p**2.5 underflows for rare tokens; log-space summation must handle it."""
    counts = {0: 10**9, **{i: 1 for i in range(1, 5000)}}
    h = renyi_entropy(counts, alpha=2.5)
    assert math.isfinite(h)
    assert h >= 0


def test_vocab_utilisation() -> None:
    assert vocab_utilisation(dict.fromkeys(range(500), 1), 250_000) == pytest.approx(0.002)
