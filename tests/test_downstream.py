"""Downstream metric semantics. No torch, no network — pure arithmetic.

The training loop needs a GPU and minutes; these tests pin the parts that would
silently produce a wrong *conclusion* rather than a crash.
"""

from __future__ import annotations

import math

import pytest

from tokfair.downstream.lm import LMConfig, LMResult, bits_per_byte, save_results


def _result(nll: float, tokens: int, n_bytes: int, **kw) -> LMResult:
    cfg = LMConfig(tokenizer="t", **kw)
    return LMResult(
        config=cfg, n_params=1_000_000, n_vocab=32000,
        train_seconds=10.0, steps=100, tokens_seen=1000, bytes_seen=5000,
        eval_nll_nats=nll, eval_tokens=tokens, eval_bytes=n_bytes,
        tokens_per_second=100.0,
    )


def test_bits_per_byte_conversion() -> None:
    # 1 nat = 1/ln2 bits.
    assert bits_per_byte(math.log(2), 1) == pytest.approx(1.0)
    assert bits_per_byte(math.log(2) * 100, 100) == pytest.approx(1.0)


def test_bits_per_byte_handles_zero_bytes() -> None:
    assert math.isnan(bits_per_byte(5.0, 0))


def test_bpb_is_independent_of_tokenization_granularity() -> None:
    """The reason BPB is the metric and per-token perplexity is not.

    Two tokenizers encode the same 1000 bytes with the same total information
    cost, one using 200 tokens and the other 800. BPB is identical — correctly,
    since the models are equally good. Per-token perplexity differs wildly and
    *rewards the tokenizer that fragmented more*, which would invert the
    conclusion this project is testing.
    """
    total_nll = 500.0
    coarse = _result(total_nll, tokens=200, n_bytes=1000)
    fine = _result(total_nll, tokens=800, n_bytes=1000)

    assert coarse.bits_per_byte == pytest.approx(fine.bits_per_byte)
    assert fine.perplexity_per_token < coarse.perplexity_per_token


def test_lower_nll_means_lower_bpb() -> None:
    better = _result(400.0, 200, 1000)
    worse = _result(600.0, 200, 1000)
    assert better.bits_per_byte < worse.bits_per_byte


def test_summary_flags_the_incomparable_metric() -> None:
    """Per-token perplexity ships under a name that cannot be misread."""
    s = _result(500.0, 200, 1000).summary()
    assert "ppl_per_token_NOT_COMPARABLE" in s
    assert "bits_per_byte" in s


@pytest.mark.parametrize("budget", ["equal_tokens", "equal_bytes"])
def test_both_budget_regimes_are_expressible(budget: str) -> None:
    assert LMConfig(tokenizer="t", budget=budget).budget == budget


def test_saving_never_clobbers_an_earlier_run(tmp_path) -> None:
    """Regression: a fixed output path destroyed a completed 4-run result.

    Each of these runs costs tens of minutes of GPU time and is not cheaply
    reproducible, so overwriting one is real data loss — and it happens exactly
    when you launch a follow-up replication, i.e. when the first result matters
    most.
    """
    a = save_results([_result(500.0, 200, 1000, seed=1, budget="equal_bytes")],
                     tmp_path / "results.json")
    b = save_results([_result(400.0, 200, 1000, seed=2, budget="equal_bytes")],
                     tmp_path / "results.json")
    c = save_results([_result(300.0, 200, 1000, seed=1, budget="equal_bytes")],
                     tmp_path / "results.json")

    assert a != b, "different seeds must not share a filename"
    assert c != a, "an identical condition must be suffixed, not overwritten"
    assert {p.exists() for p in (a, b, c)} == {True}
    assert "seeds1" in a.name and "seeds2" in b.name
    assert "equal_bytes" in a.name


def test_config_is_frozen_so_a_run_cannot_be_mutated_midway() -> None:
    """A run's settings must not drift after the run has been described."""
    import dataclasses

    cfg = LMConfig(tokenizer="t")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.max_steps = 10  # type: ignore[misc]
