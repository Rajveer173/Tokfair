"""Training configuration and multilingual sampling. No network access."""

from __future__ import annotations

import pytest

from tokfair.training.corpus import build_mix, temperature_weights
from tokfair.training.train import TrainSpec

# ---------------------------------------------------------------------------
# temperature sampling
# ---------------------------------------------------------------------------

SIZES = {"hin_Deva": 1_000_000, "tam_Taml": 100_000, "sat_Olck": 1_000}


def test_temperature_one_is_proportional_to_data() -> None:
    w = temperature_weights(SIZES, temperature=1.0)
    total = sum(SIZES.values())
    for lang, size in SIZES.items():
        assert w[lang] == pytest.approx(size / total)


def test_infinite_temperature_is_uniform() -> None:
    w = temperature_weights(SIZES, temperature=float("inf"))
    assert all(v == pytest.approx(1 / 3) for v in w.values())


def test_higher_temperature_lifts_low_resource_languages() -> None:
    """The whole point of temperature sampling.

    Proportional sampling would hand the vocabulary to Hindi and leave Santali
    with nothing, which is how low-resource languages end up byte-fallback-only
    in production tokenizers.
    """
    low = temperature_weights(SIZES, 1.0)
    high = temperature_weights(SIZES, 5.0)
    assert high["sat_Olck"] > low["sat_Olck"]
    assert high["hin_Deva"] < low["hin_Deva"]


def test_weights_always_sum_to_one() -> None:
    for t in (0.5, 1.0, 2.0, 5.0, float("inf")):
        assert sum(temperature_weights(SIZES, t).values()) == pytest.approx(1.0)


def test_temperature_must_be_positive() -> None:
    with pytest.raises(ValueError, match="temperature"):
        temperature_weights(SIZES, 0.0)
    with pytest.raises(ValueError, match="temperature"):
        temperature_weights(SIZES, -1.0)


def test_empty_sizes() -> None:
    assert temperature_weights({}, 2.0) == {}


# ---------------------------------------------------------------------------
# mix budgeting
# ---------------------------------------------------------------------------

class _FakeText:
    def __init__(self, n: int, available: int | None = None) -> None:
        self.n_bytes = n
        self.available_bytes = available if available is not None else n


def test_temperature_is_a_noop_when_upstream_sizes_are_equal() -> None:
    """Regression: capping every language's cache equally silently kills the knob.

    A run that fetched a fixed ~20 MB per language produced byte-identical
    results for T=1, T=2 and T=5. That was not a null finding about temperature;
    it was a design error, because equal sizes give equal weights at every
    temperature. build_mix must weight on UPSTREAM size, not cached size.
    """
    equal = {k: _FakeText(20_000_000) for k in SIZES}
    t1 = build_mix(equal, temperature=1.0, total_bytes=30_000_000)
    t5 = build_mix(equal, temperature=5.0, total_bytes=30_000_000)
    assert t1 == t5, "fixture should reproduce the degenerate case"

    # With true upstream disparity preserved, temperature bites again.
    realistic = {
        "hin_Deva": _FakeText(20_000_000, available=1_500_000_000),
        "tam_Taml": _FakeText(20_000_000, available=300_000_000),
        "sat_Olck": _FakeText(20_000_000, available=10_000_000),
    }
    w1 = build_mix(realistic, temperature=1.0, total_bytes=30_000_000)
    w5 = build_mix(realistic, temperature=5.0, total_bytes=30_000_000)
    assert w1 != w5, "temperature must change the mix when upstream sizes differ"
    assert w5["sat_Olck"] > w1["sat_Olck"]


def test_mix_never_requests_more_than_available() -> None:
    """Over-requesting would silently repeat text.

    Repetition inflates a low-resource language's apparent token frequencies
    without adding information, biasing merge selection toward whatever happens
    to be in its small sample.
    """
    texts = {k: _FakeText(v) for k, v in SIZES.items()}
    budget = build_mix(texts, temperature=float("inf"), total_bytes=10_000_000)
    for lang, want in budget.items():
        assert want <= SIZES[lang], f"{lang} over-requested"
    assert budget["sat_Olck"] == 1_000  # capped at everything it has


def test_mix_respects_total_when_data_is_ample() -> None:
    texts = {k: _FakeText(10_000_000) for k in SIZES}
    budget = build_mix(texts, temperature=float("inf"), total_bytes=3_000_000)
    assert sum(budget.values()) == pytest.approx(3_000_000, rel=0.01)


# ---------------------------------------------------------------------------
# spec fingerprinting — the basis of experiment caching
# ---------------------------------------------------------------------------

def _spec(**kw) -> TrainSpec:
    base = dict(name="x", algorithm="bpe", vocab_size=32000, pattern="a",
                langs=("eng_Latn",), temperature=2.0, total_bytes=1000)
    base.update(kw)
    return TrainSpec(**base)


def test_fingerprint_ignores_name_and_notes() -> None:
    """Two identically-configured specs are the same experiment."""
    assert _spec(name="a").fingerprint() == _spec(name="b").fingerprint()
    assert _spec(notes="hello").fingerprint() == _spec(notes="world").fingerprint()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("vocab_size", 16000),
        ("pattern", "b"),
        ("temperature", 5.0),
        ("algorithm", "unigram"),
        ("total_bytes", 2000),
        ("byte_fallback", False),
        ("seed", 99),
        ("langs", ("hin_Deva",)),
        ("normalizer", "none"),
    ],
)
def test_fingerprint_changes_with_every_meaningful_field(field: str, value) -> None:
    """Any change that alters the trained result must invalidate the cache.

    A field missing from the fingerprint would silently return a stale
    tokenizer trained under different conditions — the worst possible failure
    for a controlled experiment, because the numbers would look fine.
    """
    assert _spec().fingerprint() != _spec(**{field: value}).fingerprint()


def test_fingerprint_is_stable_across_calls() -> None:
    s = _spec()
    assert s.fingerprint() == s.fingerprint()
    assert len(s.fingerprint()) == 16


def test_controlled_pair_differs_only_in_pattern() -> None:
    """Guards the causal claim itself.

    If the two conditions in Experiment A ever differ in anything besides the
    regex, the experiment stops being controlled and its conclusion is void.
    """
    from dataclasses import asdict

    from tokfair.analysis.pretokenizer import LLAMA3_PATTERN, MARK_AWARE_PATTERN

    common = dict(algorithm="bpe", vocab_size=32000, langs=("eng_Latn", "hin_Deva"),
                  temperature=2.0, total_bytes=1000, byte_fallback=True, seed=1)
    a = asdict(TrainSpec(name="a", pattern=LLAMA3_PATTERN, **common))
    b = asdict(TrainSpec(name="b", pattern=MARK_AWARE_PATTERN, **common))

    differing = {k for k in a if a[k] != b[k]} - {"name", "notes"}
    assert differing == {"pattern"}, f"conditions differ in {differing}"


def test_the_two_patterns_differ_only_by_the_mark_class() -> None:
    """The edit under test really is one token of regex source."""
    from tokfair.analysis.pretokenizer import LLAMA3_PATTERN, MARK_AWARE_PATTERN

    assert LLAMA3_PATTERN.replace(r"\p{L}+", r"[\p{L}\p{M}]+") == MARK_AWARE_PATTERN
