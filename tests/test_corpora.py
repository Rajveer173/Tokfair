"""Corpus filtering and alignment. No network access."""

from __future__ import annotations

import pytest

from tokfair.corpora.base import ParallelSample, filter_samples


def _sample(seg_id: str, **texts: str) -> ParallelSample:
    return ParallelSample(corpus="t", seg_id=seg_id, texts=dict(texts))


GOOD_EN = "India is a vast country with many languages spoken."
GOOD_HI = "भारत अनेक भाषाओं वाला एक विशाल देश है जहाँ लोग रहते हैं।"


def test_keeps_clean_parallel_samples() -> None:
    kept, stats = filter_samples([_sample("s1", eng_Latn=GOOD_EN, hin_Deva=GOOD_HI)])
    assert len(kept) == 1
    assert stats["hin_Deva"].kept == 1
    assert stats["hin_Deva"].keep_rate == 1.0


def test_rejects_latin_text_masquerading_as_hindi() -> None:
    """The filter that matters most.

    Web-scraped Indic corpora are full of English and Latin-script
    transliteration. Measuring the 'Hindi tokenization tax' on English text
    understates it, and does so invisibly.
    """
    kept, stats = filter_samples(
        [_sample("s1", eng_Latn=GOOD_EN, hin_Deva="Bharat ek vishaal desh hai jahan log rehte")]
    )
    assert kept == []
    assert stats["hin_Deva"].dropped_wrong_script == 1
    assert stats["hin_Deva"].wrong_script_examples[0][1] == "Latn"


def test_drops_whole_sample_when_any_side_fails() -> None:
    """Partial keeps would silently break alignment across languages."""
    kept, _ = filter_samples(
        [_sample("s1", eng_Latn=GOOD_EN, hin_Deva=GOOD_HI, tam_Taml="short")]
    )
    assert kept == []


def test_length_bounds() -> None:
    kept, stats = filter_samples(
        [
            _sample("short", eng_Latn="Hi.", hin_Deva="नमस्ते।"),
            _sample("long", eng_Latn="x " * 3000, hin_Deva=GOOD_HI),
            _sample("ok", eng_Latn=GOOD_EN, hin_Deva=GOOD_HI),
        ],
        min_chars=20,
        max_chars=2000,
    )
    assert [s.seg_id for s in kept] == ["ok"]
    assert stats["eng_Latn"].dropped_too_short == 1
    assert stats["eng_Latn"].dropped_too_long == 1


def test_dedup_removes_repeated_boilerplate() -> None:
    """OPUS-100 carries repeated subtitle credits and licence headers."""
    samples = [
        _sample("s1", eng_Latn=GOOD_EN, hin_Deva=GOOD_HI),
        _sample("s2", eng_Latn=GOOD_EN, hin_Deva=GOOD_HI),
    ]
    kept, stats = filter_samples(samples, dedup=True)
    assert len(kept) == 1
    assert stats["eng_Latn"].dropped_duplicate == 1

    kept_nodedup, _ = filter_samples(samples, dedup=False)
    assert len(kept_nodedup) == 2


def test_light_code_mixing_survives() -> None:
    """A single brand name in a long Hindi sentence is normal text, not contamination.

    The 0.90 threshold is a measurement decision, not a claim about how Indians
    write: heavily code-mixed text has genuinely ambiguous per-language token
    attribution, so it is excluded from the corpus rather than measured badly.
    """
    text = (
        "भारत में बहुत सारी कंपनियाँ काम कर रही हैं और उनमें से एक का नाम Google है "
        "जिसे लोग रोज़ इस्तेमाल करते हैं।"
    )
    kept, _ = filter_samples([_sample("s1", eng_Latn=GOOD_EN, hin_Deva=text)])
    assert len(kept) == 1


def test_heavy_code_mixing_is_excluded() -> None:
    """Half-English text cannot be attributed cleanly and must not be measured."""
    text = "भारत में Google और Microsoft जैसी कंपनियाँ काम कर रही हैं"
    kept, stats = filter_samples([_sample("s1", eng_Latn=GOOD_EN, hin_Deva=text)])
    assert kept == []
    assert stats["hin_Deva"].dropped_wrong_script == 1


def test_empty_input() -> None:
    kept, stats = filter_samples([])
    assert kept == []
    assert stats == {}


def test_parallel_sample_pairing() -> None:
    s = _sample("s1", eng_Latn=GOOD_EN, hin_Deva=GOOD_HI)
    assert s.pair("hin_Deva") == (GOOD_EN, GOOD_HI)
    assert s.pair("tam_Taml") is None
    assert s.languages == ["eng_Latn", "hin_Deva"]


def test_filter_stats_summary_is_informative() -> None:
    _, stats = filter_samples([_sample("s1", eng_Latn="Hi.", hin_Deva="नमस्ते।")])
    assert "kept 0/1" in stats["eng_Latn"].summary()


@pytest.mark.parametrize(("purity", "expected_kept"), [(0.4, 1), (0.55, 1), (0.7, 0), (0.9, 0)])
def test_purity_threshold_is_respected(purity: float, expected_kept: int) -> None:
    """The threshold is honoured exactly, against an independently computed purity.

    The fixture's own purity is asserted first, so if script detection ever
    changes this test fails with "fixture drifted" rather than silently
    testing a different threshold than it claims to.
    """
    from tokfair.scripts import dominant_script

    text = "भारत में Google और Microsoft जैसी कंपनियाँ"
    code, actual_purity = dominant_script(text)
    assert code == "Deva"
    assert 0.55 <= actual_purity < 0.7, f"fixture drifted: purity={actual_purity:.3f}"

    kept, _ = filter_samples(
        [_sample("s1", eng_Latn=GOOD_EN, hin_Deva=text)],
        script_purity=purity,
        min_chars=10,
    )
    assert len(kept) == expected_kept


def test_rejected_sample_does_not_poison_dedup() -> None:
    """Regression: a sample dropped for one language must not blacklist another's text.

    Previously each side registered its dedup hash as soon as it passed its own
    checks, before the sample as a whole was known to survive. A sample rejected
    because its English side was too long still recorded its Hindi hash, so the
    next legitimate sample carrying that Hindi text was discarded as a duplicate
    of something that was never kept. The corruption was order-dependent and
    surfaced only as an unexplained drop in keep rate.
    """
    samples = [
        _sample("rejected", eng_Latn="x " * 3000, hin_Deva=GOOD_HI),  # English too long
        _sample("valid", eng_Latn=GOOD_EN, hin_Deva=GOOD_HI),
    ]
    kept, stats = filter_samples(samples, min_chars=20, max_chars=2000, dedup=True)

    assert [s.seg_id for s in kept] == ["valid"]
    assert stats["eng_Latn"].dropped_too_long == 1
    assert stats["hin_Deva"].dropped_duplicate == 0, "rejected sample poisoned the dedup set"
