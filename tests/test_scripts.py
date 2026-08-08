"""Script detection. Wrong answers here silently corrupt every downstream number."""

from __future__ import annotations

import pytest

from tokfair.scripts import (
    SCRIPTS,
    dominant_script,
    is_predominantly,
    script_histogram,
    script_of,
    utf8_bytes_per_char,
)

SAMPLES = [
    ("भारत एक विशाल देश है।", "Deva"),
    ("मराठी भाषा", "Deva"),
    ("বাংলা ভাষা", "Beng"),
    ("ਪੰਜਾਬੀ ਬੋਲੀ", "Guru"),
    ("ગુજરાતી ભાષા", "Gujr"),
    ("ଓଡ଼ିଆ ଭାଷା", "Orya"),
    ("தமிழ் மொழி", "Taml"),
    ("తెలుగు భాష", "Telu"),
    ("ಕನ್ನಡ ಭಾಷೆ", "Knda"),
    ("മലയാളം ഭാഷ", "Mlym"),
    ("සිංහල භාෂාව", "Sinh"),
    ("اردو زبان", "Arab"),
    ("ᱥᱟᱱᱛᱟᱲᱤ ᱯᱟᱹᱨᱥᱤ", "Olck"),
    ("ꯃꯅꯤꯄꯨꯔꯤ", "Mtei"),
    ("English language", "Latn"),
]


@pytest.mark.parametrize(("text", "expected"), SAMPLES)
def test_dominant_script(text: str, expected: str) -> None:
    code, purity = dominant_script(text)
    assert code == expected
    assert purity == pytest.approx(1.0)


def test_ranges_are_disjoint() -> None:
    """Overlapping ranges make attribution ambiguous and order-dependent."""
    spans = [(lo, hi, s.code) for s in SCRIPTS.values() for lo, hi in s.ranges]
    spans.sort()
    for (lo_a, hi_a, a), (lo_b, hi_b, b) in zip(spans, spans[1:], strict=False):
        assert lo_b > hi_a, f"{a} {lo_a:#x}-{hi_a:#x} overlaps {b} {lo_b:#x}-{hi_b:#x}"


def test_adjacent_block_boundaries_resolve_correctly() -> None:
    """Regression: Arabic Extended-A ends at U+08FF, Devanagari starts at U+0900.

    An earlier boundary-event index let the range-END event for Arabic overwrite
    the range-START event for Devanagari when both landed on U+0900, because
    events were sorted by codepoint alone and ties broke on dict insertion
    order. Devanagari — the script of the single largest language in this study —
    silently resolved to None, and Hindi measured as scriptless.

    This asserts both sides of every adjacency, not just this one pair.
    """
    assert script_of("ࣿ") == "Arab"  # last Arabic Extended-A codepoint
    assert script_of("ऀ") == "Deva"  # first Devanagari codepoint
    assert script_of("ॿ") == "Deva"  # last Devanagari codepoint
    assert script_of("ঀ") == "Beng"  # first Bengali codepoint

    # Every range endpoint must resolve to its own script — except where the
    # endpoint is itself a script-neutral character. U+0600 (ARABIC NUMBER SIGN)
    # opens the Arabic block but is Unicode category Cf, and U+0964 (danda) is
    # deliberately shared across Indic scripts. Both correctly return None.
    import unicodedata

    from tokfair.scripts import _NEUTRAL_CATEGORIES, _SHARED_INDIC_PUNCT

    def is_neutral(cp: int) -> bool:
        return cp in _SHARED_INDIC_PUNCT or unicodedata.category(chr(cp)) in _NEUTRAL_CATEGORIES

    spans = sorted((lo, hi, s.code) for s in SCRIPTS.values() for lo, hi in s.ranges)
    for lo, hi, code in spans:
        for cp, where in ((lo, "start"), (hi, "end")):
            expected = None if is_neutral(cp) else code
            assert script_of(chr(cp)) == expected, f"{code} {where} {cp:#x} misattributed"


def test_shared_danda_is_script_neutral() -> None:
    """U+0964 lives in the Devanagari block but terminates sentences in many scripts.

    Attributing it to Devanagari would make every Tamil or Telugu sentence look
    slightly Devanagari and could tip purity filtering.
    """
    assert script_of("।") is None
    assert script_of("॥") is None
    code, purity = dominant_script("தமிழ் மொழி॥")
    assert code == "Taml"
    assert purity == pytest.approx(1.0)


def test_punctuation_and_digits_are_neutral() -> None:
    assert script_histogram("...,;!? 123 ") == {}
    code, purity = dominant_script("भारत, 2024 (नई दिल्ली)!")
    assert code == "Deva"
    assert purity == pytest.approx(1.0)


def test_empty_and_neutral_only_text() -> None:
    assert dominant_script("") == (None, 0.0)
    assert dominant_script("   ...   ") == (None, 0.0)


def test_code_mixing_is_measured_not_ignored() -> None:
    """Heavy Latin code-mixing must lower purity so the corpus filter can reject it."""
    mixed = "मैं Google पर search करता हूँ"
    code, purity = dominant_script(mixed)
    assert code == "Deva"
    assert 0.3 < purity < 0.8
    assert not is_predominantly(mixed, "Deva", 0.90)
    assert is_predominantly(mixed, "Deva", 0.40)


def test_light_code_mixing_is_tolerated() -> None:
    """A single English brand name is normal Indian text, not contamination."""
    text = "मैंने नई दिल्ली में एक बहुत बड़ा कार्यक्रम देखा जिसका नाम Expo था"
    assert is_predominantly(text, "Deva", 0.90)


def test_utf8_bytes_per_char_separates_script_cost_from_tokenizer_cost() -> None:
    """The number that stops 'bytes per token' being read as a tokenizer verdict."""
    assert utf8_bytes_per_char("India") == pytest.approx(1.0)
    assert utf8_bytes_per_char("भारत") == pytest.approx(3.0)
    assert utf8_bytes_per_char("") == 0.0
