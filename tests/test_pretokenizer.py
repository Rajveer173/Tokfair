r"""The pre-tokenizer ceiling: the project's central mechanistic claim.

These tests pin the claim itself, using patterns copied verbatim from the
shipped tokenizers. If a future edit breaks them, the paper's argument is broken.
No network access.
"""

from __future__ import annotations

import pytest
import regex as re

from tokfair.analysis.pretokenizer import (
    GPT2_PATTERN,
    LLAMA3_PATTERN,
    MARK_AWARE_PATTERN,
    PreTokenizerSpec,
    fragmentation,
    mark_density,
    pretokenize,
)

VISHAL = "विशाल"  # व(Lo) ि(Mc) श(Lo) ा(Mc) ल(Lo) — 3 letters, 2 combining marks
HINDI = "भारत एक विशाल देश है"
TAMIL = "இந்தியா ஒரு பெரிய நாடு"
ENGLISH = "India is a vast country"


def _spec(pattern: str, name: str, marks: bool) -> PreTokenizerSpec:
    return PreTokenizerSpec(tokenizer=name, kind="regex", pattern=pattern, handles_marks=marks)


GPT2 = _spec(GPT2_PATTERN, "gpt2", False)
LLAMA3 = _spec(LLAMA3_PATTERN, "llama3", False)
MARK_AWARE = _spec(MARK_AWARE_PATTERN, "mark_aware", True)


# ---------------------------------------------------------------------------
# the mechanism
# ---------------------------------------------------------------------------

def test_pL_severs_combining_marks() -> None:
    r"""\p{L}+ cannot hold an abugida syllable together.

    This is the whole finding in one assertion: BPE merges cannot cross
    pre-token boundaries, so a word shattered here can never be reassembled
    no matter how large the vocabulary grows.
    """
    assert re.findall(GPT2_PATTERN, VISHAL) == ["व", "ि", "श", "ा", "ल"]


def test_mark_aware_regex_keeps_the_word_whole() -> None:
    r"""Adding \p{M} to the letter class — the one-character fix."""
    assert re.findall(MARK_AWARE_PATTERN, VISHAL) == [VISHAL]


def test_llama3_still_severs_marks() -> None:
    """Llama 3 shipped a 128k vocabulary but kept the mark-severing regex.

    Its optional leading non-letter lets exactly one mark attach, so it lands
    between GPT-2 and a mark-aware regex — an incidental partial improvement,
    not a fix.
    """
    pieces = re.findall(LLAMA3_PATTERN, VISHAL)
    assert pieces != [VISHAL], "llama3 unexpectedly keeps Indic words whole"
    assert len(pieces) > 1


def test_english_is_unaffected_by_the_difference() -> None:
    """The fix must be free for Latin script, or it is not a fix.

    Latin text has essentially no combining marks, so all three patterns agree.
    """
    for spec in (GPT2, LLAMA3, MARK_AWARE):
        assert pretokenize(ENGLISH, spec) == ["India", " is", " a", " vast", " country"]


# ---------------------------------------------------------------------------
# the floor
# ---------------------------------------------------------------------------

def test_fragmentation_is_one_for_english_under_every_pattern() -> None:
    for spec in (GPT2, LLAMA3, MARK_AWARE):
        assert fragmentation(ENGLISH, spec) == pytest.approx(1.0)


def test_fragmentation_floor_is_much_higher_for_indic() -> None:
    """The floor no vocabulary budget can buy past."""
    assert fragmentation(HINDI, GPT2) > 2.5
    assert fragmentation(HINDI, MARK_AWARE) == pytest.approx(1.0)
    assert fragmentation(TAMIL, GPT2) > 3.5
    assert fragmentation(TAMIL, MARK_AWARE) == pytest.approx(1.0)


def test_fix_helps_tamil_more_than_hindi() -> None:
    """The falsifiable prediction: damage scales with combining-mark density.

    Tamil stacks more marks per word than Hindi, so a mark-severing regex should
    hurt it more — which is the Llama 3 pattern in the live results
    (Hindi 2.4x, Malayalam 7.0x) despite a 128k vocabulary.
    """
    assert mark_density(TAMIL) > mark_density(HINDI) > mark_density(ENGLISH)
    assert fragmentation(TAMIL, GPT2) > fragmentation(HINDI, GPT2)


def test_mark_density_ranges() -> None:
    assert mark_density(ENGLISH) == 0.0
    assert 0.15 < mark_density(HINDI) < 0.45
    assert mark_density("") == 0.0


# ---------------------------------------------------------------------------
# spec semantics
# ---------------------------------------------------------------------------

def test_structural_ceiling_flag() -> None:
    assert GPT2.has_structural_ceiling
    assert LLAMA3.has_structural_ceiling
    assert not MARK_AWARE.has_structural_ceiling


def test_non_regex_pretokenizers_have_no_ceiling() -> None:
    """Gemma splits on whitespace, Sarvam uses Metaspace — no letter class involved.

    This is why they achieve reasonable Indic fertility by a different route,
    and it means the ceiling is a property of the regex approach specifically,
    not of BPE.
    """
    # Whitespace and Metaspace hand whole words to the subword model: exactly
    # one pre-token per word, so a word *may* become a single token.
    for kind in ("whitespace", "metaspace"):
        spec = PreTokenizerSpec(tokenizer="t", kind=kind, handles_marks=True)
        assert not spec.has_structural_ceiling
        assert fragmentation(HINDI, spec) == pytest.approx(1.0)

    # "none" does not split at all, so the floor is below one token per word.
    # The invariant that matters across all three is simply: no floor above 1.0.
    no_split = PreTokenizerSpec(tokenizer="t", kind="none", handles_marks=True)
    assert not no_split.has_structural_ceiling
    assert fragmentation(HINDI, no_split) <= 1.0


def test_pretokenize_handles_empty_and_whitespace() -> None:
    assert pretokenize("", GPT2) == []
    assert fragmentation("", GPT2) != fragmentation("", GPT2)  # nan
