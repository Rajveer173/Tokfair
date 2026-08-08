"""Registry integrity. No network access — metadata consistency only."""

from __future__ import annotations

import pytest

from tokfair import languages
from tokfair.metrics.cost import load_pricing
from tokfair.scripts import SCRIPTS
from tokfair.tokenizers.registry import MIRRORS, TOKENIZERS


def test_every_language_has_a_known_script() -> None:
    for code, lang in languages.LANGUAGES.items():
        assert lang.script in SCRIPTS, f"{code} references unknown script {lang.script}"


def test_language_codes_are_wellformed() -> None:
    for code, lang in languages.LANGUAGES.items():
        iso639_3, _, iso15924 = code.partition("_")
        assert len(iso639_3) == 3, f"{code}: ISO 639-3 part must be 3 letters"
        assert iso15924 == lang.script, f"{code}: code script disagrees with .script"


def test_eighth_schedule_count() -> None:
    """22 scheduled languages, but Kashmiri is registered under two scripts.

    kas_Arab and kas_Deva are distinct tokenization targets even though they are
    one language, so the registry legitimately holds 23 scheduled entries.
    """
    scheduled = languages.scheduled()
    assert len(scheduled) == 23
    distinct = {c.split("_")[0] for c in (lang.code for lang in scheduled)}
    assert len(distinct) == 22


def test_english_is_the_reference() -> None:
    assert languages.ENGLISH.code == "eng_Latn"
    assert languages.ENGLISH.is_reference
    assert not languages.get("hin_Deva").is_reference


def test_iso639_1_codes_are_unique() -> None:
    seen: dict[str, str] = {}
    for code, lang in languages.LANGUAGES.items():
        if lang.iso639_1 is None:
            continue
        assert lang.iso639_1 not in seen, (
            f"{code} and {seen[lang.iso639_1]} share iso639_1={lang.iso639_1}"
        )
        seen[lang.iso639_1] = code


def test_by_script_and_get() -> None:
    deva = {lang.code for lang in languages.by_script("Deva")}
    assert {"hin_Deva", "mar_Deva", "san_Deva"} <= deva
    with pytest.raises(KeyError):
        languages.get("xxx_Yyyy")


# ---------------------------------------------------------------------------
# tokenizers
# ---------------------------------------------------------------------------

def test_tokenizer_keys_match_their_entries() -> None:
    for key, info in TOKENIZERS.items():
        assert info.key == key


def test_tokenizer_metadata_is_complete() -> None:
    for key, info in TOKENIZERS.items():
        assert info.n_vocab > 0, key
        assert info.source, key
        assert info.display, key
        assert info.algorithm in {"bpe", "unigram", "wordpiece", "byte", "unknown"}, key
        assert info.fallback in {"byte", "unk", "drop", "unknown"}, key


def test_registry_spans_the_intended_comparison_axes() -> None:
    """The selection has to support the claims the paper makes."""
    vocabs = [i.n_vocab for i in TOKENIZERS.values()]
    assert min(vocabs) <= 32_000 and max(vocabs) >= 250_000

    years = {i.released[:4] for i in TOKENIZERS.values() if i.released}
    assert {"2019", "2024"} <= years, "need an early and a recent tokenizer"

    assert any(not i.multilingual_intent for i in TOKENIZERS.values())
    assert any(i.multilingual_intent for i in TOKENIZERS.values())
    assert {"ai4bharat", "sarvam"} <= {i.family for i in TOKENIZERS.values()}


def test_mirrors_point_at_registered_tokenizers() -> None:
    for key, (mirror, official) in MIRRORS.items():
        assert key in TOKENIZERS
        assert TOKENIZERS[key].source == mirror
        assert mirror != official


def test_mirrored_entries_disclose_the_mirror() -> None:
    """A mirrored tokenizer must say so in its notes, since it is a caveat."""
    for key in MIRRORS:
        assert "irror" in TOKENIZERS[key].notes, f"{key} does not disclose its mirror"


# ---------------------------------------------------------------------------
# pricing config
# ---------------------------------------------------------------------------

def test_pricing_loads_and_references_real_tokenizers() -> None:
    pricing = load_pricing()
    for model, spec in pricing.models.items():
        assert spec["tokenizer"] in TOKENIZERS, f"{model} references unknown tokenizer"
        assert spec["input"] > 0 and spec["output"] > 0
    for tok_key in pricing.context_windows:
        assert tok_key in TOKENIZERS, f"context window for unknown tokenizer {tok_key}"


def test_usable_context_words_scales_inversely_with_fertility() -> None:
    pricing = load_pricing()
    high = pricing.usable_context_words("gpt4o", tokens_per_word=1.2)
    low = pricing.usable_context_words("gpt4o", tokens_per_word=4.8)
    assert high == pytest.approx(low * 4)
    assert pricing.usable_context_words("nonexistent", 1.0) is None
