"""Registry of the languages under test.

Scope
-----
The 22 languages in the Eighth Schedule of the Indian Constitution, plus English
as the reference against which every ratio is measured. The Eighth Schedule is
the right scope boundary because it is the set India itself has committed to
supporting administratively — so "an LLM serves Indian users badly" is a claim
that can be grounded in policy, not just in speaker counts.

A few near-neighbours (Sinhala, Bhojpuri, Awadhi) are included as *contrast*
languages: they share scripts with scheduled languages but differ in web
presence, which lets us separate "script is unsupported" from "language is
unsupported" — a distinction the headline numbers otherwise blur.

Codes
-----
The canonical key is the FLORES-200 style ``<iso639-3>_<iso15924>`` code, because
it disambiguates languages written in more than one script (Kashmiri appears as
both ``kas_Arab`` and ``kas_Deva``). Per-corpus code mappings live on the record
rather than in the corpus loaders, so adding a corpus does not mean editing a
table of 25 languages.

Speaker counts are L1 speakers in India from the 2011 Census of India (the most
recent language tabulation; the 2021 census was postponed). They are here to
weight the cost analysis, not to rank languages.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Language", "LANGUAGES", "get", "by_script", "scheduled", "ENGLISH"]


@dataclass(frozen=True)
class Language:
    code: str  # canonical: iso639-3 _ iso15924
    name: str
    script: str  # ISO 15924, must exist in tokfair.scripts.SCRIPTS
    family: str  # "Indo-Aryan" | "Dravidian" | "Munda" | "Sino-Tibetan" | "Germanic"
    l1_speakers_india: int  # 2011 Census of India; 0 where not tabulated
    eighth_schedule: bool
    iso639_1: str | None = None  # 2-letter code, used by OPUS-100 and friends
    notes: str = ""

    @property
    def is_reference(self) -> bool:
        return self.code == "eng_Latn"


_L = Language

LANGUAGES: dict[str, Language] = {
    lang.code: lang
    for lang in [
        # ---- reference -----------------------------------------------------
        _L("eng_Latn", "English", "Latn", "Germanic", 259678, False, "en",
           notes="Reference language. Every parity ratio is X-per-English."),

        # ---- Indo-Aryan, Devanagari ---------------------------------------
        _L("hin_Deva", "Hindi", "Deva", "Indo-Aryan", 528347193, True, "hi"),
        _L("mar_Deva", "Marathi", "Deva", "Indo-Aryan", 83026680, True, "mr"),
        _L("mai_Deva", "Maithili", "Deva", "Indo-Aryan", 13583464, True, None),
        _L("npi_Deva", "Nepali", "Deva", "Indo-Aryan", 2926168, True, "ne"),
        _L("san_Deva", "Sanskrit", "Deva", "Indo-Aryan", 24821, True, None,
           notes="Classical/liturgical. Included because heavy compounding "
                 "(samasa) makes it an upper bound on morphological difficulty."),
        _L("gom_Deva", "Konkani", "Deva", "Indo-Aryan", 2256502, True, None),
        _L("doi_Deva", "Dogri", "Deva", "Indo-Aryan", 2596767, True, None),
        _L("brx_Deva", "Bodo", "Deva", "Sino-Tibetan", 1482929, True, None,
           notes="Tibeto-Burman language written in Devanagari — separates "
                 "script effects from family effects."),
        _L("kas_Deva", "Kashmiri (Devanagari)", "Deva", "Indo-Aryan", 0, True, None),

        # ---- Indo-Aryan, other scripts ------------------------------------
        _L("ben_Beng", "Bengali", "Beng", "Indo-Aryan", 97237669, True, "bn"),
        _L("asm_Beng", "Assamese", "Beng", "Indo-Aryan", 15311351, True, "as"),
        _L("guj_Gujr", "Gujarati", "Gujr", "Indo-Aryan", 55492554, True, "gu"),
        _L("ory_Orya", "Odia", "Orya", "Indo-Aryan", 37521324, True, "or"),
        _L("pan_Guru", "Punjabi", "Guru", "Indo-Aryan", 33124726, True, "pa"),
        _L("urd_Arab", "Urdu", "Arab", "Indo-Aryan", 50772631, True, "ur"),
        _L("snd_Arab", "Sindhi", "Arab", "Indo-Aryan", 2772264, True, "sd"),
        _L("kas_Arab", "Kashmiri (Perso-Arabic)", "Arab", "Indo-Aryan", 6797587, True, None),

        # ---- Dravidian ------------------------------------------------------
        _L("tel_Telu", "Telugu", "Telu", "Dravidian", 81127740, True, "te"),
        _L("tam_Taml", "Tamil", "Taml", "Dravidian", 69026881, True, "ta"),
        _L("kan_Knda", "Kannada", "Knda", "Dravidian", 43706512, True, "kn"),
        _L("mal_Mlym", "Malayalam", "Mlym", "Dravidian", 34838819, True, "ml",
           notes="Highly agglutinative; expected worst-case fertility."),

        # ---- Munda / Tibeto-Burman -----------------------------------------
        _L("sat_Olck", "Santali", "Olck", "Munda", 7368192, True, None,
           notes="Ol Chiki script entered Unicode in 2008 and is near-absent "
                 "from web crawls. The clearest test of byte-fallback cost."),
        _L("mni_Beng", "Manipuri (Bengali script)", "Beng", "Sino-Tibetan", 1761079, True, None),

        # ---- contrast set ---------------------------------------------------
        _L("sin_Sinh", "Sinhala", "Sinh", "Indo-Aryan", 0, False, "si",
           notes="Contrast: not an Indian scheduled language, own script, "
                 "moderate web presence."),
        _L("bho_Deva", "Bhojpuri", "Deva", "Indo-Aryan", 50579447, False, None,
           notes="Contrast: ~50M speakers, Devanagari script, but NOT scheduled. "
                 "Tests whether shared script alone buys good tokenization."),
        _L("awa_Deva", "Awadhi", "Deva", "Indo-Aryan", 3850906, False, None,
           notes="Contrast: same script as Hindi, minimal web presence."),
    ]
}

ENGLISH = LANGUAGES["eng_Latn"]


def get(code: str) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError:
        raise KeyError(
            f"unknown language {code!r}; known codes: {sorted(LANGUAGES)}"
        ) from None


def by_script(script_code: str) -> list[Language]:
    """All registered languages written in a given script."""
    return [lg for lg in LANGUAGES.values() if lg.script == script_code]


def scheduled() -> list[Language]:
    """The 22 Eighth Schedule languages, ordered by L1 speakers descending."""
    langs = [lg for lg in LANGUAGES.values() if lg.eighth_schedule]
    return sorted(langs, key=lambda lg: -lg.l1_speakers_india)
