"""Vocabulary allocation analysis — the mechanism behind the tax.

Fertility tells you a tokenizer is bad at Malayalam. This tells you *why*: the
vocabulary contains almost no Malayalam. Walking the entire vocabulary and
classifying each entry by the script it can represent converts the headline
finding from a complaint into a diagnosis, and it produces the single most
persuasive figure in the project — a 256k-token vocabulary with a rounding-error
slice allocated to the scripts of a billion people.

It also settles a question the fertility table alone cannot: whether the fix is
"use a bigger vocabulary" or "allocate the vocabulary differently". If Gemma's
256k vocabulary devotes under 1% of entries to Indic scripts while Sarvam-1
achieves better Indic fertility with 68k total, the answer is allocation, and
that is a design claim rather than a scaling claim.

Results are cached to disk because walking a 256k vocabulary means 256k decode
calls, which is slow enough to discourage re-running the analysis otherwise.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tokfair.corpora.base import DATA_DIR
from tokfair.scripts import dominant_script
from tokfair.tokenizers.base import Tokenizer

log = logging.getLogger(__name__)

__all__ = ["VocabProfile", "profile_vocabulary", "CACHE_DIR"]

CACHE_DIR = DATA_DIR / "vocab_profiles"

# A vocabulary entry counts as "belonging to" a script only if it is
# overwhelmingly in that script. A token like "the" mixed with one Devanagari
# mark should not be credited to Devanagari.
_PURITY = 0.90


@dataclass
class VocabProfile:
    """How a tokenizer's vocabulary is distributed across writing systems."""

    tokenizer: str
    n_vocab: int
    by_script: dict[str, int] = field(default_factory=dict)
    n_unusable: int = 0
    """Ids that decode to nothing meaningful.

    Byte-level BPE fragments, unused reserved slots, and special tokens. A large
    count here is not itself a fault — byte fallback is what makes those
    tokenizers lossless — but it does mean those ids cannot carry a whole
    character of any language.
    """
    n_mixed: int = 0
    """Entries containing more than one script, none dominant."""

    examples: dict[str, list[str]] = field(default_factory=dict)
    """A few real vocabulary entries per script, for figures."""

    def share(self, script_code: str) -> float:
        return self.by_script.get(script_code, 0) / self.n_vocab if self.n_vocab else 0.0

    def indic_share(self) -> float:
        """Combined share of all Indic scripts covered by this study."""
        indic = ("Deva", "Beng", "Guru", "Gujr", "Orya", "Taml", "Telu",
                 "Knda", "Mlym", "Sinh", "Olck", "Mtei")
        return sum(self.by_script.get(s, 0) for s in indic) / self.n_vocab if self.n_vocab else 0.0


def _cache_path(tok_key: str, n_vocab: int) -> Path:
    # n_vocab is in the filename so a tokenizer that gains added tokens
    # invalidates its own cache rather than reporting a stale profile.
    return CACHE_DIR / f"{tok_key}-{n_vocab}.json"


def profile_vocabulary(
    tok: Tokenizer,
    *,
    use_cache: bool = True,
    n_examples: int = 8,
) -> VocabProfile:
    """Classify every vocabulary entry by the script it represents."""
    path = _cache_path(tok.key, tok.n_vocab)
    if use_cache and path.exists():
        try:
            return VocabProfile(**json.loads(path.read_text(encoding="utf-8")))
        except Exception as exc:  # noqa: BLE001 - a bad cache must not be fatal
            log.warning("ignoring unreadable vocab cache %s (%s)", path, exc)

    by_script: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    n_unusable = 0
    n_mixed = 0

    for tid in range(tok.n_vocab):
        try:
            surface = tok.decode([tid])
        except Exception:  # noqa: BLE001 - reserved/invalid ids
            n_unusable += 1
            continue

        if not surface or not surface.strip() or "�" in surface:
            n_unusable += 1
            continue

        code, purity = dominant_script(surface)
        if code is None:
            # Pure punctuation, digits or whitespace: script-neutral, and
            # genuinely shared across languages rather than unusable.
            by_script["_neutral"] += 1
            continue
        if purity < _PURITY:
            n_mixed += 1
            continue

        by_script[code] += 1
        bucket = examples.setdefault(code, [])
        if len(bucket) < n_examples:
            bucket.append(surface)

    profile = VocabProfile(
        tokenizer=tok.key,
        n_vocab=tok.n_vocab,
        by_script=dict(by_script),
        n_unusable=n_unusable,
        n_mixed=n_mixed,
        examples=examples,
    )

    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(profile), ensure_ascii=False, indent=1),
                        encoding="utf-8")
    return profile
