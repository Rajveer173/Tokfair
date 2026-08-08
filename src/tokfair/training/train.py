"""Train tokenizers under controlled conditions.

The point of this module is the *controlled experiment*, not producing the best
possible tokenizer. Every knob that could explain a difference is pinned, so
that when two conditions differ in exactly one respect the difference is
attributable.

The headline experiment holds constant: training bytes (byte-identical text in
the same order), algorithm, vocabulary size, normalisation, special tokens, and
random seed. It varies exactly one thing — whether the pre-tokenizer regex
admits ``\\p{M}`` — which is a one-character source edit. Any fertility gap is
then caused by that character.

Construction mirrors production byte-level BPE (GPT-4, Llama 3): NFC normalise,
split on a regex, byte-encode, then BPE. Building it the same way is what makes
the comparison to shipped tokenizers meaningful.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from tokfair.corpora.base import DATA_DIR

log = logging.getLogger(__name__)

__all__ = ["TrainSpec", "TrainedTokenizer", "train_tokenizer", "ARTIFACTS"]

ARTIFACTS = DATA_DIR.parent / "artifacts" / "tokenizers"

_SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


@dataclass(frozen=True)
class TrainSpec:
    """A fully-determined training condition.

    Every field affects the result, and all of them are recorded alongside the
    trained tokenizer so a run can be reproduced or audited later.
    """

    name: str
    algorithm: str = "bpe"  # "bpe" | "unigram"
    vocab_size: int = 32_000
    pattern: str | None = None
    """Pre-tokenizer regex. ``None`` uses Metaspace (SentencePiece-style, no
    letter-class constraint), which is how Llama 2 and Sarvam-1 are built."""

    langs: tuple[str, ...] = ()
    temperature: float = 2.0
    total_bytes: int = 100_000_000
    byte_fallback: bool = True
    normalizer: str = "NFC"
    seed: int = 20240817

    notes: str = ""

    def fingerprint(self) -> str:
        """Stable id over everything that affects the trained result.

        Excludes ``name`` and ``notes``, which are labels rather than settings.
        Its job is **cache invalidation**: changing any real setting changes the
        fingerprint, so a stale tokenizer can never be silently reused under a
        changed configuration — the worst failure mode for a controlled
        experiment, because the numbers would still look reasonable.

        Note it does *not* deduplicate across names: the artifact directory is
        ``{name}-{fingerprint}``, so two identically-configured specs with
        different names each materialise their own copy. That is deliberate —
        named artifacts stay independently addressable — but it means e.g.
        ``sweep-v32k`` and a 32k control condition train twice. Equal
        fingerprints confirm they are the same experiment.
        """
        import hashlib

        payload = {k: v for k, v in asdict(self).items() if k not in ("name", "notes")}
        blob = json.dumps(payload, sort_keys=True, default=str)
        return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()


@dataclass
class TrainedTokenizer:
    spec: TrainSpec
    path: Path
    n_vocab: int
    train_seconds: float
    train_bytes: int
    lang_bytes: dict[str, int] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"local:{self.spec.name}"


def _iter_text(budget: dict[str, int], cache_dir: Path, seed: int) -> Iterator[str]:
    """Yield training lines, respecting each language's byte budget.

    Languages are interleaved deterministically rather than concatenated. BPE
    merge counts are order-independent, but Unigram's EM initialisation and any
    future streaming trainer are not, and interleaving also keeps peak memory
    flat instead of holding one language's whole slice at once.
    """
    import random

    handles = {}
    remaining = dict(budget)
    for lang, n in budget.items():
        p = cache_dir / f"{lang}.txt"
        if n > 0 and p.exists():
            handles[lang] = p.open(encoding="utf-8")

    rng = random.Random(seed)
    active = [lg for lg in handles if remaining.get(lg, 0) > 0]
    while active:
        lang = rng.choice(active)
        line = handles[lang].readline()
        if not line:
            remaining[lang] = 0
        else:
            remaining[lang] -= len(line.encode("utf-8"))
            yield line.rstrip("\n")
        if remaining[lang] <= 0:
            active.remove(lang)

    for fh in handles.values():
        fh.close()


def train_tokenizer(
    spec: TrainSpec,
    *,
    cache_dir: Path | None = None,
    out_dir: Path | None = None,
    fetch_bytes_per_lang: int | None = None,
    force: bool = False,
) -> TrainedTokenizer:
    """Train one tokenizer and write ``tokenizer.json`` plus a spec manifest.

    ``fetch_bytes_per_lang`` is how much text to cache per language. It must
    match whatever the caller already fetched: the cache is considered valid
    only when it holds at least the requested size, so asking for more than was
    cached re-downloads every language. It defaults to the whole mix budget
    divided across the languages, with headroom, since temperature sampling can
    draw well above an equal share from any one language.
    """
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, processors, trainers
    from tokenizers import pre_tokenizers as pre

    from tokfair.training.corpus import TRAIN_CACHE, build_mix, fetch_language_text

    cache_dir = cache_dir or TRAIN_CACHE
    out_dir = out_dir or ARTIFACTS
    dest = out_dir / f"{spec.name}-{spec.fingerprint()}"
    tok_path = dest / "tokenizer.json"

    if tok_path.exists() and not force:
        meta = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
        log.info("%s: reusing cached tokenizer at %s", spec.name, dest)
        return TrainedTokenizer(
            spec=spec, path=tok_path, n_vocab=meta["n_vocab"],
            train_seconds=meta["train_seconds"], train_bytes=meta["train_bytes"],
            lang_bytes=meta.get("lang_bytes", {}),
        )

    # -- data --------------------------------------------------------------
    if fetch_bytes_per_lang is None:
        # 3x an equal share: temperature sampling deliberately draws unevenly,
        # so an exactly-equal budget would starve the languages it up-weights.
        fetch_bytes_per_lang = max(
            1_000_000, 3 * spec.total_bytes // max(1, len(spec.langs))
        )

    texts = {}
    for lang in spec.langs:
        lt = fetch_language_text(
            lang, target_bytes=fetch_bytes_per_lang, cache_dir=cache_dir
        )
        if lt is not None:
            texts[lang] = lt
    if not texts:
        raise RuntimeError(f"{spec.name}: no training text available for {spec.langs}")

    budget = build_mix(texts, temperature=spec.temperature, total_bytes=spec.total_bytes)
    log.info(
        "%s: training on %.1f MB across %d languages (T=%s)",
        spec.name, sum(budget.values()) / 1e6, len(budget), spec.temperature,
    )

    # -- model -------------------------------------------------------------
    if spec.algorithm == "bpe":
        model = models.BPE(unk_token=None, byte_fallback=spec.byte_fallback)
    elif spec.algorithm == "unigram":
        model = models.Unigram()
    else:
        raise ValueError(f"unknown algorithm {spec.algorithm!r}")

    tok = Tokenizer(model)
    tok.normalizer = normalizers.NFC() if spec.normalizer == "NFC" else None

    if spec.pattern:
        # Split on the regex, then byte-encode. use_regex=False on ByteLevel is
        # essential: leaving it True would apply GPT-2's own pattern on top of
        # ours and silently re-introduce the mark severing we are testing for.
        tok.pre_tokenizer = pre.Sequence([
            pre.Split(Regex(spec.pattern), behavior="isolated", invert=False),
            pre.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tok.decoder = decoders.ByteLevel()
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
    else:
        tok.pre_tokenizer = pre.Metaspace(replacement="▁", prepend_scheme="first", split=False)
        tok.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="first", split=False)

    if spec.algorithm == "bpe":
        trainer = trainers.BpeTrainer(
            vocab_size=spec.vocab_size,
            special_tokens=list(_SPECIALS),
            initial_alphabet=pre.ByteLevel.alphabet() if spec.pattern else [],
            show_progress=False,
        )
    else:
        trainer = trainers.UnigramTrainer(
            vocab_size=spec.vocab_size,
            special_tokens=list(_SPECIALS),
            unk_token="<unk>",
            show_progress=False,
        )

    t0 = time.time()
    tok.train_from_iterator(_iter_text(budget, cache_dir, spec.seed), trainer=trainer)
    elapsed = time.time() - t0

    dest.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))

    result = TrainedTokenizer(
        spec=spec, path=tok_path, n_vocab=tok.get_vocab_size(),
        train_seconds=elapsed, train_bytes=sum(budget.values()), lang_bytes=budget,
    )
    (dest / "spec.json").write_text(
        json.dumps(
            {
                "spec": asdict(spec),
                "fingerprint": spec.fingerprint(),
                "n_vocab": result.n_vocab,
                "train_seconds": elapsed,
                "train_bytes": result.train_bytes,
                "lang_bytes": budget,
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    log.info("%s: trained %d merges in %.0fs -> %s",
             spec.name, result.n_vocab, elapsed, dest)
    return result
