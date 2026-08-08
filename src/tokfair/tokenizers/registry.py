"""The tokenizers under test.

Selection criteria
------------------
Every entry is a tokenizer that real traffic actually pays for, spanning:

* **Time** — GPT-2 (2019) through GPT-4o (2024), so we can ask whether the tax
  is shrinking as labs scale vocabularies, or merely being redistributed.
* **Vocabulary budget** — 32k (Llama 2, Mistral) to 256k (Gemma, NLLB). Vocab
  size is the obvious lever; the results show it is not the only one.
* **Stated intent** — models that never claimed multilingual coverage (GPT-2,
  Llama 2) versus ones that did (BLOOM, mT5, NLLB, Qwen). Only the latter's
  failures are broken promises.
* **Indic-specific baselines** — IndicBERTv2 and Sarvam-1 establish what is
  achievable when someone actually targets these languages. They are the bar,
  not the competition.

Mirrors
-------
Meta and Google gate their official repos behind a click-through. Where gated,
we load a community mirror whose ``tokenizer.json`` is byte-identical to the
official file. :func:`verify_mirrors` checks that identity by hash so the claim
is enforced rather than asserted; results tables mark mirrored entries.
"""

from __future__ import annotations

import logging

from tokfair.tokenizers.adapters import load_adapter
from tokfair.tokenizers.base import Tokenizer, TokenizerInfo

log = logging.getLogger(__name__)

__all__ = ["TOKENIZERS", "MIRRORS", "get_tokenizer", "load_all", "register"]

_T = TokenizerInfo

TOKENIZERS: dict[str, TokenizerInfo] = {
    t.key: t
    for t in [
        # ---- OpenAI ---------------------------------------------------------
        _T(
            key="gpt2", display="GPT-2", family="openai", n_vocab=50257,
            algorithm="bpe", fallback="byte", source="r50k_base", released="2019-02",
            multilingual_intent=False,
            notes="English-only by design. Included as the historical floor.",
        ),
        _T(
            key="gpt4", display="GPT-3.5 / GPT-4", family="openai", n_vocab=100277,
            algorithm="bpe", fallback="byte", source="cl100k_base", released="2022-11",
            multilingual_intent=True,
            notes="Powered the bulk of commercial LLM traffic 2023-2024.",
        ),
        _T(
            key="gpt4o", display="GPT-4o", family="openai", n_vocab=200019,
            algorithm="bpe", fallback="byte", source="o200k_base", released="2024-05",
            multilingual_intent=True,
            notes="OpenAI explicitly advertised improved non-English tokenization here.",
        ),
        # ---- Meta -----------------------------------------------------------
        _T(
            key="llama2", display="Llama 2", family="meta", n_vocab=32000,
            algorithm="bpe", fallback="byte", source="NousResearch/Llama-2-7b-hf",
            released="2023-07", multilingual_intent=False,
            notes="SentencePiece BPE, 32k. Mirror of gated meta-llama/Llama-2-7b-hf.",
        ),
        _T(
            key="llama3", display="Llama 3", family="meta", n_vocab=128256,
            algorithm="bpe", fallback="byte", source="NousResearch/Meta-Llama-3-8B",
            released="2024-04", multilingual_intent=True,
            notes="4x vocab over Llama 2. Mirror of gated meta-llama/Meta-Llama-3-8B.",
        ),
        # ---- Google ---------------------------------------------------------
        _T(
            key="gemma2", display="Gemma 2", family="google", n_vocab=256000,
            algorithm="bpe", fallback="byte", source="unsloth/gemma-2-2b",
            released="2024-06", multilingual_intent=True,
            notes="256k vocab. Mirror of gated google/gemma-2-2b.",
        ),
        _T(
            key="mt5", display="mT5", family="google", n_vocab=250100,
            algorithm="unigram", fallback="unk", source="google/mt5-small",
            released="2020-10", multilingual_intent=True,
            notes="101 languages. Unigram LM, and notably NOT byte-fallback — "
                  "so unrepresentable text is destroyed, not merely expensive.",
        ),
        # ---- Mistral --------------------------------------------------------
        _T(
            key="mistral", display="Mistral 7B", family="mistral", n_vocab=32000,
            algorithm="bpe", fallback="byte", source="mistralai/Mistral-7B-v0.1",
            released="2023-09", multilingual_intent=False,
        ),
        # ---- Alibaba --------------------------------------------------------
        _T(
            key="qwen25", display="Qwen 2.5", family="alibaba", n_vocab=151665,
            algorithm="bpe", fallback="byte", source="Qwen/Qwen2.5-0.5B",
            released="2024-09", multilingual_intent=True,
            notes="Vocabulary is heavily weighted toward Chinese; a useful "
                  "control for 'large vocab' not implying 'covers your script'.",
        ),
        # ---- DeepSeek -------------------------------------------------------
        _T(
            key="deepseek", display="DeepSeek-V2", family="deepseek", n_vocab=100002,
            algorithm="bpe", fallback="byte", source="deepseek-ai/DeepSeek-V2-Lite",
            released="2024-05", multilingual_intent=True,
            notes="Declared 100000 in the model card; the real id space is 100002 "
                  "once added special tokens are counted.",
        ),
        # ---- Explicitly multilingual ----------------------------------------
        _T(
            key="bloom", display="BLOOM", family="bigscience", n_vocab=250680,
            algorithm="bpe", fallback="byte", source="bigscience/bloom",
            released="2022-07", multilingual_intent=True,
            notes="46 languages including 8 Indic ones, chosen by a community "
                  "process. The strongest general-purpose multilingual baseline.",
        ),
        _T(
            key="nllb", display="NLLB-200", family="meta", n_vocab=256204,
            algorithm="unigram", fallback="unk", source="facebook/nllb-200-distilled-600M",
            released="2022-07", multilingual_intent=True,
            notes="200 languages, translation-specific. Adds a language tag by "
                  "default, which the adapter strips.",
        ),
        # ---- Indic-specific: the achievable bar ------------------------------
        _T(
            key="indicbert", display="IndicBERT v2", family="ai4bharat", n_vocab=250000,
            algorithm="wordpiece", fallback="unk", source="ai4bharat/IndicBERTv2-MLM-only",
            released="2022-12", multilingual_intent=True,
            notes="Trained on 24 Indic languages by AI4Bharat. WordPiece — its "
                  "decoder emits '##' continuation markers literally, which is a "
                  "detokenizer artifact and NOT information loss; see "
                  "Tokenizer.reconstruction_loss.",
        ),
        _T(
            key="sarvam1", display="Sarvam-1", family="sarvam", n_vocab=68096,
            algorithm="bpe", fallback="byte", source="sarvamai/sarvam-1",
            released="2024-10", multilingual_intent=True,
            notes="Indian LLM, 10 Indic languages, only 68k vocab. The key "
                  "existence proof: targeted design beats raw vocabulary size.",
        ),
    ]
}

# key -> (mirror_repo, official_gated_repo). Verified by verify_mirrors().
MIRRORS: dict[str, tuple[str, str]] = {
    "llama2": ("NousResearch/Llama-2-7b-hf", "meta-llama/Llama-2-7b-hf"),
    "llama3": ("NousResearch/Meta-Llama-3-8B", "meta-llama/Meta-Llama-3-8B"),
    "gemma2": ("unsloth/gemma-2-2b", "google/gemma-2-2b"),
}

_CACHE: dict[str, Tokenizer] = {}


def register(info: TokenizerInfo) -> None:
    """Add a tokenizer to the registry — used for locally trained candidates."""
    if info.key in TOKENIZERS:
        raise ValueError(f"tokenizer key {info.key!r} already registered")
    TOKENIZERS[info.key] = info


def get_tokenizer(key: str) -> Tokenizer:
    """Load (and cache) a tokenizer by registry key.

    Cached because loading a 256k-vocab SentencePiece model takes seconds, and
    the harness touches each tokenizer once per language.
    """
    if key not in _CACHE:
        if key not in TOKENIZERS:
            raise KeyError(f"unknown tokenizer {key!r}; known: {sorted(TOKENIZERS)}")
        _CACHE[key] = load_adapter(TOKENIZERS[key])
    return _CACHE[key]


def load_all(keys: list[str] | None = None) -> dict[str, Tokenizer]:
    """Load many tokenizers, skipping any that fail rather than aborting the run.

    A single gated or renamed repo should degrade the results table by one row,
    not destroy a benchmark run that takes minutes to reach this point. Failures
    are logged at WARNING and the caller can diff requested against returned.
    """
    keys = keys if keys is not None else list(TOKENIZERS)
    loaded: dict[str, Tokenizer] = {}
    for key in keys:
        try:
            loaded[key] = get_tokenizer(key)
        except Exception as exc:  # noqa: BLE001
            log.warning("tokenizer %s unavailable (%s: %s)", key, type(exc).__name__,
                        str(exc)[:140])
    return loaded


def verify_mirrors() -> dict[str, str]:
    """Check mirrored tokenizer files are byte-identical to the official ones.

    Returns ``{key: status}``. Statuses: ``identical``, ``DIFFERENT``, or
    ``unverifiable: <reason>`` (typically because the official repo is gated for
    this token, which is the very reason a mirror is in use).

    This exists so "the mirror is the same tokenizer" is a checked claim. If it
    ever returns ``DIFFERENT``, every Llama/Gemma number in the paper is void.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    out: dict[str, str] = {}
    for key, (mirror, official) in MIRRORS.items():
        try:
            m_files = {f.rfilename: f for f in api.model_info(mirror, files_metadata=True).siblings}
            o_files = {
                f.rfilename: f for f in api.model_info(official, files_metadata=True).siblings
            }
        except Exception as exc:  # noqa: BLE001
            out[key] = f"unverifiable: {type(exc).__name__}: {str(exc)[:80]}"
            continue

        targets = [
            n for n in ("tokenizer.json", "tokenizer.model")
            if n in m_files and n in o_files
        ]
        if not targets:
            out[key] = "unverifiable: no comparable tokenizer file"
            continue

        verdicts = []
        for name in targets:
            mh, oh = m_files[name].lfs, o_files[name].lfs
            def _sha(meta) -> str | None:
                if isinstance(meta, dict):
                    return meta.get("sha256")
                return getattr(meta, "sha256", None)

            m_sha, o_sha = _sha(mh), _sha(oh)
            if m_sha is None or o_sha is None:
                size_match = m_files[name].size == o_files[name].size
                verdicts.append(f"{name}: {'size-match' if size_match else 'SIZE-DIFFERS'}")
            else:
                verdicts.append(f"{name}: {'identical' if m_sha == o_sha else 'DIFFERENT'}")
        out[key] = "; ".join(verdicts)
    return out
