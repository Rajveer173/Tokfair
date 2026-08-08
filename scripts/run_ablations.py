"""Controlled tokenizer experiments.

Experiment A (the causal claim)
    Two tokenizers, byte-identical training data, same algorithm, same vocabulary
    size, same seed. The only difference is whether the pre-tokenizer regex
    admits ``\\p{M}`` — a one-character source edit. Any fertility difference is
    caused by that character.

Experiment B (allocation vs scale)
    Vocabulary-size sweep under the fixed better regex, to establish how much of
    the remaining gap money can buy and how much needs design.

Experiment C (sampling temperature)
    How multilingual sampling temperature trades Hindi against Santali, at fixed
    vocabulary budget.

Evaluation is on held-out parallel text, never on training data.
"""

from __future__ import annotations

import argparse
import logging
import warnings

warnings.filterwarnings("ignore")


from tokfair.analysis.pretokenizer import LLAMA3_PATTERN, MARK_AWARE_PATTERN  # noqa: E402
from tokfair.harness import BenchmarkConfig, run_benchmark  # noqa: E402
from tokfair.training import TrainSpec, register_trained, train_tokenizer  # noqa: E402
from tokfair.training.corpus import fetch_language_text  # noqa: E402

# Training languages: English plus the highest-population Indic languages that
# have usable Wikipedias. English is included deliberately — a tokenizer that
# wins on Indic by sacrificing English has not solved the problem.
TRAIN_LANGS = (
    "eng_Latn", "hin_Deva", "ben_Beng", "mar_Deva", "tel_Telu", "tam_Taml",
    "guj_Gujr", "kan_Knda", "mal_Mlym", "ory_Orya", "pan_Guru", "urd_Arab",
)

EVAL_LANGS = ["eng_Latn", "hin_Deva", "ben_Beng", "mar_Deva", "tel_Telu",
              "tam_Taml", "kan_Knda", "mal_Mlym"]

# Shipped tokenizers to show alongside, for context.
REFERENCE = ["gpt4o", "llama3", "gemma2", "sarvam1", "indicbert"]


def build_specs(vocab: int, mb: int, temperature: float) -> list[TrainSpec]:
    total = mb * 1_000_000
    common = dict(
        algorithm="bpe", langs=TRAIN_LANGS, temperature=temperature,
        total_bytes=total, byte_fallback=True, seed=20240817,
    )
    specs = [
        # --- Experiment A: the one-character change ----------------------
        TrainSpec(
            name="ctl-severing", vocab_size=vocab, pattern=LLAMA3_PATTERN, **common,
            notes="Llama 3's regex verbatim: \\p{L}+ severs combining marks.",
        ),
        TrainSpec(
            name="ctl-markaware", vocab_size=vocab, pattern=MARK_AWARE_PATTERN, **common,
            notes="Identical to ctl-severing except [\\p{L}\\p{M}]+ in the word class.",
        ),
    ]
    return specs


def vocab_sweep(sizes: list[int], mb: int, temperature: float) -> list[TrainSpec]:
    total = mb * 1_000_000
    return [
        TrainSpec(
            name=f"sweep-v{v // 1000}k", algorithm="bpe", vocab_size=v,
            pattern=MARK_AWARE_PATTERN, langs=TRAIN_LANGS, temperature=temperature,
            total_bytes=total, byte_fallback=True, seed=20240817,
            notes=f"mark-aware regex, {v} vocab",
        )
        for v in sizes
    ]


def temp_sweep(vocab: int, mb: int, temps: list[float]) -> list[TrainSpec]:
    total = mb * 1_000_000
    return [
        TrainSpec(
            name=f"temp-T{t:g}".replace(".", "_"), algorithm="bpe", vocab_size=vocab,
            pattern=MARK_AWARE_PATTERN, langs=TRAIN_LANGS, temperature=t,
            total_bytes=total, byte_fallback=True, seed=20240817,
            notes=f"mark-aware regex, sampling temperature {t}",
        )
        for t in temps
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--mb", type=int, default=60, help="training megabytes")
    ap.add_argument("--fetch-mb", type=int, default=15, help="MB to cache per language")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--experiment", default="A", choices=["A", "B", "C", "all"])
    ap.add_argument("--eval-limit", type=int, default=400)
    ap.add_argument("--skip-fetch", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for n in ("httpx", "datasets", "urllib3", "transformers", "fsspec"):
        logging.getLogger(n).setLevel(logging.ERROR)

    # -- 1. cache training text -------------------------------------------
    if not args.skip_fetch:
        print("=" * 90)
        print(f"FETCHING TRAINING TEXT ({args.fetch_mb} MB per language)")
        print("=" * 90)
        for lang in TRAIN_LANGS:
            fetch_language_text(lang, target_bytes=args.fetch_mb * 1_000_000)

    # -- 2. train ----------------------------------------------------------
    specs: list[TrainSpec] = []
    if args.experiment in ("A", "all"):
        specs += build_specs(args.vocab, args.mb, args.temperature)
    if args.experiment in ("B", "all"):
        specs += vocab_sweep([8000, 16000, 32000, 64000], args.mb, args.temperature)
    if args.experiment in ("C", "all"):
        specs += temp_sweep(args.vocab, args.mb, [1.0, 2.0, 5.0])

    print("\n" + "=" * 90)
    print(f"TRAINING {len(specs)} TOKENIZERS")
    print("=" * 90)
    keys = []
    for spec in specs:
        trained = train_tokenizer(
            spec, fetch_bytes_per_lang=args.fetch_mb * 1_000_000
        )
        keys.append(register_trained(trained))
        print(f"  {spec.name:16} vocab={trained.n_vocab:6d} "
              f"{trained.train_seconds:6.0f}s  {trained.train_bytes/1e6:5.1f} MB")

    # -- 3. evaluate on held-out parallel text -----------------------------
    print("\n" + "=" * 90)
    print("EVALUATING ON HELD-OUT PARALLEL TEXT")
    print("=" * 90)
    cfg = BenchmarkConfig(
        corpus="opus100", split="test", langs=EVAL_LANGS,
        tokenizers=keys + REFERENCE, limit=args.eval_limit,
        loss_sample=40, n_boot=1000,
    )
    res = run_benchmark(cfg, progress=True)
    res.save()

    fert = res.by_language.pivot(index="tokenizer", columns="lang", values="fertility")
    par = res.parity.pivot(index="tokenizer", columns="lang", values="parity")

    indic = [c for c in fert.columns if c != "eng_Latn"]
    fert = fert.assign(INDIC_MEAN=fert[indic].mean(axis=1))

    print("\nFERTILITY (tokens per word) — lower is better")
    print(fert.round(2).to_string())

    print("\nPARITY vs English (tokens per token of equivalent English)")
    print(par.round(2).to_string())

    # -- 4. the causal result ----------------------------------------------
    if {"ctl-severing", "ctl-markaware"} <= set(fert.index):
        a = fert.loc["ctl-severing"]
        b = fert.loc["ctl-markaware"]
        print("\n" + "=" * 90)
        print("EXPERIMENT A — identical data, algorithm, vocab, seed.")
        print("Only difference: \\p{M} in the pre-tokenizer word class.")
        print("=" * 90)
        print(f"{'language':12} {'severing':>10} {'mark-aware':>11} {'change':>9}")
        for lang in list(fert.columns):
            if lang == "INDIC_MEAN":
                continue
            delta = (b[lang] - a[lang]) / a[lang] * 100
            print(f"{lang:12} {a[lang]:10.2f} {b[lang]:11.2f} {delta:+8.1f}%")
        d = (b["INDIC_MEAN"] - a["INDIC_MEAN"]) / a["INDIC_MEAN"] * 100
        print(f"{'INDIC MEAN':12} {a['INDIC_MEAN']:10.2f} {b['INDIC_MEAN']:11.2f} "
              f"{d:+8.1f}%")
        en_d = (b["eng_Latn"] - a["eng_Latn"]) / a["eng_Latn"] * 100
        print(f"\n  English cost of the change: {en_d:+.2f}%")

    print(f"\nrun dir: {res.run_dir}")


if __name__ == "__main__":
    main()
