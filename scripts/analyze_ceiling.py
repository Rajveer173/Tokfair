"""Decompose the tokenization tax into its two independent causes.

Every language's token cost under a given tokenizer splits into:

  floor    — tokens per word forced by the pre-tokenizer. No vocabulary of any
             size can go below it. Fixed by editing a regex.
  headroom — the rest: the vocabulary lacks the language's subwords.
             Fixed by retraining with better data or allocation.

The fertility table alone cannot tell these apart, and they need different
remedies. This script measures both, validates that the floor really is a floor,
and reports which tokenizers are limited by which.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from tokfair.analysis.pretokenizer import (  # noqa: E402
    TaxDecomposition,
    extract_spec,
    fragmentation,
    mark_density,
)
from tokfair.corpora import get_corpus  # noqa: E402
from tokfair.harness import RUNS_DIR  # noqa: E402
from tokfair.metrics.core import count_words  # noqa: E402
from tokfair.tokenizers import TOKENIZERS, load_all  # noqa: E402

LANGS = ["eng_Latn", "hin_Deva", "mar_Deva", "ben_Beng", "tam_Taml",
         "mal_Mlym", "tel_Telu", "kan_Knda"]


def latest_run(root: Path) -> Path:
    runs = sorted(p for p in root.glob("*") if (p / "by_language.parquet").exists())
    if not runs:
        raise SystemExit(f"no completed runs under {root}")
    return runs[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--corpus", default="opus100")
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", type=int, default=200)
    args = ap.parse_args()

    logging.basicConfig(level=logging.ERROR)
    for n in ("httpx", "datasets", "urllib3", "transformers"):
        logging.getLogger(n).setLevel(logging.ERROR)

    run = Path(args.run) if args.run else latest_run(RUNS_DIR)
    by_lang = pd.read_parquet(run / "by_language.parquet")
    print(f"run: {run.name}\n")

    toks = load_all(list(TOKENIZERS))
    specs = {k: extract_spec(t) for k, t in toks.items()}

    corpus = get_corpus(args.corpus)
    langs = [x for x in LANGS if x == "eng_Latn" or x in corpus.available_languages()]
    samples, _ = corpus.load_filtered(langs, split=args.split, limit=args.sample)

    # Per-language segment lists. Floor is aggregated as a ratio of sums, the
    # same convention the fertility metric uses, so the two are comparable.
    per_lang: dict[str, list[str]] = {}
    for s in samples:
        for lang, text in s.texts.items():
            per_lang.setdefault(lang, []).append(text)

    print("=" * 96)
    print("PRE-TOKENIZER SPECIFICATIONS")
    print("=" * 96)
    print(f"{'tokenizer':11} {'vocab':>7} {'kind':11} {'keeps Indic words whole?':>26}")
    for key in sorted(specs, key=lambda k: TOKENIZERS[k].n_vocab):
        s = specs[key]
        print(f"{key:11} {TOKENIZERS[key].n_vocab:7d} {s.kind:11} {str(s.handles_marks):>26}")

    print("\n" + "=" * 96)
    print("COMBINING-MARK DENSITY — the predictor of structural damage")
    print("=" * 96)
    for lang in langs:
        joined = " ".join(per_lang.get(lang, []))
        print(f"  {lang:10} {mark_density(joined):.3f}")

    # -- decomposition -----------------------------------------------------
    rows: list[dict] = []
    for key, spec in specs.items():
        for lang, texts in per_lang.items():
            n_words = sum(count_words(t) for t in texts)
            n_chunks = sum(fragmentation(t, spec) * count_words(t)
                           for t in texts if count_words(t))
            floor = n_chunks / n_words if n_words else float("nan")

            meas = by_lang[(by_lang.tokenizer == key) & (by_lang.lang == lang)]
            if meas.empty:
                continue
            d = TaxDecomposition(key, lang, floor, float(meas.iloc[0]["fertility"]))
            rows.append({
                "tokenizer": key, "lang": lang, "floor": d.floor,
                "fertility": d.fertility, "headroom": d.headroom,
                "structural": d.structural_penalty,
                "vocabulary": d.vocabulary_penalty,
                "structural_share": d.structural_share,
            })
    df = pd.DataFrame(rows)

    print("\n" + "=" * 96)
    print("VALIDATION: fertility >= floor in every cell?")
    print("=" * 96)
    viol = df[df.headroom < -0.02]
    print(f"  violations: {len(viol)} / {len(df)}")
    if not viol.empty:
        print(viol.round(3).to_string(index=False))

    print("\n" + "=" * 96)
    print("DECOMPOSITION ON HINDI  (floor = structural, headroom = vocabulary)")
    print("=" * 96)
    hin = df[df.lang == "hin_Deva"].copy()
    hin["vocab"] = hin.tokenizer.map(lambda k: TOKENIZERS[k].n_vocab)
    hin["cause"] = hin.apply(
        lambda r: "STRUCTURAL" if r.structural_share > 0.6
        else ("vocabulary" if r.structural_share < 0.25 else "both"), axis=1)
    print(hin[["tokenizer", "vocab", "floor", "fertility",
               "structural", "vocabulary", "structural_share", "cause"]]
          .sort_values("fertility").round(2).to_string(index=False))

    print("\n" + "=" * 96)
    print("EXCESS COST DECOMPOSED, MEAN ACROSS INDIC LANGUAGES")
    print("  excess = fertility - 1.0, split into pre-tokenizer vs vocabulary causes")
    print("=" * 96)
    indic = df[df.lang != "eng_Latn"]
    g = (indic.groupby("tokenizer")
         .agg(mean_fertility=("fertility", "mean"),
              structural=("structural", "mean"),
              vocabulary=("vocabulary", "mean"),
              structural_share=("structural_share", "mean"))
         .sort_values("mean_fertility"))
    print(g.round(2).to_string())

    print("\n" + "=" * 96)
    print("HEADLINE: what would fixing ONLY the regex buy, per Indic language?")
    print("=" * 96)
    fixable = (indic.groupby("tokenizer")["structural"].mean()
               .sort_values(ascending=False))
    for tok, saving in fixable.items():
        if saving > 0.05:
            base = g.loc[tok, "mean_fertility"]
            print(f"  {tok:10} mean Indic fertility {base:5.2f} tok/word "
                  f"-> {base - saving:5.2f} by regex change alone "
                  f"({100 * saving / base:4.1f}% fewer tokens, zero vocabulary change)")

    out = run / "decomposition.parquet"
    df.to_parquet(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
