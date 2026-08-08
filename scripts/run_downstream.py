"""Downstream evidence: does the fertility win translate into a better model?

Trains identical small LMs under different tokenizers and scores them in **bits
per byte**, which is comparable across vocabularies. Runs both budget regimes:

  equal_tokens  same compute; the better tokenizer sees more text for the money
  equal_bytes   same information; isolates representation quality

A win under equal_bytes is the stronger claim, since it cannot be explained by
having seen more data.
"""

from __future__ import annotations

import argparse
import logging
import warnings

warnings.filterwarnings("ignore")

# The controlled pair. Same conditions as Experiment A, so the downstream result
# attaches to the same one-character change.
from tokfair.analysis.pretokenizer import (  # noqa: E402
    LLAMA3_PATTERN,
    MARK_AWARE_PATTERN,
)
from tokfair.corpora import get_corpus  # noqa: E402
from tokfair.downstream import LMConfig, save_results, train_and_eval  # noqa: E402
from tokfair.harness import RUNS_DIR  # noqa: E402
from tokfair.training import TrainSpec, register_trained, train_tokenizer  # noqa: E402
from tokfair.training.corpus import TRAIN_CACHE  # noqa: E402

TRAIN_LANGS = ("eng_Latn", "hin_Deva", "ben_Beng", "mar_Deva", "tel_Telu", "tam_Taml",
               "guj_Gujr", "kan_Knda", "mal_Mlym", "ory_Orya", "pan_Guru", "urd_Arab")

EVAL_LANGS = ["hin_Deva", "tam_Taml", "mal_Mlym", "ben_Beng"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32000)
    ap.add_argument("--mb", type=int, default=80)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--train-tokens", type=int, default=4_000_000)
    ap.add_argument("--train-bytes", type=int, default=16_000_000)
    ap.add_argument("--eval-segments", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--seeds", type=int, nargs="+", default=[20240817],
        help="one training run per seed; >1 seed gives a spread to compare the "
             "between-condition gap against",
    )
    ap.add_argument(
        "--budgets", nargs="+", default=["equal_tokens", "equal_bytes"],
        choices=["equal_tokens", "equal_bytes"],
    )
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for n in ("httpx", "datasets", "urllib3", "transformers", "fsspec"):
        logging.getLogger(n).setLevel(logging.ERROR)

    # -- the two tokenizers under test ------------------------------------
    common = dict(algorithm="bpe", vocab_size=args.vocab, langs=TRAIN_LANGS,
                  temperature=2.0, total_bytes=args.mb * 1_000_000,
                  byte_fallback=True, seed=20240817)
    keys = []
    for name, pattern in [("ctl-severing", LLAMA3_PATTERN),
                          ("ctl-markaware", MARK_AWARE_PATTERN)]:
        trained = train_tokenizer(
            TrainSpec(name=name, pattern=pattern, **common),
            fetch_bytes_per_lang=20_000_000,
        )
        keys.append(register_trained(trained))
        print(f"  {name:16} vocab={trained.n_vocab}")

    # -- held-out evaluation text -----------------------------------------
    corpus = get_corpus("opus100")
    langs = [x for x in EVAL_LANGS if x in corpus.available_languages()]
    samples, _ = corpus.load_filtered(langs, split="test", limit=args.eval_segments)
    eval_texts = [t for s in samples for lg, t in s.texts.items() if lg != "eng_Latn"]
    print(f"\neval text: {len(eval_texts)} segments, "
          f"{sum(len(t.encode('utf-8')) for t in eval_texts)/1e3:.0f} KB\n")

    train_paths = {lg: TRAIN_CACHE / f"{lg}.txt" for lg in TRAIN_LANGS}

    # -- train ------------------------------------------------------------
    results = []
    for budget in args.budgets:
        for seed in args.seeds:
            for key in keys:
                cfg = LMConfig(
                    tokenizer=key, budget=budget, max_steps=args.steps,
                    batch_size=args.batch_size, block_size=args.block_size,
                    train_tokens=args.train_tokens, train_bytes=args.train_bytes,
                    device=args.device, seed=seed,
                )
                print(f"=== {key} / {budget} / seed {seed} ===")
                r = train_and_eval(cfg, train_paths, eval_texts)
                results.append(r)
                print(f"    BPB={r.bits_per_byte:.4f}  params={r.n_params/1e6:.1f}M  "
                      f"{r.train_seconds:.0f}s  ({r.tokens_per_second:.0f} tok/s)\n")

    # -- report -----------------------------------------------------------
    import statistics

    print("=" * 88)
    print("BITS PER BYTE on held-out Indic text — lower is better, comparable across vocabs")
    print("=" * 88)
    print(f"{'budget':14} {'severing':>20} {'mark-aware':>20} {'change':>10}")
    for budget in args.budgets:
        by_tok: dict[str, list[float]] = {}
        for r in results:
            if r.config.budget == budget:
                by_tok.setdefault(r.config.tokenizer, []).append(r.bits_per_byte)
        if len(by_tok) != 2:
            continue

        def fmt(vals: list[float]) -> str:
            m = statistics.mean(vals)
            if len(vals) == 1:
                return f"{m:.4f}          "
            return f"{m:.4f} ±{statistics.stdev(vals):.4f}"

        a_vals, b_vals = by_tok["ctl-severing"], by_tok["ctl-markaware"]
        a, b = statistics.mean(a_vals), statistics.mean(b_vals)
        print(f"{budget:14} {fmt(a_vals):>20} {fmt(b_vals):>20} {(b-a)/a*100:+9.1f}%")

        # A between-condition gap is only meaningful next to the within-condition
        # spread. With one seed there is no spread and the gap is uncorroborated.
        if len(a_vals) > 1:
            spread = max(statistics.stdev(a_vals), statistics.stdev(b_vals))
            print(f"{'':14} gap {abs(b-a):.4f} vs worst within-condition sd "
                  f"{spread:.4f} -> {'CLEAR' if abs(b-a) > 2*spread else 'NOT CLEAR'} "
                  f"of seed noise")
        else:
            print(f"{'':14} single seed: no variance estimate, gap uncorroborated")

    print("\nper-token perplexity (NOT comparable across tokenizers; shown for reference):")
    for r in results:
        print(f"  {r.config.tokenizer:16} {r.config.budget:14} "
              f"ppl={r.perplexity_per_token:8.2f}  bytes_seen={r.bytes_seen/1e6:5.1f}MB")

    out = save_results(results, RUNS_DIR / "downstream" / "results.json")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
