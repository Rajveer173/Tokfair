"""Run the full production-tokenizer baseline and persist it.

Usage:
    python scripts/run_baseline.py [--corpus opus100|flores200] [--limit N]

Writes a timestamped run directory under runs/ containing per-segment records,
aggregates, and a manifest describing exactly how they were produced.
"""

from __future__ import annotations

import argparse
import logging
import warnings

warnings.filterwarnings("ignore")

from tokfair.harness import BenchmarkConfig, run_benchmark  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default=None, help="opus100 | flores200 (default: best available)")
    ap.add_argument("--split", default=None, help="corpus split (default: per-corpus)")
    ap.add_argument("--limit", type=int, default=400, help="segments per language")
    ap.add_argument("--langs", nargs="*", default=None)
    ap.add_argument("--tokenizers", nargs="*", default=None)
    ap.add_argument("--loss-sample", type=int, default=60)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "datasets", "filelock", "urllib3", "fsspec"):
        logging.getLogger(noisy).setLevel(logging.ERROR)

    # OPUS-100 keeps its parallel data in `test`; FLORES uses `dev`.
    split = args.split or ("test" if args.corpus == "opus100" else "dev")

    cfg = BenchmarkConfig(
        corpus=args.corpus,
        split=split,
        langs=args.langs,
        tokenizers=args.tokenizers,
        limit=args.limit,
        loss_sample=args.loss_sample,
        n_boot=args.n_boot,
    )
    result = run_benchmark(cfg, progress=not args.quiet)
    run_dir = result.save()

    print(f"\nrun written to: {run_dir}")
    print(f"corpus         : {result.manifest['corpus_selection']}")
    print(f"n-way parallel : {result.manifest['corpus_is_n_way']}")
    print(f"languages      : {len(result.manifest['languages'])}")
    print(f"tokenizers     : {len(result.manifest['tokenizers_used'])}")
    print(f"segment rows   : {len(result.segments):,}")


if __name__ == "__main__":
    main()
