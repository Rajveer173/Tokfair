"""Render the README figures from real run artifacts.

Pulls from the runs that actually produced the published numbers rather than
regenerating synthetic data, so a figure can never drift from the table beside
it. Writes light and dark variants of each into docs/figures/.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from tokfair.harness import RUNS_DIR  # noqa: E402
from tokfair.report import THEMES  # noqa: E402
from tokfair.report.plots import (  # noqa: E402
    plot_controlled_experiment,
    plot_decomposition,
    plot_parity_heatmap,
    plot_vocab_sweep,
)

DOCS = Path(__file__).resolve().parents[1] / "docs" / "figures"


def _runs_with(fname: str) -> list[Path]:
    return sorted(p for p in RUNS_DIR.glob("*") if (p / fname).exists())


def _find_run_containing(tokenizers: set[str]) -> Path | None:
    """Most recent run whose by_language table covers all the given tokenizers."""
    for run in reversed(_runs_with("by_language.parquet")):
        df = pd.read_parquet(run / "by_language.parquet")
        if tokenizers <= set(df["tokenizer"].unique()):
            return run
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DOCS)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    import matplotlib

    matplotlib.use("Agg")

    args.out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # -- 1 & 2. baseline parity + decomposition ---------------------------
    dec_runs = _runs_with("decomposition.parquet")
    if dec_runs:
        run = dec_runs[-1]
        decomp = pd.read_parquet(run / "decomposition.parquet")
        parity = pd.read_parquet(run / "parity.parquet")
        logging.info("baseline run: %s", run.name)
        for theme in THEMES.values():
            written.append(plot_parity_heatmap(parity, args.out / "parity.png", theme))
            written.append(
                plot_decomposition(decomp, args.out / "decomposition.png", theme)
            )
    else:
        logging.warning("no run with decomposition.parquet; run scripts/analyze_ceiling.py")

    # -- 3. Experiment A: the controlled pair -----------------------------
    run = _find_run_containing({"ctl-severing", "ctl-markaware"})
    if run:
        df = pd.read_parquet(run / "by_language.parquet")
        fert = df.pivot(index="tokenizer", columns="lang", values="fertility")
        logging.info("experiment A run: %s", run.name)
        for theme in THEMES.values():
            written.append(
                plot_controlled_experiment(
                    fert.loc["ctl-severing"], fert.loc["ctl-markaware"],
                    args.out / "experiment.png", theme,
                )
            )
    else:
        logging.warning("no run containing ctl-severing/ctl-markaware")

    # -- 4. Experiment B: vocabulary sweep --------------------------------
    sweep_keys = {"sweep-v8k", "sweep-v16k", "sweep-v32k", "sweep-v64k"}
    run = _find_run_containing(sweep_keys)
    if run:
        df = pd.read_parquet(run / "by_language.parquet")
        fert = df.pivot(index="tokenizer", columns="lang", values="fertility")
        rows = []
        for key in sorted(sweep_keys, key=lambda k: int(k.split("v")[1].rstrip("k"))):
            if key not in fert.index:
                continue
            row = {"vocab": int(key.split("v")[1].rstrip("k")) * 1000}
            row.update({lang: fert.loc[key, lang] for lang in fert.columns})
            rows.append(row)
        logging.info("experiment B run: %s", run.name)
        sweep = pd.DataFrame(rows)
        keep = ["vocab", "eng_Latn", "hin_Deva", "tam_Taml", "mal_Mlym"]
        sweep = sweep[[c for c in keep if c in sweep.columns]]
        for theme in THEMES.values():
            written.append(plot_vocab_sweep(sweep, args.out / "vocab_sweep.png", theme))
    else:
        logging.warning("no run containing the vocabulary sweep")

    for p in written:
        print(f"  {p.relative_to(args.out.parent.parent)}  {p.stat().st_size / 1024:.0f} KB")
    print(f"\n{len(written)} figures -> {args.out}")


if __name__ == "__main__":
    main()
