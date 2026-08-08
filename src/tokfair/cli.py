"""Command-line interface.

    tokfair doctor                 what data and tokenizers this machine can reach
    tokfair bench                  run the production-tokenizer baseline
    tokfair decompose              split the tax into pre-tokenizer vs vocabulary
    tokfair figures                render figures from the latest run
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import typer  # noqa: E402

app = typer.Typer(add_completion=False, help=__doc__)


def _quiet() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for n in ("httpx", "datasets", "urllib3", "transformers", "fsspec", "filelock"):
        logging.getLogger(n).setLevel(logging.ERROR)


@app.command()
def doctor() -> None:
    """Report which corpora and tokenizers are reachable, and why not."""
    _quiet()
    from rich.console import Console
    from rich.table import Table

    from tokfair.corpora import CORPORA, get_corpus
    from tokfair.tokenizers import TOKENIZERS, get_tokenizer

    console = Console()

    t = Table(title="Corpora", header_style="bold")
    t.add_column("name")
    t.add_column("n-way")
    t.add_column("status")
    for name in CORPORA:
        c = get_corpus(name)
        probe = getattr(c, "probe", None)
        ok, msg = probe() if probe else (True, "no access check needed")
        t.add_row(name, "yes" if c.is_n_way else "no",
                  f"[green]{msg}" if ok else f"[red]{msg[:90]}")
    console.print(t)

    t2 = Table(title="Tokenizers", header_style="bold")
    for col in ("key", "vocab", "algorithm", "status"):
        t2.add_column(col)
    for key, info in TOKENIZERS.items():
        try:
            tok = get_tokenizer(key)
            status = f"[green]ok ({tok.n_vocab})"
        except Exception as exc:  # noqa: BLE001
            status = f"[red]{type(exc).__name__}: {str(exc)[:50]}"
        t2.add_row(key, str(info.n_vocab), info.algorithm, status)
    console.print(t2)


@app.command()
def bench(
    corpus: str = typer.Option(None, help="opus100 | flores200 (default: best available)"),
    split: str = typer.Option(None),
    limit: int = typer.Option(400, help="segments per language"),
    langs: list[str] = typer.Option(None),
    tokenizers: list[str] = typer.Option(None),
) -> None:
    """Run the benchmark matrix and write a timestamped run directory."""
    _quiet()
    from tokfair.harness import BenchmarkConfig, run_benchmark

    cfg = BenchmarkConfig(
        corpus=corpus,
        split=split or ("test" if corpus == "opus100" else "dev"),
        langs=list(langs) or None,
        tokenizers=list(tokenizers) or None,
        limit=limit,
    )
    res = run_benchmark(cfg)
    path = res.save()
    typer.echo(f"wrote {path}")


@app.command()
def figures(run: Path = typer.Option(None), out: Path = typer.Option(None)) -> None:
    """Render figures from a run directory (defaults to the latest)."""
    _quiet()
    import pandas as pd

    from tokfair.harness import RUNS_DIR
    from tokfair.report import render_all

    if run is None:
        runs = sorted(p for p in RUNS_DIR.glob("*") if (p / "parity.parquet").exists())
        if not runs:
            raise typer.BadParameter(f"no runs under {RUNS_DIR}")
        run = runs[-1]

    parity = pd.read_parquet(run / "parity.parquet")
    decomp_path = run / "decomposition.parquet"
    decomp = pd.read_parquet(decomp_path) if decomp_path.exists() else None

    written = render_all(out_dir=out or (run / "figures"), parity=parity,
                         decomposition=decomp)
    for p in written:
        typer.echo(f"wrote {p}")


@app.command()
def decompose(run: Path = typer.Option(None)) -> None:
    """Split the tax into pre-tokenizer and vocabulary causes."""
    import subprocess
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts" / "analyze_ceiling.py"
    cmd = [sys.executable, str(script)]
    if run:
        cmd += ["--run", str(run)]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    app()
