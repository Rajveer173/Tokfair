# Paper

`tokfair.tex` — *The Pre-tokenizer Ceiling: Diagnosing the Tokenization Tax on
Indic Scripts, and Showing That One Character of Regex Removes Most of It*.

## Build

```bash
pdflatex tokfair && pdflatex tokfair    # twice, for cross-references
```

Only standard TeX Live / MiKTeX packages are used (`booktabs`, `natbib`,
`graphicx`, `microtype`, `hyperref`). No Unicode font is required: Indic
examples are given as codepoints and ISO 15919 transliteration, which is
deliberate — the argument is about Unicode General Categories, and codepoint
notation makes the category visible where a glyph hides it.

No local TeX install? Upload this directory to Overleaf; it compiles as-is.

## Figures

`figures/` holds the light-theme renders copied from `../docs/figures/`.
Regenerate with `tokfair figures` from the repository root, then re-copy.

## Provenance of every number

Nothing in the paper is transcribed by hand from a terminal. Each figure and
table traces to a committed artifact:

| Paper section | Source |
|---|---|
| Parity table, ceiling counts | `runs/20260808T045252-opus100/` (`parity.parquet`, `ceiling_analysis.parquet`, `manifest.json`) |
| Decomposition | `runs/*/decomposition.parquet` |
| Experiments A–C | `runs/20260808T0525*`, `runs/20260808T0528*`, `runs/20260808T0531*` |
| Experiment D | `runs/downstream/results-*.json` |
| Environment, filters, keep rates | `manifest.json` in each run directory |

The bulk per-segment `.parquet` files are gitignored and rebuilt by re-running
the harness; the manifests and downstream results are committed so the paper's
claims can be checked without a GPU.
