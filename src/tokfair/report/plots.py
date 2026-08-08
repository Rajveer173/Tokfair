"""Figures.

Form follows the data's job, decided before any colour was chosen:

* **Parity across a tokenizer x language grid** — comparing magnitude over a
  matrix, so a heatmap on a single-hue sequential ramp. Not categorical: the
  reader's task is "where is this large", not "which cell is which".
* **Cost decomposition** — part-to-whole per tokenizer, so a horizontal stacked
  bar with exactly two categorical slots. Horizontal because the category names
  are long.
* **Controlled experiment** — before/after per language, so a dumbbell in one hue
  at two shades. Not a grouped bar: the quantity of interest is the *gap*, and a
  dumbbell draws the gap directly.
* **Vocabulary sweep** — trend over an ordered axis, so a line.

Shared rules: recessive grid and axes, thin marks, no dual axes anywhere,
selective direct labels rather than a number on every mark, and a legend whenever
two or more series appear so identity is never carried by colour alone.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from tokfair.report.theme import THEMES, Theme

log = logging.getLogger(__name__)

__all__ = [
    "plot_parity_heatmap",
    "plot_decomposition",
    "plot_controlled_experiment",
    "plot_vocab_sweep",
    "render_all",
]

_FONT = ["Segoe UI", "DejaVu Sans", "sans-serif"]


def lang_labels() -> dict[str, str]:
    """Readable language names for axes. Codes like ``asm_Beng`` are for data, not readers."""
    from tokfair import languages

    return {code: lang.name for code, lang in languages.LANGUAGES.items()}


def tok_labels() -> dict[str, str]:
    """Display names for tokenizers, falling back to the registry key."""
    from tokfair.tokenizers.registry import TOKENIZERS

    return {k: info.display for k, info in TOKENIZERS.items()}


def _fig(theme: Theme, figsize: tuple[float, float]):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize, dpi=160)
    fig.patch.set_facecolor(theme.page)
    ax.set_facecolor(theme.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=theme.muted, labelsize=8, length=0)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontfamily(_FONT)
    return fig, ax


def _title(ax, theme: Theme, title: str, subtitle: str = "") -> None:
    """Title above subtitle, spaced in points rather than axes fractions.

    Axes-fraction offsets scale with axes height, so a fixed 0.02 put the
    subtitle into the title's descenders on tall figures and left a gap on short
    ones. Point offsets are resolution- and size-independent.
    """
    ax.set_title(
        title, color=theme.ink, fontsize=12, fontweight="600",
        fontfamily=_FONT, loc="left", pad=24 if subtitle else 10,
    )
    if subtitle:
        ax.annotate(
            subtitle, xy=(0.0, 1.0), xycoords="axes fraction",
            xytext=(0, 7), textcoords="offset points",
            color=theme.ink_secondary, fontsize=8.5, fontfamily=_FONT,
            va="bottom", ha="left", annotation_clip=False,
        )


def _save(fig, out: Path, theme: Theme) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    path = out.with_name(f"{out.stem}-{theme.name}{out.suffix}")
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


# ---------------------------------------------------------------------------


def plot_parity_heatmap(
    parity: pd.DataFrame, out: Path, theme: Theme, *, lang_names: dict[str, str] | None = None
) -> Path:
    """Tokenizer x language parity on a single-hue sequential ramp.

    Sequential rather than diverging: parity has a meaningful floor at 1.0 (cost
    equal to English) and no meaningful upper pole, so there is no polarity to
    encode. Cells are direct-labelled because the exact multiple is the point,
    and label ink flips to the surface colour on dark cells for contrast.
    """
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    piv = parity.pivot(index="tokenizer", columns="lang", values="parity")
    piv = piv.reindex(piv.mean(axis=1).sort_values().index)
    piv = piv.rename(columns=lang_names or lang_labels(), index=tok_labels())

    cmap = LinearSegmentedColormap.from_list("seq", theme.sequential)
    # Clipped at 8x so the common 1-5x range keeps resolution; GPT-2's extremes
    # would otherwise flatten every other cell to the same pale step.
    norm = Normalize(vmin=1.0, vmax=min(8.0, float(np.nanmax(piv.values))))

    fig, ax = _fig(theme, (1.05 * len(piv.columns) + 3.2, 0.42 * len(piv) + 2.2))
    ax.imshow(piv.values, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels(piv.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)

    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            v = piv.values[i, j]
            if not np.isfinite(v):
                continue
            dark_cell = norm(min(v, norm.vmax)) > 0.55
            ax.text(
                j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                fontfamily=_FONT, color=theme.surface if dark_cell else theme.ink,
                fontweight="600" if v >= 4 else "normal",
            )

    # 2px surface gap between cells, drawn as a grid on minor ticks.
    ax.set_xticks(np.arange(-0.5, len(piv.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(piv), 1), minor=True)
    ax.grid(which="minor", color=theme.surface, linewidth=2)
    ax.tick_params(which="minor", length=0)

    _title(ax, theme,
           "Tokens spent per token of equivalent English",
           f"Parallel text — identical meaning in every cell. 1.0 = parity. "
           f"Colour saturates at {norm.vmax:.0f}×; labels carry the true value.")
    return _save(fig, out, theme)


def plot_decomposition(
    decomp: pd.DataFrame, out: Path, theme: Theme, *, lang: str = "hin_Deva"
) -> Path:
    """Excess cost split into pre-tokenizer vs vocabulary causes.

    Two categorical slots, because the reader's task is telling two *kinds* of
    cause apart. Stacked because they sum to a meaningful total (excess over one
    token per word). A 2px surface gap separates the segments so the boundary
    does not rely on hue alone.
    """
    d = decomp[decomp.lang == lang].copy()
    if d.empty:
        raise ValueError(f"no decomposition rows for {lang}")
    d = d.sort_values("fertility")
    d["tokenizer"] = d["tokenizer"].map(lambda k: tok_labels().get(k, k))
    lang_display = lang_labels().get(lang, lang)

    fig, ax = _fig(theme, (8.2, 0.34 * len(d) + 2.4))
    y = np.arange(len(d))

    ax.barh(y, d.structural, height=0.62, color=theme.structural,
            edgecolor=theme.surface, linewidth=1.5, label="Pre-tokenizer (regex)")
    ax.barh(y, d.vocabulary, left=d.structural, height=0.62, color=theme.vocabulary,
            edgecolor=theme.surface, linewidth=1.5, label="Vocabulary")

    ax.set_yticks(y)
    ax.set_yticklabels(d.tokenizer)
    ax.set_xlabel("excess tokens per word (above 1.0)", color=theme.ink_secondary,
                  fontsize=8.5, fontfamily=_FONT)
    ax.grid(axis="x", color=theme.grid, linewidth=0.8)
    ax.set_axisbelow(True)

    # Direct-label the total only — a number on every segment would be noise.
    for yi, total in zip(y, d.structural + d.vocabulary, strict=False):
        ax.text(total + 0.06, yi, f"{total:.2f}", va="center", fontsize=8,
                fontfamily=_FONT, color=theme.ink_secondary)

    leg = ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    for t in leg.get_texts():
        t.set_color(theme.ink_secondary)
        t.set_fontfamily(_FONT)

    _title(ax, theme,
           f"What the token cost is actually caused by — {lang_display}",
           "Blue is removable by editing a regex. Orange needs retraining.")
    return _save(fig, out, theme)


def plot_controlled_experiment(
    before: pd.Series, after: pd.Series, out: Path, theme: Theme,
    *, label_before: str = "\\p{L}+ (severs marks)",
    label_after: str = "[\\p{L}\\p{M}]+ (mark-aware)",
) -> Path:
    """Dumbbell: one hue at two shades, because the gap is the finding.

    A grouped bar would make the reader compare two bar heights; a dumbbell draws
    the change itself as the connecting segment.
    """
    keys = [x for x in before.index if x in after.index]
    keys = sorted(keys, key=lambda x: before[x] - after[x])
    names = lang_labels()
    langs = [names.get(k, k) for k in keys]

    fig, ax = _fig(theme, (8.2, 0.4 * len(keys) + 2.4))
    y = np.arange(len(keys))
    b = np.array([before[x] for x in keys])
    a = np.array([after[x] for x in keys])

    pale, deep = theme.sequential[3], theme.sequential[-4]
    for yi, x0, x1 in zip(y, b, a, strict=False):
        colour = theme.good if x1 < x0 else theme.critical
        ax.plot([x0, x1], [yi, yi], color=colour, linewidth=2, alpha=0.55, zorder=1)
    ax.scatter(b, y, s=64, color=pale, edgecolor=theme.surface, linewidth=1.5,
               zorder=2, label=label_before)
    ax.scatter(a, y, s=64, color=deep, edgecolor=theme.surface, linewidth=1.5,
               zorder=3, label=label_after)

    ax.set_yticks(y)
    ax.set_yticklabels(langs)
    ax.set_xlabel("tokens per word", color=theme.ink_secondary, fontsize=8.5,
                  fontfamily=_FONT)
    ax.grid(axis="x", color=theme.grid, linewidth=0.8)
    ax.set_axisbelow(True)

    for yi, x0, x1 in zip(y, b, a, strict=False):
        pct = (x1 - x0) / x0 * 100 if x0 else 0.0
        ax.text(max(x0, x1) + 0.08, yi, f"{pct:+.0f}%", va="center", fontsize=8,
                fontfamily=_FONT,
                color=theme.good if pct < 0 else theme.critical, fontweight="600")

    leg = ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    for t in leg.get_texts():
        t.set_color(theme.ink_secondary)
        t.set_fontfamily(_FONT)

    _title(ax, theme,
           "One character of regex, everything else held constant",
           "Same training bytes, algorithm, vocabulary size and seed.")
    return _save(fig, out, theme)


def plot_vocab_sweep(sweep: pd.DataFrame, out: Path, theme: Theme) -> Path:
    """Fertility against vocabulary budget. Line, one series per language."""
    fig, ax = _fig(theme, (7.6, 4.8))

    names = lang_labels()
    langs = [c for c in sweep.columns if c != "vocab"]
    for i, lang in enumerate(langs[:8]):
        colour = theme.series[i % len(theme.series)]
        label = names.get(lang, lang)
        ax.plot(sweep["vocab"], sweep[lang], marker="o", markersize=5,
                linewidth=2, color=colour, label=label,
                markeredgecolor=theme.surface, markeredgewidth=1.2)
        ax.text(sweep["vocab"].iloc[-1] * 1.02, sweep[lang].iloc[-1], label,
                fontsize=8, fontfamily=_FONT, color=colour, va="center")

    ax.set_xscale("log")
    ax.set_xticks(sorted(sweep["vocab"].unique()))
    ax.get_xaxis().set_major_formatter(
        __import__("matplotlib").ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k")
    )
    ax.set_xlabel("vocabulary size", color=theme.ink_secondary, fontsize=8.5,
                  fontfamily=_FONT)
    ax.set_ylabel("tokens per word", color=theme.ink_secondary, fontsize=8.5,
                  fontfamily=_FONT)
    ax.grid(color=theme.grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)

    _title(ax, theme,
           "Does a bigger vocabulary fix it?",
           "Mark-aware pre-tokenizer held constant; only the budget changes.")
    return _save(fig, out, theme)


def render_all(
    *,
    out_dir: Path,
    parity: pd.DataFrame | None = None,
    decomposition: pd.DataFrame | None = None,
    experiment: tuple[pd.Series, pd.Series] | None = None,
    sweep: pd.DataFrame | None = None,
) -> list[Path]:
    """Render every available figure in both light and dark modes."""
    import matplotlib

    matplotlib.use("Agg")

    written: list[Path] = []
    for theme in THEMES.values():
        try:
            if parity is not None and not parity.empty:
                written.append(plot_parity_heatmap(parity, out_dir / "parity.png", theme))
            if decomposition is not None and not decomposition.empty:
                written.append(
                    plot_decomposition(decomposition, out_dir / "decomposition.png", theme)
                )
            if experiment is not None:
                written.append(
                    plot_controlled_experiment(*experiment, out_dir / "experiment.png", theme)
                )
            if sweep is not None and not sweep.empty:
                written.append(plot_vocab_sweep(sweep, out_dir / "vocab_sweep.png", theme))
        except Exception as exc:  # noqa: BLE001 - one bad figure must not kill the rest
            log.warning("figure failed for %s theme: %s: %s", theme.name,
                        type(exc).__name__, exc)
    return written
