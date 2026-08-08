"""Reporting: figures and tables."""

from __future__ import annotations

from tokfair.report.plots import (
    plot_controlled_experiment,
    plot_decomposition,
    plot_parity_heatmap,
    plot_vocab_sweep,
    render_all,
)
from tokfair.report.theme import DARK, LIGHT, THEMES, Theme

__all__ = [
    "DARK",
    "LIGHT",
    "THEMES",
    "Theme",
    "plot_controlled_experiment",
    "plot_decomposition",
    "plot_parity_heatmap",
    "plot_vocab_sweep",
    "render_all",
]
