"""Figures render, and the palette holds its accessibility guarantees.

No network. Rendering goes to a tmp_path via the Agg backend.
"""

from __future__ import annotations

import pandas as pd
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

from tokfair.report import THEMES, render_all  # noqa: E402
from tokfair.report.plots import (  # noqa: E402
    lang_labels,
    plot_controlled_experiment,
    plot_decomposition,
    plot_parity_heatmap,
    plot_vocab_sweep,
)


@pytest.fixture
def parity() -> pd.DataFrame:
    return pd.DataFrame([
        {"tokenizer": "gpt2", "lang": "hin_Deva", "parity": 6.5},
        {"tokenizer": "gpt2", "lang": "tam_Taml", "parity": 15.8},
        {"tokenizer": "gpt4o", "lang": "hin_Deva", "parity": 1.5},
        {"tokenizer": "gpt4o", "lang": "tam_Taml", "parity": 2.1},
    ])


@pytest.fixture
def decomp() -> pd.DataFrame:
    return pd.DataFrame([
        {"tokenizer": "llama3", "lang": "hin_Deva", "floor": 2.26, "fertility": 2.54,
         "structural": 1.26, "vocabulary": 0.29, "structural_share": 0.81},
        {"tokenizer": "llama2", "lang": "hin_Deva", "floor": 0.05, "fertility": 5.24,
         "structural": 0.0, "vocabulary": 4.24, "structural_share": 0.0},
    ])


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def test_each_figure_renders_in_both_themes(tmp_path, parity, decomp) -> None:
    for theme in THEMES.values():
        p1 = plot_parity_heatmap(parity, tmp_path / "p.png", theme)
        p2 = plot_decomposition(decomp, tmp_path / "d.png", theme)
        p3 = plot_controlled_experiment(
            pd.Series({"hin_Deva": 2.4, "tam_Taml": 3.0}),
            pd.Series({"hin_Deva": 1.1, "tam_Taml": 1.6}),
            tmp_path / "e.png", theme,
        )
        p4 = plot_vocab_sweep(
            pd.DataFrame({"vocab": [8000, 16000], "hin_Deva": [1.9, 1.6]}),
            tmp_path / "v.png", theme,
        )
        for p in (p1, p2, p3, p4):
            assert p.exists() and p.stat().st_size > 5_000, p
            assert p.stem.endswith(theme.name)


def test_render_all_produces_light_and_dark(tmp_path, parity, decomp) -> None:
    written = render_all(out_dir=tmp_path, parity=parity, decomposition=decomp)
    assert len(written) == 4  # 2 figures x 2 themes
    assert {p.stem.rsplit("-", 1)[1] for p in written} == {"light", "dark"}


def test_render_all_survives_a_bad_figure(tmp_path, parity) -> None:
    """One broken figure must not destroy an otherwise complete report."""
    bad = pd.DataFrame([{"tokenizer": "x", "lang": "zzz", "structural": 1.0}])
    written = render_all(out_dir=tmp_path, parity=parity, decomposition=bad)
    assert len(written) == 2  # parity still rendered in both themes


def test_decomposition_rejects_missing_language(tmp_path, decomp) -> None:
    with pytest.raises(ValueError, match="no decomposition rows"):
        plot_decomposition(decomp, tmp_path / "x.png", THEMES["light"], lang="tam_Taml")


# ---------------------------------------------------------------------------
# labelling
# ---------------------------------------------------------------------------

def test_axes_use_readable_names_not_iso_codes() -> None:
    """Codes like asm_Beng are for data; readers get 'Assamese'."""
    labels = lang_labels()
    assert labels["hin_Deva"] == "Hindi"
    assert labels["asm_Beng"] == "Assamese"
    assert labels["eng_Latn"] == "English"


# ---------------------------------------------------------------------------
# palette guarantees
# ---------------------------------------------------------------------------

def test_themes_expose_distinct_cause_colours() -> None:
    for theme in THEMES.values():
        assert theme.structural != theme.vocabulary
        assert theme.structural == theme.series[0]
        assert theme.vocabulary == theme.series[1]


def test_sequential_ramp_is_monotonically_darker() -> None:
    """A sequential ramp must be ordered by lightness or magnitude misreads."""
    def luminance(hexs: str) -> float:
        r, g, b = (int(hexs[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    for theme in THEMES.values():
        lums = [luminance(c) for c in theme.sequential]
        assert lums == sorted(lums, reverse=True), f"{theme.name} ramp not monotonic"


def test_light_and_dark_surfaces_differ_from_their_ink() -> None:
    for theme in THEMES.values():
        assert theme.surface != theme.ink
        assert theme.grid != theme.surface
