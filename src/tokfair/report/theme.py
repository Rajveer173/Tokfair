"""Chart design tokens.

Colours are the validated reference palette. The categorical pair used for the
two-cause decomposition (blue ``#2a78d6`` / orange ``#eb6834`` light,
``#3987e5`` / ``#d95926`` dark) clears every gate in both modes — worst-pair CVD
ΔE 24.7 light and 26.8 dark against an ≥8 target, normal-vision ΔE 33.6 and 31.8
against a ≥15 floor, and both slots exceed 3:1 contrast on their surface.

Every figure is rendered twice, light and dark, and embedded in the README with
``<picture>`` so it follows the reader's GitHub theme. The dark steps are chosen
for the dark surface, not produced by inverting the light ones.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Theme", "LIGHT", "DARK", "THEMES"]


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    page: str
    ink: str
    ink_secondary: str
    muted: str
    grid: str
    axis: str

    # Categorical slots, in fixed order. Never cycled: a chart needing a ninth
    # series folds into "Other" or facets instead.
    series: tuple[str, ...]

    # Single-hue ramp for magnitude, light -> dark.
    sequential: tuple[str, ...]

    good: str
    critical: str

    @property
    def structural(self) -> str:
        """Colour for the pre-tokenizer-caused share of the tax."""
        return self.series[0]

    @property
    def vocabulary(self) -> str:
        """Colour for the vocabulary-caused share of the tax."""
        return self.series[1]


LIGHT = Theme(
    name="light",
    surface="#fcfcfb",
    page="#f9f9f7",
    ink="#0b0b0b",
    ink_secondary="#52514e",
    muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series=("#2a78d6", "#eb6834", "#1baf7a", "#eda100",
            "#e87ba4", "#008300", "#4a3aa7", "#e34948"),
    sequential=("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
                "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
                "#0d366b"),
    good="#0ca30c",
    critical="#d03b3b",
)

DARK = Theme(
    name="dark",
    surface="#1a1a19",
    page="#0d0d0d",
    ink="#ffffff",
    ink_secondary="#c3c2b7",
    muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series=("#3987e5", "#d95926", "#199e70", "#c98500",
            "#d55181", "#008300", "#9085e9", "#e66767"),
    sequential=("#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
                "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
                "#0d366b"),
    good="#0ca30c",
    critical="#d03b3b",
)

THEMES = {"light": LIGHT, "dark": DARK}
