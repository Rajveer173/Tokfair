"""tokfair — measuring and reducing the tokenization tax on Indian languages.

Claim under test: production LLM tokenizers spend several times more tokens to
express the same meaning in Indian languages than in English, and that gap is a
direct, measurable tax on cost, latency and usable context length for roughly a
billion people. This package measures the gap on parallel text, and builds
tokenizers that narrow it.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
