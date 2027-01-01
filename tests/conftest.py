import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cli"))
sys.path.insert(0, str(ROOT / "eval" / "known_item"))

sys.path.insert(0, str(ROOT / "api"))


@pytest.fixture(autouse=True)
def disable_external_explanations(monkeypatch):
    """Tests never call real language model providers unless they mock them."""
    import explain

    for name in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "BINGO_ANTHROPIC_FALLBACK", "BINGO_DAILY_EXPLANATIONS"):
        monkeypatch.delenv(name, raising=False)
    explain._cache.clear()
    explain._anthropic_blocked_until = 0.0
    yield
    explain._cache.clear()
    explain._anthropic_blocked_until = 0.0
