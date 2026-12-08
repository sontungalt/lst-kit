"""Send easy tasks to a cheaper model. Everything else stays on the main model."""

import re

# Word boundaries so "designer" does not count as "design".
_EASY = re.compile(
    r"\b(summarize|summary|classify|classification|extract|translate|rephrase|spell(?:ing)?|typo)\b",
    re.I,
)
_HARD = re.compile(
    r"\b(implement|refactor|debug|architect|design|rojo|shader|luau|script|write|build|fix)\b",
    re.I,
)


def route_task(task: str) -> str:
    """Return 'cheap' or 'primary'. Unknown tasks stay on the primary model."""
    if _HARD.search(task):
        return "primary"
    if _EASY.search(task):
        return "cheap"
    return "primary"
