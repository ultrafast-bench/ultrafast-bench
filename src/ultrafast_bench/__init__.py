"""UltraFast-Bench: single-stream low-latency LLM decode optimization benchmark."""

from pathlib import Path


def repo_root() -> Path:
    """Return the repository root when running from a source checkout."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").is_file() or (parent / "configs").is_dir():
            return parent
    return here.parents[2]


ROOT = repo_root()
__all__ = ["ROOT", "repo_root"]
