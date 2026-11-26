"""Runtime configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_PIXEL_LIMIT = 4_000_000


@dataclass(frozen=True)
class Settings:
    """Service settings.

    ``pixel_limit`` is the simulated single-card memory budget, expressed as
    the maximum number of *padded* pixels a single batch may allocate.  A
    batch is padded to ``batch_size * max_height * max_width``.
    """

    pixel_limit: int = DEFAULT_PIXEL_LIMIT
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.pixel_limit <= 0:
            raise ValueError("PIXEL_LIMIT must be a positive integer")

    @classmethod
    def from_env(cls) -> Settings:
        raw = os.environ.get("PIXEL_LIMIT", str(DEFAULT_PIXEL_LIMIT))
        try:
            pixel_limit = int(raw)
        except ValueError as exc:  # pragma: no cover - trivial
            raise ValueError(f"PIXEL_LIMIT must be an integer, got {raw!r}") from exc
        return cls(
            pixel_limit=pixel_limit,
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        )
