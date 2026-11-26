"""Shared test helpers."""

from __future__ import annotations

import numpy as np
import pytest

from app.model import Card


def make_image(height: int, width: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (height, width), dtype=np.uint8)


def make_images(count: int, height: int = 40, width: int = 40) -> list[np.ndarray]:
    return [make_image(height, width, seed=i) for i in range(count)]


@pytest.fixture
def card() -> Card:
    return Card(pixel_limit=10_000_000)
