"""Score invariance: batched inference must equal single-image inference."""

from __future__ import annotations

import numpy as np

from app.model import Card, OutOfMemoryError, padded_pixels
from tests.conftest import make_image


def test_padded_pixels_is_n_times_max_area():
    shapes = [(10, 20), (30, 5), (7, 7)]
    assert padded_pixels(shapes) == 3 * 30 * 20
    assert padded_pixels([]) == 0


def test_batch_score_bitwise_equals_single(card: Card):
    rng = np.random.default_rng(99)
    images = [
        make_image(int(rng.integers(1, 80)), int(rng.integers(1, 80)), seed=i)
        for i in range(10)
    ]
    singles = np.array([card.run([image])[0] for image in images])
    batched = np.array(card.run(images))
    # Exact, not approximate: the spec requires batched == single.
    assert np.array_equal(batched, singles)


def test_order_does_not_affect_scores(card: Card):
    images = [make_image(30, 30, seed=i) for i in range(6)]
    forward = card.run(images)
    backward = card.run(list(reversed(images)))
    assert forward == list(reversed(backward))


def test_random_subset_batches_match_singles(card: Card):
    images = [make_image(1 + (i * 7) % 40, 1 + (i * 11) % 40, seed=i) for i in range(9)]
    singles = [card.run([image])[0] for image in images]
    rng = np.random.default_rng(3)
    for _ in range(100):
        size = int(rng.integers(1, len(images) + 1))
        idx = sorted(rng.choice(len(images), size=size, replace=False).tolist())
        batch = card.run([images[i] for i in idx])
        assert batch == [singles[i] for i in idx]


def test_single_pixel_images(card: Card):
    images = [make_image(1, 1, seed=i) for i in range(4)]
    singles = [card.run([image])[0] for image in images]
    assert card.run(images) == singles


def test_oom_raised_before_scoring():
    card = Card(pixel_limit=999)
    with np.testing.assert_raises(OutOfMemoryError):
        card.run([make_image(40, 40)])


def test_zero_limit_rejected():
    with np.testing.assert_raises(ValueError):
        Card(pixel_limit=0)
