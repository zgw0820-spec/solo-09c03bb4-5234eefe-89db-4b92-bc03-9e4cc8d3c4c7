"""Deterministic fixed-weight convolution model used to simulate one GPU card.

The model is intentionally small and fully deterministic:

* weights are derived from a fixed seed at process start, never trained;
* every operation has a fixed reduction order so that the score of an image is
  *bitwise identical* whether it is inferred alone or inside a larger batch;
* the "card memory" is simulated by a configurable limit on the number of
  padded pixels a single batch may allocate.

Why masking matters: the batch canvas is padded to ``batch_size * max_h *
max_w`` and all images are placed at the origin.  Without masking, the second
convolution would read activations that spill over an image's own border from
the zero-filled canvas.  That is harmless (the spill is zeros), but it would
still be identical to single inference.  The real difference arises because
neighbouring *batch rows* do not interact at all; the only risk is the
first-layer output outside an image's region being non-zero garbage from the
conv halo.  We zero those regions between layers, which makes the batch
computation structurally identical to single-image inference.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

DTYPE = np.float32

# Fixed architecture.
CONV1_OUT = 8
CONV2_OUT = 16
HIDDEN = 8
SEED = 204_061_126


class OutOfMemoryError(RuntimeError):
    """Raised when a padded batch would exceed the simulated card budget."""

    def __init__(self, padded_pixels: int, limit: int) -> None:
        self.padded_pixels = padded_pixels
        self.limit = limit
        super().__init__(
            f"padded batch needs {padded_pixels} px, card limit is {limit} px"
        )


def padded_pixels(shapes: Sequence[tuple[int, int]]) -> int:
    """Pixels after padding a batch to ``len(shapes) * max_h * max_w``."""
    if not shapes:
        return 0
    height = max(h for h, _ in shapes)
    width = max(w for _, w in shapes)
    return len(shapes) * height * width


def _conv3x3(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Zero-padded 3x3 convolution with a fixed reduction order.

    ``einsum` (``optimize=False``) is used instead of a BLAS matmul on purpose:
    BLAS may pick different kernels/blocking for different matrix shapes, which
    would make a batched result differ from a single-image result.  ``einsum``
    sums the nine taps in a fixed order for every output element regardless of
    how many rows the batch has.
    """
    n, c, h, wd = x.shape
    out_channels = w.shape[0]
    xp = np.zeros((n, c, h + 2, wd + 2), dtype=x.dtype)
    xp[:, :, 1:-1, 1:-1] = x
    out = np.zeros((n, out_channels, h, wd), dtype=x.dtype)
    for ci in range(c):
        windows = sliding_window_view(xp[:, ci], (3, 3), axis=(1, 2))
        cols = np.ascontiguousarray(windows).reshape(n * h * wd, 9)
        kernel = w[:, ci, :, :].reshape(out_channels, 9).T  # (9, out_channels)
        partial = np.einsum("mk,ko->mo", cols, kernel, optimize=False)
        out += partial.reshape(n, h, wd, out_channels).transpose(0, 3, 1, 2)
    out += b[None, :, None, None]
    return out


class Card:
    """Simulates a single accelerator with a padded-pixel budget."""

    def __init__(self, pixel_limit: int, seed: int = SEED) -> None:
        if pixel_limit <= 0:
            raise ValueError("pixel_limit must be positive")
        self.pixel_limit = pixel_limit
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, np.sqrt(2 / 9), (CONV1_OUT, 1, 3, 3)).astype(DTYPE)
        self.b1 = np.zeros(CONV1_OUT, dtype=DTYPE)
        self.w2 = rng.normal(
            0, np.sqrt(2 / (9 * CONV1_OUT)), (CONV2_OUT, CONV1_OUT, 3, 3)
        ).astype(DTYPE)
        self.b2 = np.zeros(CONV2_OUT, dtype=DTYPE)
        self.w3 = rng.normal(0, np.sqrt(2 / CONV2_OUT), (HIDDEN, CONV2_OUT)).astype(DTYPE)
        self.b3 = np.zeros(HIDDEN, dtype=DTYPE)
        self.w4 = rng.normal(0, np.sqrt(2 / HIDDEN), (1, HIDDEN)).astype(DTYPE)
        self.b4 = np.zeros(1, dtype=DTYPE)

    # -- budget ---------------------------------------------------------
    def batch_cost(self, images: Sequence[np.ndarray]) -> int:
        return padded_pixels([image.shape for image in images])

    def check_fits(self, images: Sequence[np.ndarray]) -> None:
        cost = self.batch_cost(images)
        if cost > self.pixel_limit:
            raise OutOfMemoryError(cost, self.pixel_limit)

    # -- inference ------------------------------------------------------
    def run(self, images: Sequence[np.ndarray]) -> list[float]:
        """Score a batch.

        Raises ``OutOfMemoryError`` *before* allocating if the padded batch
        exceeds the budget, mirroring a CUDA OOM on the first kernel launch.
        """
        if not images:
            return []
        self.check_fits(images)
        return [float(score) for score in self._infer(images)]

    def _infer(self, images: Sequence[np.ndarray]) -> np.ndarray:
        shapes = [image.shape for image in images]
        height = max(h for h, _ in shapes)
        width = max(w for _, w in shapes)
        n = len(images)

        canvas = np.zeros((n, 1, height, width), dtype=DTYPE)
        for i, image in enumerate(images):
            h, w = image.shape
            canvas[i, 0, :h, :w] = image.astype(DTYPE) / DTYPE(255.0)

        act = np.maximum(_conv3x3(canvas, self.w1, self.b1), 0)
        # Zero everything outside each image's own region so that layer two is
        # identical to single-image inference (whose canvas is exactly h x w).
        for i, (h, w) in enumerate(shapes):
            act[i, :, h:, :] = 0
            act[i, :, :, w:] = 0
        act = np.maximum(_conv3x3(act, self.w2, self.b2), 0)

        features = np.empty((n, CONV2_OUT), dtype=DTYPE)
        for i, (h, w) in enumerate(shapes):
            region = np.ascontiguousarray(act[i, :, :h, :w])
            features[i] = region.sum(axis=(1, 2), dtype=np.float64) / (h * w)

        hidden = np.tanh(
            np.einsum("nk,ok->no", features, self.w3, optimize=False) + self.b3
        )
        logits = np.einsum("nk,ok->no", hidden, self.w4, optimize=False) + self.b4
        return 1.0 / (1.0 + np.exp(-logits[:, 0]))
