"""Image decoding and request parsing.

The service accepts a job as multipart/form-data:

* ``job_id`` (optional form field; generated if absent)
* one or more ``images`` file parts; each part's filename is used as the
  per-image id, and the parts are scored in the order they are received.

Accepted formats are anything Pillow reads (PNG/JPEG/BMP/TIFF...).  Images are
converted to 8-bit grayscale, matching the description of grayscale crops.
"""

from __future__ import annotations

import io
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

# Guard against decompression bombs and absurd inputs for a crop re-scoring job.
MAX_IMAGES_PER_JOB = 256
MAX_DIMENSION = 20_000
MAX_TOTAL_PIXELS = 200_000_000


class ImageDecodeError(ValueError):
    """Raised when an uploaded part cannot be used as a grayscale crop."""


@dataclass
class DecodedImage:
    image_id: str
    array: np.ndarray


@dataclass
class DecodedJob:
    job_id: str
    images: list[DecodedImage]


def _read_one(name: str, raw: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(raw)) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ImageDecodeError(f"{name}: empty image")
            if width > MAX_DIMENSION or height > MAX_DIMENSION:
                raise ImageDecodeError(
                    f"{name}: dimensions {width}x{height} exceed "
                    f"{MAX_DIMENSION}px per side"
                )
            gray = img.convert("L")
            array = np.asarray(gray, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ImageDecodeError(f"{name}: unrecognised image format") from exc
    except OSError as exc:
        raise ImageDecodeError(f"{name}: cannot decode image ({exc})") from exc
    if array.ndim != 2:  # pragma: no cover - convert('L') guarantees 2-D
        raise ImageDecodeError(f"{name}: expected a 2-D grayscale image")
    return np.ascontiguousarray(array)


def decode_job(
    job_id: str | None, parts: Iterable[tuple[str, bytes]]
) -> DecodedJob:
    """Decode uploaded ``(filename, bytes)`` pairs into a job.

    Raises :class:`ImageDecodeError` if the request has no images or any part
    cannot be decoded.  Errors here are request-level (HTTP 400): the job is
    rejected before it reaches the card.
    """
    decoded: list[DecodedImage] = []
    seen: dict[str, int] = {}
    total_pixels = 0
    for raw_name, raw in parts:
        base = (raw_name or "image").strip() or "image"
        # Keep ids unique even if the client repeats a filename.
        count = seen.get(base, 0)
        seen[base] = count + 1
        image_id = base if count == 0 else f"{base}#{count + 1}"
        array = _read_one(image_id, raw)
        total_pixels += array.size
        if total_pixels > MAX_TOTAL_PIXELS:
            raise ImageDecodeError("job exceeds total pixel budget")
        decoded.append(DecodedImage(image_id=image_id, array=array))

    if not decoded:
        raise ImageDecodeError("request contains no images")
    if len(decoded) > MAX_IMAGES_PER_JOB:
        raise ImageDecodeError(
            f"job has {len(decoded)} images, limit is {MAX_IMAGES_PER_JOB}"
        )
    return DecodedJob(job_id=job_id or uuid.uuid4().hex, images=decoded)
