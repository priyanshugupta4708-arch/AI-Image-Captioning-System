from __future__ import annotations

import io
from dataclasses import dataclass
from typing import BinaryIO

from PIL import Image, ImageOps, UnidentifiedImageError


MAX_IMAGE_SIZE_MB = 12
MAX_IMAGE_PIXELS = 12_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}


@dataclass(frozen=True)
class ImageMetadata:
    width: int
    height: int
    format: str
    size_mb: float


def validate_and_open_image(uploaded_file: BinaryIO) -> tuple[Image.Image, ImageMetadata]:
    raw_bytes = uploaded_file.getvalue()
    size_mb = len(raw_bytes) / (1024 * 1024)

    if size_mb > MAX_IMAGE_SIZE_MB:
        raise ValueError(f"Image size is {size_mb:.1f} MB. Please upload an image under {MAX_IMAGE_SIZE_MB} MB.")

    try:
        image = Image.open(io.BytesIO(raw_bytes))
        image.verify()
        image = Image.open(io.BytesIO(raw_bytes))
        image_format = image.format
        image = ImageOps.exif_transpose(image)
    except UnidentifiedImageError as exc:
        raise ValueError("This file is not a valid image. Please upload a JPG, PNG, or WEBP image.") from exc
    except Exception as exc:
        raise ValueError("The uploaded image appears to be corrupted. Please try another image.") from exc

    if image_format not in ALLOWED_FORMATS:
        raise ValueError("Unsupported image format. Please upload a JPG, PNG, or WEBP image.")

    width, height = image.size
    if width * height > MAX_IMAGE_PIXELS:
        image.thumbnail((3200, 3200), Image.Resampling.LANCZOS)
        width, height = image.size

    metadata = ImageMetadata(
        width=width,
        height=height,
        format=image_format or "UNKNOWN",
        size_mb=round(size_mb, 2),
    )
    return image.convert("RGB"), metadata


def build_caption_download(caption: str, metadata: ImageMetadata, model_name: str, inference_time: float) -> str:
    return "\n".join(
        [
            "AI Image Captioning System",
            "",
            f"Caption: {caption}",
            f"Model: {model_name}",
            f"Inference Time: {inference_time:.2f}s",
            f"Image Resolution: {metadata.width} x {metadata.height}",
            f"Image Format: {metadata.format}",
            f"Image Size: {metadata.size_mb:.2f} MB",
        ]
    )
