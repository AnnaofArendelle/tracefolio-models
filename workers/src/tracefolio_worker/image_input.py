# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded raster preparation and the original display-coordinate contract."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

from PIL import Image

from tracefolio_worker.ocr.rapid import InputBudgetExceeded
from tracefolio_worker.protocol.wire import staged_file
from tracefolio_worker.vision.direction import oriented_image

POLICY = "bounded-raster-v1"
SOURCE_PIXELS = 32_000_000
PREPARED_PIXELS = 16_000_000
MAX_SIDE = 16_384
SOURCE_BYTES = 128 * 1024 * 1024
PREPARED_BYTES = 64 * 1024 * 1024


def prepared_size(width, height):
    ratio = math.sqrt(PREPARED_PIXELS / (width * height))
    return max(1, math.floor(width * ratio)), max(1, math.floor(height * ratio))


@dataclass(frozen=True)
class PreparedImage:
    receipt: dict
    display_width: int
    display_height: int

    @classmethod
    def from_request(cls, value, source):
        if value is None:
            return None
        fields = {
            "policy",
            "path",
            "bytes",
            "sha256",
            "source_sha256",
            "source_width",
            "source_height",
            "orientation",
            "width",
            "height",
            "scale_x",
            "scale_y",
        }
        if not isinstance(value, dict) or set(value) != fields or value["policy"] != POLICY:
            raise ValueError("invalid prepared image receipt")
        if any(
            type(value[k]) is not int
            for k in ("bytes", "source_width", "source_height", "orientation", "width", "height")
        ):
            raise ValueError("invalid prepared image dimensions")
        width, height, orientation = (
            value["source_width"],
            value["source_height"],
            value["orientation"],
        )
        if (
            not 1 <= min(width, height) <= max(width, height) <= MAX_SIDE
            or not PREPARED_PIXELS < width * height <= SOURCE_PIXELS
            or not 1 <= orientation <= 8
            or not 0 < value["bytes"] <= PREPARED_BYTES
            or value["path"] != source["path"]
            or value["sha256"] != source["sha256"]
            or any(
                not isinstance(value[k], str)
                or len(value[k]) != 64
                or any(c not in "0123456789abcdef" for c in value[k])
                for k in ("sha256", "source_sha256")
            )
        ):
            raise ValueError("prepared image differs from frozen input")
        target = prepared_size(width, height)
        if orientation >= 5:
            width, height = height, width
            target = target[::-1]
        if (value["width"], value["height"]) != target or any(
            type(value[key]) not in (int, float)
            or not math.isfinite(value[key])
            or abs(value[key] - expected) > 1e-12
            for key, expected in (("scale_x", width / target[0]), ("scale_y", height / target[1]))
        ):
            raise ValueError("prepared image scale differs from policy")
        return cls(value, width, height)

    def selection(self, path, crop=None):
        """Return bounded RGB pixels and their original crop-local dimensions."""
        width, height = self.display_width, self.display_height
        if crop is not None and (
            not isinstance(crop, list)
            or len(crop) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in crop)
            or not 0 <= crop[0] < crop[2] <= width
            or not 0 <= crop[1] < crop[3] <= height
        ):
            raise ValueError("crop outside original display image")
        with Image.open(path) as source:
            if (
                source.format != "PNG"
                or source.mode != "RGB"
                or source.size != (self.receipt["width"], self.receipt["height"])
            ):
                raise ValueError("prepared PNG differs from receipt")
            if crop is None:
                return source.copy(), (width, height)
            sx, sy = source.width / width, source.height / height
            selected = crop[2] - crop[0], crop[3] - crop[1]
            target = (
                min(source.width, max(1, math.ceil(selected[0] * sx))),
                min(source.height, max(1, math.ceil(selected[1] * sy))),
            )
            pixels = source.resize(
                target,
                Image.Resampling.LANCZOS,
                box=(crop[0] * sx, crop[1] * sy, crop[2] * sx, crop[3] * sy),
            )
            return pixels, selected


def run_prepare(config, wire):
    if set(config) != {"staging", "source", "orientation_override", "policy"}:
        raise ValueError("invalid image preparation input")
    orientation = config["orientation_override"]
    staging = Path(config["staging"])
    if config["policy"] != POLICY or type(orientation) is not int or not 1 <= orientation <= 8:
        raise ValueError("invalid image preparation policy or direction")
    if not staging.is_absolute():
        raise ValueError("image preparation staging must be absolute")
    path = staged_file(staging, config["source"])
    if path.stat().st_size > SOURCE_BYTES:
        raise InputBudgetExceeded("image preparation source exceeds 128 MiB")
    with Image.open(path) as original:
        width, height = original.size
        if original.format not in {"JPEG", "PNG"}:
            raise ValueError("image preparation requires JPEG or PNG")
        if width * height > SOURCE_PIXELS or max(width, height) > MAX_SIDE:
            raise InputBudgetExceeded("image preparation source exceeds 32 MP or maximum side")
        if width * height <= PREPARED_PIXELS:
            raise ValueError("image preparation is only for sources above 16 MP")
        wire.emit("ready", {"module": "image-prepare", "policy": POLICY})
        # P/1 force nearest-neighbour resize; RGBA resize allocates a full-sized
        # premultiplied image. Convert first, then release each large allocation.
        if original.mode == "RGB":
            resized = original.resize(prepared_size(width, height), Image.Resampling.LANCZOS)
        else:
            rgb = original.convert("RGB")
            original.close()
            try:
                resized = rgb.resize(prepared_size(width, height), Image.Resampling.LANCZOS)
            finally:
                rgb.close()
    try:
        upright = oriented_image(resized, orientation)
    finally:
        resized.close()
    target = staging / "prepared.png"
    try:
        upright.info.clear()
        with target.open("xb") as output:
            upright.save(output, format="PNG", compress_level=1)
        size = target.stat().st_size
        if size > PREPARED_BYTES:
            raise InputBudgetExceeded("prepared PNG exceeds 64 MiB")
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        display = (height, width) if orientation >= 5 else (width, height)
        receipt = {
            "policy": POLICY,
            "path": target.name,
            "bytes": size,
            "sha256": digest,
            "source_sha256": config["source"]["sha256"],
            "source_width": width,
            "source_height": height,
            "orientation": orientation,
            "width": upright.width,
            "height": upright.height,
            "scale_x": display[0] / upright.width,
            "scale_y": display[1] / upright.height,
        }
    finally:
        upright.close()
    wire.emit("artifact", {"module": "image-prepare", "result": receipt})
    wire.emit("done", {"status": "completed"})
