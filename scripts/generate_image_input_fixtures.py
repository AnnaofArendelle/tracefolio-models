#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Write reproducible 32 MP PNG color modes without pixel-sized Python arrays."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, __version__ as pillow_version


def generate(destination: Path, width: int = 8000, height: int = 4000):
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {
        "schema": 1,
        "recipe": "fixed-eight-by-four-color-blocks-v1",
        "width": width,
        "height": height,
        "pillow": pillow_version,
        "images": [],
    }
    for mode, name in (("RGB", "rgb"), ("RGBA", "rgba"), ("P", "p"), ("I;16", "i16")):
        target = destination / f"{name}.png"
        with Image.new(mode, (width, height)) as image:
            if mode == "P":
                image.putpalette(
                    [component for i in range(256) for component in (i, (i * 73) % 256, 255 - i)]
                )
                image.info["transparency"] = bytes(range(256))
            draw = ImageDraw.Draw(image)
            for y in range(4):
                for x in range(8):
                    color = ((x * 37 + y * 17) % 256, (x * 11 + y * 71) % 256, 255 - x * 29)
                    if mode == "RGBA":
                        color += ((x + y) % 4 * 85,)
                    elif mode == "P":
                        color = x * 31 + y
                    elif mode == "I;16":
                        color = (0, 1, 254, 255, 256, 1024, 32768, 65535)[(x + y) % 8]
                    draw.rectangle(
                        (
                            x * width // 8,
                            y * height // 4,
                            (x + 1) * width // 8 - 1,
                            (y + 1) * height // 4 - 1,
                        ),
                        fill=color,
                    )
            with target.open("xb") as output:
                image.save(output, format="PNG", compress_level=1)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with Image.open(target) as saved:
            if saved.mode != mode or saved.size != (width, height):
                raise ValueError("fixture encoding changed its mode or dimensions")
        manifest["images"].append(
            {"mode": mode, "path": target.name, "bytes": target.stat().st_size, "sha256": digest}
        )
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"directory": str(destination.resolve()), **manifest}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--width", type=int, default=8000)
    parser.add_argument("--height", type=int, default=4000)
    args = parser.parse_args()
    if args.width < 8 or args.height < 4:
        parser.error("the fixed color blocks require at least 8 by 4 pixels")
    generate(args.destination, args.width, args.height)
