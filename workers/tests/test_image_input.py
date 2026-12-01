# SPDX-License-Identifier: AGPL-3.0-only
import copy
import hashlib
import io
import json
import struct
import subprocess
import sys
from types import SimpleNamespace
import zlib

import numpy as np
from PIL import Image
import pytest

from tracefolio_worker.description import caption_image
from tracefolio_worker.image_input import POLICY, PreparedImage, run_prepare
from tracefolio_worker.ocr.rapid import InputBudgetExceeded, RapidAdapter


class Events:
    def __init__(self):
        self.rows = []

    def emit(self, kind, payload):
        self.rows.append((kind, payload))


def descriptor(path):
    return {"path": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_prepare_preserves_original_and_emits_fixed_receipt(tmp_path):
    source = tmp_path / "source.png"
    with Image.new("RGBA", (4001, 4000), (235, 0, 30, 0)) as image:
        image.paste((0, 20, 240, 255), (2000, 0, 4001, 4000))
        exif = Image.Exif()
        exif[274] = 3
        image.save(source, exif=exif)
    frozen = descriptor(source)
    events = Events()
    config = {
        "staging": str(tmp_path),
        "source": frozen,
        "orientation_override": 6,
        "policy": POLICY,
    }
    run_prepare(config, events)
    assert [kind for kind, _ in events.rows] == ["ready", "artifact", "done"]
    receipt = events.rows[1][1]["result"]
    assert receipt["source_width"] == 4001 and receipt["source_height"] == 4000
    assert (receipt["width"], receipt["height"]) == (3999, 4000)
    assert receipt["scale_x"] == 4000 / 3999 and receipt["scale_y"] == 4001 / 4000
    assert descriptor(source) == frozen
    prepared = tmp_path / receipt["path"]
    assert receipt["sha256"] == descriptor(prepared)["sha256"]
    assert receipt["bytes"] == prepared.stat().st_size
    geometry = PreparedImage.from_request(receipt, descriptor(prepared))
    assert (geometry.display_width, geometry.display_height) == (4000, 4001)
    with Image.open(prepared) as image:
        assert image.mode == "RGB" and not image.info and not image.getexif()
        assert image.getpixel((100, 100))[0] > 230
        assert image.getpixel((100, 3900))[2] > 230
    with pytest.raises(FileExistsError):
        run_prepare(config, Events())
    for key, value in (("scale_x", 1), ("width", 4000), ("source_sha256", "not-a-hash")):
        with pytest.raises(ValueError):
            PreparedImage.from_request({**receipt, key: value}, descriptor(prepared))


def test_prepare_checks_source_budget_before_decode(tmp_path):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    source = tmp_path / "too-large.png"
    # A valid header with no pixel stream must be rejected by dimensions first.
    source.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 8001, 4000, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", b"")
        + chunk(b"IEND", b"")
    )
    with pytest.raises(InputBudgetExceeded, match="32 MP"):
        run_prepare(
            {
                "staging": str(tmp_path),
                "source": descriptor(source),
                "orientation_override": 1,
                "policy": POLICY,
            },
            Events(),
        )
    with Image.new("RGB", (10, 10)) as image:
        image.save(source)
    with pytest.raises(ValueError, match="above 16 MP"):
        run_prepare(
            {
                "staging": str(tmp_path),
                "source": descriptor(source),
                "orientation_override": 1,
                "policy": POLICY,
            },
            Events(),
        )
    assert not (tmp_path / "prepared.png").exists()


@pytest.mark.parametrize(
    "orientation,colors",
    [
        (1, (0, 1, 2, 3)),
        (2, (1, 0, 3, 2)),
        (3, (3, 2, 1, 0)),
        (4, (2, 3, 0, 1)),
        (5, (0, 2, 1, 3)),
        (6, (2, 0, 3, 1)),
        (7, (3, 1, 2, 0)),
        (8, (1, 3, 0, 2)),
    ],
)
def test_prepare_all_eight_directions_without_metadata(tmp_path, monkeypatch, orientation, colors):
    from tracefolio_worker import image_input

    # The real 16/32 MP gates are tested separately; use a small raster to check
    # all direction pixels and swapped geometry without eight large decodes.
    monkeypatch.setattr(image_input, "PREPARED_PIXELS", 32)
    source = tmp_path / "source.png"
    palette = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    with Image.new("RGB", (16, 8)) as image:
        for color, box in zip(
            palette, ((0, 0, 8, 4), (8, 0, 16, 4), (0, 4, 8, 8), (8, 4, 16, 8)), strict=True
        ):
            image.paste(color, box)
        image.save(source)
    events = Events()
    run_prepare(
        {
            "staging": str(tmp_path),
            "source": descriptor(source),
            "orientation_override": orientation,
            "policy": POLICY,
        },
        events,
    )
    receipt = events.rows[1][1]["result"]
    with Image.open(tmp_path / "prepared.png") as image:
        assert image.size == ((4, 8) if orientation >= 5 else (8, 4))
        observed = [
            image.getpixel(p)
            for p in (
                (0, 0),
                (image.width - 1, 0),
                (0, image.height - 1),
                (image.width - 1, image.height - 1),
            )
        ]
        assert np.allclose(observed, [palette[i] for i in colors], atol=5)
    parsed = PreparedImage.from_request(receipt, descriptor(tmp_path / "prepared.png"))
    assert (parsed.display_width, parsed.display_height) == (
        (8, 16) if orientation >= 5 else (16, 8)
    )


@pytest.fixture
def geometry(tmp_path):
    # Deliberately tiny typed geometry exercises unequal scale axes without a
    # full 16 MP allocation in every coordinate test. Receipt admission is above.
    path = tmp_path / "prepared.png"
    with Image.new("RGB", (39, 19), "red") as image:
        image.paste("blue", (20, 0, 39, 19))
        image.save(path)
    receipt = {
        "policy": POLICY,
        **descriptor(path),
        "bytes": path.stat().st_size,
        "source_sha256": "a" * 64,
        "source_width": 81,
        "source_height": 41,
        "orientation": 1,
        "width": 39,
        "height": 19,
        "scale_x": 81 / 39,
        "scale_y": 41 / 19,
    }
    return path, PreparedImage(receipt, 81, 41)


def boundary_adapter(seen):
    adapter = RapidAdapter.__new__(RapidAdapter)

    def infer(pixels, *_):
        seen.append(pixels)
        height, width = pixels.shape[:2]
        box = [[0, 0], [width, 0], [width, height], [0, height]]
        return SimpleNamespace(txts=["边界"], scores=[0.9], boxes=np.array([box])), {
            "schema": 1,
            "unexamined_contours": 0,
            "candidates": [
                {
                    "polygon": box,
                    "text": "边界",
                    "reason": "recognized",
                    "segment": 0,
                    "recognition_score": 0.9,
                    "detection_score": 0.9,
                }
            ],
        }

    adapter.infer = infer
    return adapter


@pytest.mark.parametrize("crop", [None, [7, 3, 70, 39], [80, 40, 81, 41]])
def test_prepared_ocr_maps_body_and_candidates_to_original_crop(geometry, crop):
    path, prepared = geometry
    seen = []
    result = boundary_adapter(seen).extract(path, crop=crop, prepared_image=prepared)
    width, height = (81, 41) if crop is None else (crop[2] - crop[0], crop[3] - crop[1])
    expected = [[0, 0], [width, 0], [width, height], [0, height]]
    assert np.allclose(result["segments"][0]["anchor"]["polygon"], expected)
    assert (
        result["segments"][0]["anchor"]["polygon"]
        == result["diagnostics"]["candidates"][0]["polygon"]
    )
    assert (result["width"], result["height"]) == (width, height)
    assert result["processing"]["input_width"] == seen[0].shape[1]
    assert result["processing"]["recognition_input"] == "reduced_resolution_text_crops"


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_prepared_correction_returns_original_quadrilateral(geometry, turns):
    path, prepared = geometry
    correction = {"quad": [[0.1, 0.1], [0.9, 0.2], [0.8, 0.9], [0.2, 0.8]], "turns": turns}
    result = boundary_adapter([]).extract(path, correction=correction, prepared_image=prepared)
    expected = np.roll(np.array(correction["quad"]) * [81, 41], turns, axis=0)
    assert np.allclose(result["segments"][0]["anchor"]["polygon"], expected, atol=1e-5)
    assert (
        result["processing"]["recognition_input"]
        == "reduced_resolution_manually_corrected_text_crops"
    )


def test_prepared_corrected_tile_returns_original_selection(geometry):
    path, prepared = geometry
    correction = {"quad": [[0, 0], [1, 0], [1, 1], [0, 1]], "turns": 0}
    result = boundary_adapter([]).extract(
        path,
        correction=correction,
        corrected_crop={"left": 13, "top": 7, "right": 67, "bottom": 35},
        prepared_image=prepared,
    )
    assert np.allclose(
        result["segments"][0]["anchor"]["polygon"],
        [[13, 7], [67, 7], [67, 35], [13, 35]],
        atol=1e-5,
    )


def test_prepared_caption_uses_original_crop_and_keeps_384_limit(geometry):
    path, prepared = geometry
    with Image.open(io.BytesIO(caption_image(path, [50, 0, 81, 41], 1, prepared))) as image:
        assert max(image.size) <= 384
        assert image.getpixel((image.width // 2, image.height // 2))[2] > 230


def test_known_zero_orientation_requires_explicit_resolved_direction(tmp_path):
    path = tmp_path / "source.jpg"
    # The diagnosed producer writes TIFF LONG/count=1/value=0, not SHORT.
    exif = b"Exif\x00\x00II*\x00" + struct.pack("<IHHHII", 8, 1, 274, 4, 1, 0) + b"\x00" * 4
    with Image.new("RGB", (24, 16), "red") as image:
        image.save(path, exif=exif)
    with pytest.raises(ValueError, match="direction"):
        boundary_adapter([]).extract(path)
    result = boundary_adapter([]).extract(path, orientation_override=1)
    assert result["exif_orientation"] == 1


def test_prepare_refuses_session_without_loading_models(tmp_path):
    req = {
        "schema": 1,
        "task_id": "prepare",
        "attempt": 1,
        "config_hash": "a" * 64,
        "module": "image-prepare",
        "input": {},
    }
    result = subprocess.run(
        [sys.executable, "-B", "-m", "tracefolio_worker", "--session"],
        input=json.dumps(req).encode() + b"\n",
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert "short-lived process" in result.stderr.decode()
    assert json.loads(result.stdout)["payload"]["code"] == "adapter_failed"


def test_prepared_pose_restores_boxes_points_and_transform(geometry, monkeypatch):
    from tracefolio_worker.protocol import dispatch as module
    from tracefolio_worker.vision import objects, pose

    path, prepared = geometry
    (path.parent / "models.json").write_text(json.dumps({"assets": []}))
    monkeypatch.setattr(module, "staged_file", lambda root, spec: path)
    monkeypatch.setattr(PreparedImage, "from_request", lambda *args: prepared)

    class Detector:
        def __init__(self, *_):
            pass

        def preflight(self, *_):
            return {"objects": [{"label": "person"}]}

        def extract_pixels(self, pixels):
            return {
                "width": 39,
                "height": 19,
                "coverage": "complete",
                "issues": [],
                "objects": [{"ordinal": 0, "label": "person", "box": [0, 0, 39, 19]}],
            }

    class Pose:
        def __init__(self, *_):
            pass

        def extract_pixels(self, pixels, parent):
            return {
                "parent_box": [0, 0, 39, 19],
                "points": [[-1, 20]] * 17,
                "transform": {"center": [19.5, 9.5], "scale": [39, 19]},
            }

    monkeypatch.setattr(objects, "ObjectAdapter", Detector)
    monkeypatch.setattr(pose, "PoseAdapter", Pose)
    events = Events()
    config = {
        "runtime": str(path.parent),
        "staging": str(path.parent),
        "source": descriptor(path),
        "probe": descriptor(path),
        "sentinel": "person",
        "next_ordinal": 0,
        "input_schema": 3,
        "crop": None,
        "image_input_policy": POLICY,
        "prepared_image": prepared.receipt,
        "orientation_override": 1,
    }
    module.dispatch(
        {"module": "pose", "input": config},
        events,
        models={"assets": {"object": None, "pose": None}},
    )
    result = events.rows[1][1]["result"]
    assert result["objects"][0]["box"] == [0, 0, 81, 41]
    assert result["poses"][0]["parent_box"] == [0, 0, 81, 41]
    assert result["poses"][0]["points"][0] == pytest.approx([-81 / 39, 20 * 41 / 19])
    assert result["poses"][0]["transform"] == {"center": [40.5, 20.5], "scale": [81, 41]}
    assert (result["width"], result["height"]) == (81, 41)


def test_new_small_image_request_keeps_old_output(geometry, monkeypatch):
    from tracefolio_worker.protocol import dispatch as module

    path, _ = geometry
    config = {
        "runtime": str(path.parent),
        "staging": str(path.parent),
        "source": descriptor(path),
        "probe": descriptor(path),
        "sentinel": "text",
        "next_ordinal": 0,
        "input_schema": 2,
        "crop": None,
        "orientation_override": 1,
    }
    adapter = boundary_adapter([])
    monkeypatch.setattr(module, "checked_ocr", lambda *_: (adapter, {"segments": [1]}))
    legacy, current = Events(), Events()
    module.dispatch({"module": "ocr", "input": copy.deepcopy(config)}, legacy, {"assets": {}})
    config.update(input_schema=3, image_input_policy=POLICY, prepared_image=None)
    module.dispatch({"module": "ocr", "input": config}, current, {"assets": {}})
    assert current.rows[1][1]["result"]["processing"].pop("image_input_policy") == POLICY
    assert legacy.rows == current.rows
