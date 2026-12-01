#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Measure sequential packaged one-shot preparation, retaining protocol and RSS evidence."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from PIL import Image


def process_group_rss(group):
    total, members = 0, []
    page = os.sysconf("SC_PAGE_SIZE")
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text().rpartition(")")[2].split()
            if int(stat[2]) != group:
                continue
            resident = int((entry / "statm").read_text().split()[1]) * page
        except (FileNotFoundError, ProcessLookupError):
            continue
        total += resident
        members.append(int(entry.name))
    return total, members


def measure(runtime: Path, fixtures: Path, destination: Path, orientation: int, sample_ms: int):
    destination.mkdir(parents=True, exist_ok=False)
    manifest_path = runtime / "runtime.json"
    metadata = json.loads(manifest_path.read_text())
    if "bounded-raster-v1" not in metadata["pack"].get("capabilities", []):
        raise ValueError("runtime lacks the bounded raster capability")
    fixtures_manifest = json.loads((fixtures / "manifest.json").read_text())
    if fixtures_manifest["width"] * fixtures_manifest["height"] != 32_000_000:
        raise ValueError("resource admission requires the exact 32 MP fixture boundary")
    if [row["mode"] for row in fixtures_manifest["images"]] != ["RGB", "RGBA", "P", "I;16"]:
        raise ValueError("resource admission requires all four source modes in fixed order")
    report = {
        "schema": 1,
        "runtime_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "worker_source_sha256": metadata["pack"]["worker_source_sha256"],
        "policy": "bounded-raster-v1",
        "budget_bytes": 768 << 20,
        "sample_ms": sample_ms,
        "harness_total_timeout_seconds": 120,
        "sequential": True,
        "model_inference": False,
        "measurements": [],
    }
    for fixture in fixtures_manifest["images"]:
        source = fixtures / fixture["path"]
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != fixture["sha256"]:
                raise ValueError("fixture bytes changed")
        staging = destination / source.stem
        staging.mkdir()
        shutil.copyfile(source, staging / "source.png")
        request = {
            "schema": 1,
            "task_id": "measure-image-prepare-" + source.stem,
            "attempt": 1,
            "config_hash": "0" * 64,
            "module": "image-prepare",
            "input": {
                "staging": str(staging),
                "source": {"path": "source.png", "sha256": fixture["sha256"]},
                "orientation_override": orientation,
                "policy": "bounded-raster-v1",
            },
        }
        (staging / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        started = time.monotonic()
        peak, max_members, samples, stop_reason = 0, 0, [], None
        with (
            (staging / "events.jsonl").open("wb") as stdout,
            (staging / "stderr.log").open("wb") as stderr,
        ):
            process = subprocess.Popen(
                [str(runtime / "python/bin/python3.12"), "-I", "-B", "-m", "tracefolio_worker"],
                stdin=subprocess.PIPE,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                env={**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
            )
            process.stdin.write(
                (json.dumps(request) + '\n{"schema":1,"ack":0}\n{"schema":1,"ack":1}\n').encode()
            )
            process.stdin.close()
            while True:
                rss, members = process_group_rss(process.pid)
                elapsed = time.monotonic() - started
                peak, max_members = max(peak, rss), max(max_members, len(members))
                samples.append({"seconds": elapsed, "rss_bytes": rss, "pids": members})
                pid, status, usage = os.wait4(process.pid, os.WNOHANG)
                if pid:
                    process.returncode = os.waitstatus_to_exitcode(status)
                    break
                if stop_reason is None and (rss > report["budget_bytes"] or elapsed > 120):
                    stop_reason = "rss_budget" if rss > report["budget_bytes"] else "total_timeout"
                    os.killpg(process.pid, signal.SIGKILL)
                time.sleep(sample_ms / 1000)
        row = {
            "mode": fixture["mode"],
            "source": fixture,
            "seconds": time.monotonic() - started,
            "returncode": process.returncode,
            "peak_process_group_rss_bytes": peak,
            "leader_maxrss_bytes": usage.ru_maxrss * 1024,
            "max_process_group_members": max_members,
            "stop_reason": stop_reason,
            "passed": False,
        }
        (staging / "rss-samples.json").write_text(json.dumps(samples, indent=2) + "\n")
        events = [json.loads(line) for line in (staging / "events.jsonl").read_text().splitlines()]
        row["event_types"] = [event["type"] for event in events]
        if process.returncode == 0 and row["event_types"] == ["ready", "artifact", "done"]:
            receipt = events[1]["payload"]["result"]
            prepared = staging / receipt["path"]
            with prepared.open("rb") as stream:
                prepared_sha = hashlib.file_digest(stream, "sha256").hexdigest()
            ratio = math.sqrt(16_000_000 / 32_000_000)
            expected = tuple(
                math.floor(fixtures_manifest[axis] * ratio) for axis in ("width", "height")
            )
            if orientation >= 5:
                expected = expected[::-1]
            with Image.open(prepared) as pixels:
                row["prepared_mode"], row["prepared_dimensions"] = pixels.mode, pixels.size
                image_valid = pixels.mode == "RGB" and pixels.size == expected
            with source.open("rb") as stream:
                row["source_unchanged"] = (
                    hashlib.file_digest(stream, "sha256").hexdigest() == fixture["sha256"]
                )
            row["receipt"] = receipt
            row["passed"] = (
                image_valid
                and receipt["source_sha256"] == fixture["sha256"]
                and receipt["sha256"] == prepared_sha
                and receipt["bytes"] == prepared.stat().st_size
                and receipt["orientation"] == orientation
                and row["source_unchanged"]
                and max(peak, row["leader_maxrss_bytes"]) <= report["budget_bytes"]
                and stop_reason is None
            )
        report["measurements"].append(row)
        report["passed"] = len(report["measurements"]) == 4 and all(
            result["passed"] for result in report["measurements"]
        )
        (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        if not row["passed"]:
            return False
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--orientation", type=int, choices=range(1, 9), default=6)
    parser.add_argument("--sample-ms", type=int, default=200)
    args = parser.parse_args()
    if args.sample_ms < 1:
        parser.error("sample interval must be positive")
    raise SystemExit(
        0
        if measure(
            args.runtime.resolve(),
            args.fixtures.resolve(),
            args.destination.resolve(),
            args.orientation,
            args.sample_ms,
        )
        else 1
    )
