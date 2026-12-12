"""Run successful and failed sequence exports through the desktop application loop."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    scenes = root / "scenes"
    scenes.mkdir()
    for index, preset in ((1, "demo"), (0, "studio")):
        (scenes / f"{index}.json").write_text(json.dumps({"schema_version": 1, "preset": preset}))
    args = [sys.argv[1], "--quit-after-render", "--sequence", str(scenes),
            "--samples", "1", "--width", "16", "--output", str(root / "frame.png")]
    # A failed first export must stop here instead of skipping to frame two.
    first = root / "frame-000000.png"
    first.mkdir()
    failed = subprocess.run(args, capture_output=True, text=True, timeout=10)
    assert failed.returncode != 0 and "Could not write PNG" in failed.stderr
    assert not (root / "frame-000001.png").exists()

    first.rmdir()
    subprocess.run(args, check=True, capture_output=True, timeout=10)
    for index, preset in enumerate(("studio", "demo")):
        stem = root / f"frame-{index:06d}"
        assert stem.with_suffix(".png").read_bytes().startswith(b"\x89PNG")
        report = json.loads(stem.with_suffix(".json").read_text())
        assert (report["scene"], report["samples"], report["seed"]) == (preset, 1, 42 + index)
