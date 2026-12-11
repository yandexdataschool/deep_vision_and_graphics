"""Verify the supplied dataset before training."""

import hashlib
import json
from pathlib import Path
from scene import INPUTS, cameras
from train import IMAGE


def check_inputs(root=INPUTS, image=IMAGE):
    assert (
        hashlib.sha256(Path(image).read_bytes()).hexdigest()
        == "2e81e87c7a863c748010f7ebb0291af5a51096c3079d29e1c1aa7941b2f01f4f"
    )
    train = cameras(root, 768)
    held = cameras(root, 768, True)
    names = {n for _, n, _, _ in train}
    other = {n for _, n, _, _ in held}
    assert names.isdisjoint(other) and (len(train), len(held)) == (63, 9)
    manifest = json.loads((root / "train/manifest.json").read_text())[
        "records"
    ]
    assert [(r["id"], r["name"]) for r in manifest] == [
        (i, n) for i, n, _, _ in train
    ]
    for k in ("premul", "alpha"):
        assert {p.name for p in (root / "train" / k).glob("*.png")} == names
    assert {p.name for p in (root / "eval/rgb").glob("*.png")} == other
    assert {p.name for p in (root / "eval/mask").glob("*.png")} == {
        f"{i:03}.png" for i, *_ in held
    }
    for line in (root / "SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ", 1)
        assert hashlib.sha256((root / f).read_bytes()).hexdigest() == h, f
    print(
        "Input image, training cutouts, calibration, checkpoint and separate holdouts verified."
    )
