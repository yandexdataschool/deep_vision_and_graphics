"""Lightweight notebook feedback; not needed by the CLI or grader."""

import threading
from contextlib import contextmanager
from time import monotonic

import torch.nn.functional as F
from IPython.display import display
from PIL import Image, ImageDraw
from tqdm.auto import tqdm

from train import IMAGE, SMALL, run
from visualize import strip


def train_baseline(out, *, steps, seed):
    """Fit the practical-session control and return its folder and metrics."""
    return out, run_with_progress(
        "2d", "fixed-small", out, steps=steps, seed=seed
    )


def display_baseline(out):
    display(
        strip(
            [
                ("Target", IMAGE),
                (f"Fixed: {SMALL}", out / "fit.png"),
                ("Absolute RGB error x4", out / "error-x4.png"),
            ],
            (300, 225),
        )
    )


@contextmanager
def first_render_status():
    """The CUDA extension can take minutes to build before step 1 exists."""
    start = monotonic()
    finished = threading.Event()
    print("Starting first GPU render (may compile gsplat)…", flush=True)

    def heartbeat():
        while not finished.wait(30):
            elapsed = int(monotonic() - start)
            print(
                f"Still waiting for the first render ({elapsed} s)…",
                flush=True,
            )

    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        yield
    finally:
        finished.set()
        worker.join()


def preview_strip(frames, step):
    """Transfer only small RGB/alpha thumbnails from the GPU."""
    tiles = []
    for label, frame in frames:
        height, width = frame.shape[:2]
        size = (max(1, round(224 * height / width)), 224)
        channels_first = frame.detach().permute(2, 0, 1).unsqueeze(0)
        thumb = F.interpolate(channels_first, size=size, mode="area")[0]
        pixels = thumb.expand(3, -1, -1).permute(1, 2, 0).clamp(0, 1)
        image = Image.fromarray((pixels * 255).byte().cpu().numpy())
        tiles.append((label, image))

    strip = Image.new("RGB", (224 * len(tiles), tiles[0][1].height + 22))
    draw = ImageDraw.Draw(strip)
    for index, (label, image) in enumerate(tiles):
        x = index * 224
        draw.text((x + 3, 3), f"{step:,}: {label}", fill="white")
        strip.paste(image, (x, 22))
    return strip


def run_with_progress(
    domain, arm, out, impl=None, *, steps, seed, cap_3d=65_536
):
    """Report training loss/count and retain three small visual milestones."""
    print(
        f"Preparing {domain} {arm}: loading inputs and warming up…", flush=True
    )
    with tqdm(total=steps, desc=f"{domain} {arm}", unit="step") as bar:

        def report(step, loss, count, frames):
            bar.set_postfix(
                loss=f"{loss:.4f}", splats=f"{count:,}", refresh=False
            )
            bar.update(step - bar.n)
            if frames is not None:
                display(preview_strip(frames, step))

        return run(
            domain,
            arm,
            out,
            impl,
            steps=steps,
            seed=seed,
            progress=report,
            cap_3d=cap_3d,
        )
