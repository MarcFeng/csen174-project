"""A stand-in for workspace/diffusion_worker.py, so tests run without the diffusion model.

    python fake_diffusion_worker.py <job.json> <blender_out_dir> <out_dir>
    python fake_diffusion_worker.py --textures <job.json> <out_dir>

Textures: each swatch is a sum of a few waves with whole numbers of periods across it,
so it tiles without a seam, like the real worker's. Its strength follows the seed.

Like the real worker, it waits for each planned sample's Blender files and writes
<out_dir>/sample_0007.png atomically. Instead of repainting, it warms the colours
a little (in proportion to the strength), so the image changes but every outline stays.

Environment switches for tests:
    FAKE_TEXTURES_FAIL=1        print an error and exit before making any texture
    FAKE_DIFFUSION_DRIFT=1      also shift the picture 25 px right, as if objects had moved (label drift)
    FAKE_DIFFUSION_FAIL_AT=3    print an error and exit before repainting sample 3
"""

import json
import os
import random
import sys
import time

import numpy as np
from PIL import Image, ImageChops


def textures(job_path: str, out_dir: str) -> None:
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    print("TEXTURES_LOADED fake 0.0s", flush=True)
    if os.environ.get("FAKE_TEXTURES_FAIL") == "1":
        print("RuntimeError: the fake texture worker was told to fail", flush=True)
        sys.exit(1)
    size = job["size"]
    for item in job["items"]:
        target = os.path.join(out_dir, item["id"])
        swatch(size, item["seed"], item["prompt"]).save(target + ".tmp.png")
        os.replace(target + ".tmp.png", target + ".png")
        with open(target + ".tmp.json", "w", encoding="utf-8") as f:
            json.dump({"seed": item["seed"], "seconds": 0.01}, f)
        os.replace(target + ".tmp.json", target + ".json")
        print(f"TEXTURE_DONE {item['id']}", flush=True)


def swatch(size: int, seed: int, prompt: str) -> Image.Image:
    rng = random.Random(seed)
    tint = random.Random(prompt).random()
    x, y = np.meshgrid(np.arange(size) / size, np.arange(size) / size)
    wave = sum(np.sin(2 * np.pi * (rng.randint(1, 12) * x + rng.randint(1, 12) * y) + rng.uniform(0, 6)) for _ in range(3))
    level = 128 + rng.uniform(5, 40) * wave / 3
    rgb = np.stack([level * (0.7 + 0.6 * tint), level, level * (1.3 - 0.6 * tint)], axis=-1)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def main() -> None:
    if "--textures" in sys.argv:
        textures(sys.argv[-2], sys.argv[-1])
        return
    job_path, blender_dir, out_dir = sys.argv[-3], sys.argv[-2], sys.argv[-1]
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    drift = os.environ.get("FAKE_DIFFUSION_DRIFT") == "1"
    fail_at = int(os.environ.get("FAKE_DIFFUSION_FAIL_AT", -1))
    print("DIFFUSION_LOADED fake 0.0s", flush=True)
    for item in job["items"]:
        if item["index"] == fail_at:
            print("RuntimeError: the fake diffusion worker was told to fail here", flush=True)
            sys.exit(1)
        stem = os.path.join(blender_dir, f"sample_{item['index']:04d}")
        while not os.path.exists(stem + ".json"):
            time.sleep(0.02)
        with open(stem + ".rgb", "rb") as f:
            image = Image.frombytes("RGB", (job["width"], job["height"]), f.read())
        red, green, blue = image.split()
        lift = round(30 * item["strength"])
        image = Image.merge("RGB", (red.point(lambda v: min(255, v + lift)), green, blue.point(lambda v: max(0, v - lift))))
        if drift:
            image = ImageChops.offset(image, 25, 0)
        target = os.path.join(out_dir, f"sample_{item['index']:04d}.png")
        image.save(target + ".tmp.png")
        os.replace(target + ".tmp.png", target)
        print(f"DIFFUSION_SAMPLE {item['index']}", flush=True)


main()
