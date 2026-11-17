"""A stand-in for workspace/blender_worker.py, so tests run without Blender.

    python fake_blender_worker.py <job.json> <out_dir>

It writes the same files as the real worker (.rgb, .ids, .depth, then .json last):
each present object becomes a rectangle where the plan puts it (wider when lying
on its side), distractors become unlabelled grey squares, and later things are
drawn over earlier ones, so objects can hide each other. Pixel counts, boxes and
visible shares are honest. The table colour follows the planned surface and the
brightness follows the key light, so lighting and texture change the pixels. A sample
with a generated table texture gets that swatch tiled behind everything.

Environment switches for tests:
    FAKE_WORKER_FAIL_AT=3     print an error and exit before sample 3
    FAKE_WORKER_DELAY=0.2     wait this long before each sample
"""

import json
import os
import sys
import time

from PIL import Image, ImageDraw

TABLES = {"dark_wood": (110, 70, 45), "light_wood": (200, 165, 120), "grey_laminate": (150, 150, 150),
          "white_laminate": (225, 225, 220), "granite": (95, 95, 100), "checked_cloth": (200, 60, 60)}


def main() -> None:
    if "--check" in sys.argv:
        print("WORKER_READY", flush=True)
        return
    job_path, out_dir = sys.argv[-2], sys.argv[-1]
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    w, h = job["width"], job["height"]
    fail_at = int(os.environ.get("FAKE_WORKER_FAIL_AT", -1))
    delay = float(os.environ.get("FAKE_WORKER_DELAY", 0))
    print("Fake Blender started", flush=True)

    for scene in job["scenes"]:
        if scene["index"] == fail_at:
            print("Error: the fake worker was told to fail here", flush=True)
            sys.exit(1)
        time.sleep(delay)
        light = min(1.5, 0.5 + 0.5 * scene["lights"]["key"]["power"])
        table = tuple(min(255, round(c * light)) for c in TABLES[scene["table"]])
        image = Image.new("RGB", (w, h), table)
        generated = (scene.get("textures") or {}).get("table")
        if generated:
            with Image.open(job["textures"]["table"][generated["slot"]]["path"]) as swatch:
                tile = swatch.convert("RGB").resize((128, 128)).point(lambda v: min(255, round(v * light)))
            for left in range(0, w, 128):
                for top in range(0, h, 128):
                    image.paste(tile, (left, top))
        ids = Image.new("L", (w, h), 0)
        draw, draw_ids = ImageDraw.Draw(image), ImageDraw.Draw(ids)

        rects = []
        for k, obj in enumerate(scene["objects"], start=1):
            if not obj["present"]:
                rects.append(None)
                continue
            side = 0.18 * min(w, h) * obj["scale"]
            width = side * (1.6 if obj["pose"] == "side" else 1.0)
            cx = w / 2 + obj["x"] / 0.38 * 0.4 * w
            cy = h / 2 + obj["y"] / 0.24 * 0.3 * h
            if obj["push_out"]:
                cx = w + width * obj["push_out"] - width / 2
            rect = [round(cx - width / 2), round(cy - side / 2), round(cx + width / 2), round(cy + side / 2)]
            rects.append(rect)
            colour = tuple(min(255, round(255 * c * light)) for c in obj["colour"])
            draw.rectangle([rect[0], rect[1], rect[2] - 1, rect[3] - 1], fill=colour, outline=(20, 20, 20))
            draw_ids.rectangle([rect[0], rect[1], rect[2] - 1, rect[3] - 1], fill=k)
        for d in scene["distractors"]:
            cx, cy, r = w / 2 + d["x"] / 0.38 * 0.4 * w, h / 2 + d["y"] / 0.24 * 0.3 * h, 0.05 * min(w, h)
            draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(90, 90, 90))
            draw_ids.rectangle([cx - r, cy - r, cx + r, cy + r], fill=0)  # unlabelled: hides objects, gets no box

        pixels = ids.tobytes()
        stats = []
        for k, rect in enumerate(rects, start=1):
            if rect is None:
                stats.append({"pixels": 0, "bbox": None, "visible": 0.0})
                continue
            seen = [(i % w, i // w) for i, v in enumerate(pixels) if v == k]
            full = (rect[2] - rect[0]) * (rect[3] - rect[1])
            if not seen:
                stats.append({"pixels": 0, "bbox": None, "visible": 0.0})
                continue
            xs, ys = [p[0] for p in seen], [p[1] for p in seen]
            stats.append({"pixels": len(seen), "bbox": [min(xs), min(ys), max(xs) + 1, max(ys) + 1],
                          "visible": round(min(1.0, len(seen) / full), 3)})

        stem = os.path.join(out_dir, f"sample_{scene['index']:04d}")
        with open(stem + ".rgb", "wb") as f:
            f.write(image.tobytes())
        with open(stem + ".ids", "wb") as f:
            f.write(pixels)
        with open(stem + ".depth", "wb") as f:
            f.write(b"\x00\x00\x80\x3f" * (w * h))  # 1.0 m everywhere, as float32
        with open(stem + ".json.tmp", "w", encoding="utf-8") as f:
            json.dump({"objects": stats, "seconds": delay}, f)
        os.replace(stem + ".json.tmp", stem + ".json")
        print(f"WORKER_SAMPLE {scene['index']}", flush=True)


main()
