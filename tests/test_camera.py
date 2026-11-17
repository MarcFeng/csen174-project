"""The simulated camera (sensor effects) and the drift check for the realism pass."""

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from workspace.camera import apply_sensor, outline_kept

CLEAN = {"grain": 0.0, "exposure": 0.0, "white_balance": 0.0, "motion_blur": 0.0, "motion_angle": 0.0,
         "defocus": 0.0, "jpeg_quality": 100, "seed": 1}


def scene() -> tuple[Image.Image, Image.Image]:
    image = Image.new("RGB", (160, 120), (120, 110, 100))
    mask = Image.new("L", (160, 120), 0)
    ImageDraw.Draw(image).rectangle([40, 30, 89, 79], fill=(30, 60, 200))
    ImageDraw.Draw(mask).rectangle([40, 30, 89, 79], fill=1)
    return image, mask


def test_no_effects_leave_the_image_alone():
    image, _ = scene()
    assert apply_sensor(image, CLEAN) is image


def test_each_effect_changes_the_image_reproducibly():
    image, _ = scene()
    for key, value in (("grain", 3.0), ("exposure", 1.0), ("white_balance", 20.0), ("motion_blur", 6.0), ("defocus", 2.0), ("jpeg_quality", 20)):
        effect = {**CLEAN, key: value}
        out = apply_sensor(image, effect)
        assert out.size == image.size and ImageChops.difference(out, image).getbbox() is not None, key
        assert out.tobytes() == apply_sensor(image, effect).tobytes(), key  # same seed, same noise


def test_exposure_and_white_balance_go_the_right_way():
    image, _ = scene()
    brighter = apply_sensor(image, {**CLEAN, "exposure": 1.0})
    assert np.asarray(brighter, dtype=float).mean() > np.asarray(image, dtype=float).mean()
    r, _, b = np.asarray(apply_sensor(image, {**CLEAN, "white_balance": 20.0}), dtype=float).mean(axis=(0, 1))
    r0, _, b0 = np.asarray(image, dtype=float).mean(axis=(0, 1))
    assert r > r0 and b < b0  # warmer


def test_outline_kept_tells_a_repaint_from_a_moved_object():
    image, mask = scene()
    assert outline_kept(image, image, mask, 1) == [100.0]
    recoloured = Image.merge("RGB", [band.point(lambda v: min(255, v + 25)) for band in image.split()])
    assert outline_kept(image, recoloured, mask, 1)[0] > 95  # new colours, same shape
    moved = ImageChops.offset(image, 20, 0)
    assert outline_kept(image, moved, mask, 1)[0] < 60  # the object isn't where its label says


def test_outline_kept_has_no_reading_for_an_outline_the_render_barely_shows():
    image = Image.new("RGB", (160, 120), (120, 110, 100))
    mask = Image.new("L", (160, 120), 0)
    ImageDraw.Draw(image).rectangle([40, 30, 89, 79], fill=(124, 113, 103))  # almost the table's colour
    ImageDraw.Draw(mask).rectangle([40, 30, 89, 79], fill=1)
    assert outline_kept(image, ImageChops.offset(image, 20, 0), mask, 1) == [None]
