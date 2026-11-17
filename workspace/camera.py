"""The simulated camera (sensor effects), and the drift check for the realism pass.

apply_sensor() turns a clean render into what a real camera might deliver, in the
order light goes through one: exposure and white balance, then optics (defocus,
motion blur), then the sensor (grain), then the camera's JPEG compression. None
of it moves anything, so boxes stay exact.

outline_kept() measures label drift after the realism pass: how much of each object's
outline is still an edge in the repainted image. Below DRIFT_HINT the review page says
the object may have moved away from its box.
"""

import io

import numpy as np
from PIL import Image, ImageFilter

DRIFT_HINT = 60.0  # outline kept % below which an image gets the "may have moved" hint (caught 36 of 45 drifted objects)
EDGE = 18  # colour gradient (0-255 per pixel, largest of R, G, B) that counts as an edge
EDGE_REACH = 2  # an outline pixel is "kept" if an edge lies within this many pixels
MIN_OUTLINE_SHOWN = 40, 15  # pixels and % of the outline that must be an edge in the render, or there's no reading


def apply_sensor(image: Image.Image, sensor: dict) -> Image.Image:
    """Apply a planned set of sensor effects (scene._sensor). All zeros and quality 100 return the image unchanged."""
    effects = (sensor["exposure"], sensor["white_balance"], sensor["defocus"], sensor["motion_blur"], sensor["grain"])
    if not any(effects) and sensor["jpeg_quality"] >= 100:
        return image
    rng = np.random.default_rng(sensor["seed"])
    light = _to_linear(np.asarray(image.convert("RGB"), dtype=np.float32) / 255)

    light *= 2.0 ** sensor["exposure"]
    shift = sensor["white_balance"] / 100  # + is warmer (more red, less blue), - is cooler
    light *= np.array([1 + shift, 1.0, 1 - shift], dtype=np.float32)
    if sensor["defocus"] > 0:
        light = _gaussian_blur(light, sensor["defocus"])
    if sensor["motion_blur"] > 0:
        light = _motion_blur(light, sensor["motion_blur"], sensor["motion_angle"])
    if sensor["grain"] > 0:
        # Shot noise grows with the light a pixel gets, read noise doesn't: sigma^2 = g^2 (0.7 x / 0.18 + 0.3),
        # so `grain` is the noise level (in % of full scale) at mid-grey.
        sigma = sensor["grain"] / 100 * np.sqrt(0.7 * np.clip(light, 0, None) / 0.18 + 0.3)
        light = light + sigma * rng.standard_normal(light.shape).astype(np.float32)

    result = Image.fromarray(np.round(255 * _to_srgb(np.clip(light, 0, 1))).astype(np.uint8))
    if sensor["jpeg_quality"] < 100:
        buffer = io.BytesIO()
        result.save(buffer, format="JPEG", quality=int(sensor["jpeg_quality"]))
        result = Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")
    return result


def outline_kept(original: Image.Image, repainted: Image.Image, mask: Image.Image, count: int) -> list[float | None]:
    """For each object k = 1..count in the mask: of the outline pixels that are an edge in the original render,
    the share (in %) that is still an edge, within EDGE_REACH pixels, in the repainted image.

    A repainted object that kept its shape scores near 100; one that grew, shrank, vanished or turned into
    something else scores low. None when the original shows too little of the outline as an edge to judge
    (say, a yellow box on light wood): measured on the first test run, such objects gave readings as low as
    16% with no visible change.
    """
    ids = np.asarray(mask)
    edges_before, edges_after = _edges(original), _edges(repainted)
    near_before, near_after = _dilate(edges_before), _dilate(edges_after)
    kept = []
    for k in range(1, count + 1):
        shape = Image.fromarray(((ids == k) * 255).astype(np.uint8))
        outline = np.asarray(shape.filter(ImageFilter.MaxFilter(3))) != np.asarray(shape.filter(ImageFilter.MinFilter(3)))
        shown = outline & near_before
        enough = shown.sum() >= MIN_OUTLINE_SHOWN[0] and 100 * shown.sum() >= MIN_OUTLINE_SHOWN[1] * outline.sum()
        kept.append(round(100 * float((shown & near_after).sum()) / float(shown.sum()), 1) if enough else None)
    return kept


def _edges(image: Image.Image) -> np.ndarray:
    """Pixels where colour changes sharply. Per channel, so a blue bowl on a brown table of equal brightness still counts."""
    rgb = np.asarray(image.convert("RGB").filter(ImageFilter.GaussianBlur(1)), dtype=np.float32)
    gx = np.zeros_like(rgb)
    gy = np.zeros_like(rgb)
    gx[:, 1:-1] = (rgb[:, 2:] - rgb[:, :-2]) / 2
    gy[1:-1, :] = (rgb[2:, :] - rgb[:-2, :]) / 2
    return np.hypot(gx, gy).max(axis=2) >= EDGE


def _dilate(edges: np.ndarray) -> np.ndarray:
    image = Image.fromarray((edges * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(2 * EDGE_REACH + 1))
    return np.asarray(image) > 0


def _gaussian_blur(light: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, int(round(3 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-(offsets**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    for axis in (0, 1):
        light = _shift_sum(light, [(int(o) if axis == 0 else 0, int(o) if axis == 1 else 0) for o in offsets], kernel)
    return light


def _motion_blur(light: np.ndarray, length: float, angle: float) -> np.ndarray:
    """Average of copies shifted along a line `length` pixels long at `angle` degrees (a straight camera shake)."""
    steps = max(2, int(np.ceil(length)) + 1)
    t = np.linspace(-length / 2, length / 2, steps)
    a = np.radians(angle)
    shifts = [(int(round(v * np.sin(a))), int(round(v * np.cos(a)))) for v in t]
    return _shift_sum(light, shifts, np.full(steps, 1 / steps))


def _shift_sum(light: np.ndarray, shifts: list[tuple[int, int]], weights) -> np.ndarray:
    """sum(weight * image shifted by (dy, dx)), repeating the edge pixels instead of wrapping around."""
    pad = max(max(abs(dy), abs(dx)) for dy, dx in shifts)
    padded = np.pad(light, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    h, w = light.shape[:2]
    out = np.zeros_like(light)
    for (dy, dx), weight in zip(shifts, weights):
        out += weight * padded[pad + dy: pad + dy + h, pad + dx: pad + dx + w]
    return out


def _to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _to_srgb(linear: np.ndarray) -> np.ndarray:
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
