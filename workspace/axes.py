"""The six edge-case axes: what the generator varies, and how strongly.

You set one slider per axis: its average strength, from 0% (Typical) to 100% (Extreme),
75% by default. Every image then draws, per axis, a strength within SPREAD of that average
(never past Typical or Extreme, so the average holds): at 75%, anywhere from halfway between
Typical and Extreme up to Extreme. Each parameter of the axis takes its value at that strength
(a range [low, high] blends both ends; a single value such as a chance in % blends the one number).
"""

import math
from dataclasses import dataclass

DEFAULT_AVERAGE = 75  # % from Typical (0) to Extreme (100)
SPREAD = 0.25  # each image's strength varies up to this much either side of the average


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    unit: str
    typical: object  # [low, high] for a range, or one number
    extreme: object
    whole: bool = False  # whole numbers only (counts)

    def at(self, strength: float):
        """The value at a strength (0 = Typical, 1 = Extreme)."""
        if isinstance(self.typical, list):
            return [self._blend(a, b, strength) for a, b in zip(self.typical, self.extreme)]
        return self._blend(self.typical, self.extreme, strength)

    def _blend(self, typical: float, extreme: float, strength: float):
        value = typical + strength * (extreme - typical)
        return math.floor(value + 0.5) if self.whole else round(value, 4)


@dataclass(frozen=True)
class Axis:
    key: str
    label: str
    hint: str
    params: tuple[Param, ...]


AXES: dict[str, Axis] = {a.key: a for a in (
    Axis("arrangement", "Arrangement and clutter", "How crowded the table is, objects touching, unlabelled distractors.", (
        Param("spread", "Table area used", "%", [60, 100], [35, 70]),
        Param("touching", "Two objects touching", "% of images", 20, 50),
        Param("distractors", "Unlabelled distractors", "objects", [0, 2], [2, 5], whole=True),
    )),
    Axis("occlusion", "Occlusion", "Objects hiding each other, and objects cut off by the frame.", (
        Param("behind", "One object placed behind another", "% of images", 30, 60),
        Param("overlap", "How much it is hidden", "%", [30, 80], [60, 100]),
        Param("cut_off", "One object slid partly out of frame", "% of images", 10, 25),
        Param("cut_amount", "How much is out of frame", "%", [20, 50], [40, 70]),
    )),
    Axis("orientation", "Orientation and viewpoint", "Objects on their side or upside down, unusual camera angles and distances.", (
        Param("side", "Objects on their side", "% of objects", 15, 35),
        Param("upside_down", "Objects upside down", "% of objects", 5, 15),
        Param("elevation", "Camera height angle", "°", [20, 75], [10, 85]),
        Param("azimuth", "Camera angle around the table", "°", [-60, 60], [-100, 100]),
        Param("distance", "Camera distance", "m", [0.8, 1.15], [0.6, 1.4]),
    )),
    Axis("texture", "Texture and material", "Gloss, stripes and dots, table surfaces, and how many images get generated textures.", (
        Param("gloss", "Gloss change", "", [-0.2, 0.2], [-0.4, 0.4]),
        Param("pattern", "Objects with stripes or dots", "% of objects", 20, 50),
        Param("surfaces", "Built-in table surfaces in use", "of 6", 3, 6, whole=True),
        Param("generated", "Generated textures", "% of images", 50, 80),
    )),
    Axis("lighting", "Lighting", "Brightness, light colour, shadow hardness, backlight and dim rooms.", (
        Param("power", "Key light brightness", "×", [0.4, 1.8], [0.15, 3.0]),
        Param("kelvin", "Light colour", "K", [2700, 6500], [2000, 9000]),
        Param("hardness", "Shadow hardness", "0 soft – 1 hard", [0.1, 0.9], [0, 1]),
        Param("backlit", "Backlit", "% of images", 15, 35),
        Param("dim", "Dim room", "% of images", 10, 25),
    )),
    Axis("sensor", "Sensor noise", "Grain, exposure and white-balance errors, motion blur, defocus, JPEG compression.", (
        Param("grain", "Grain", "%", [0.5, 3.0], [2, 8]),
        Param("exposure", "Exposure error", "stops", [-1, 1], [-2, 2]),
        Param("white_balance", "White-balance shift", "%", [-10, 10], [-25, 25]),
        Param("motion_chance", "Motion blur", "% of images", 30, 60),
        Param("motion_px", "Motion blur length", "px", [1, 8], [4, 20]),
        Param("defocus_chance", "Defocus", "% of images", 30, 50),
        Param("defocus_px", "Defocus radius", "px", [0.5, 3], [2, 6]),
        Param("jpeg_chance", "JPEG compression", "% of images", 50, 80),
        Param("jpeg_quality", "JPEG quality", "", [60, 95], [15, 60], whole=True),
    )),
)}


def strength_range(average: float) -> tuple[float, float]:
    """Where one image's strength (0-1) is drawn from, for an average in % (0 Typical - 100 Extreme)."""
    centre = average / 100
    spread = min(SPREAD, centre, 1 - centre)
    return round(centre - spread, 4), round(centre + spread, 4)


def values_at(axis: str, strength: float) -> dict:
    """Every parameter of an axis at one strength."""
    return {p.key: p.at(strength) for p in AXES[axis].params}


def extreme(axis: str, param: str):
    """A parameter's Extreme value: the most the generator ever needs room for (e.g. distractor slots)."""
    return next(p for p in AXES[axis].params if p.key == param).extreme
