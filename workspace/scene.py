"""Scene planning, in plain Python (no Blender, no diffusion model needed).

For every image this decides everything at random: how many objects and of which types,
their colours, where they stand and how they lie, the table surface, the camera, the
lights, the unlabelled distractors, the sensor effects, whether the surfaces get
generated textures (and which), and whether (and how strongly) the realism pass repaints
the image. Each of the six edge-case axes first draws its own strength for the image,
around the average you set on its slider (see axes.py). Blender, the diffusion worker and the camera model only carry out the
plan, so the same config and seed always give the same images, and all of this is
tested without them.

Blender builds a pool of objects once per run (max_objects of each type) and every
image shows the ones it chose. Each part of the plan draws from its own random stream.

Units are metres and degrees. The table top is the plane z = 0, centred on the
origin. Azimuth 0 means "seen from the front", i.e. from the -y side.
"""

import math
import random
from dataclasses import dataclass

from workspace.axes import AXES, extreme, strength_range, values_at
from workspace.models import RunConfig
from workspace.textures import COUNTS, article, finish_material, slot_themes


@dataclass(frozen=True)
class Model:
    label: str
    size: tuple[float, ...]  # round models: (radius, height); boxy models: (width, depth, height)
    material: str  # ceramic, cardboard, plastic or metal
    can_lie: bool = True  # can rest on its side (bowls and plates can't)
    handle: bool = False  # a mug's handle sticks out

    def footprint(self, pose: str = "upright") -> float:
        """Radius of the circle the object needs on the table."""
        if len(self.size) == 3:
            w, d, h = self.size
            return math.hypot(w, h) / 2 if pose == "side" else math.hypot(w, d) / 2
        r, h = self.size
        handle = 0.018 if self.handle else 0.0
        return math.hypot(2 * r + handle, h) / 2 if pose == "side" else r + handle


MODELS = {  # the object types, and so the class labels
    "mug": Model("Mug", (0.040, 0.095), "ceramic", handle=True),
    "bowl": Model("Bowl", (0.075, 0.065), "ceramic", can_lie=False),
    "box": Model("Box", (0.12, 0.08, 0.07), "cardboard"),
    "bottle": Model("Bottle", (0.035, 0.24), "plastic"),
    "can": Model("Can", (0.033, 0.122), "metal"),
    "plate": Model("Plate", (0.12, 0.022), "ceramic", can_lie=False),
}
CLASSES = list(MODELS)

# Unlabelled clutter: they appear in the image but get no box (and hide labelled objects like anything else).
DISTRACTORS = {
    "ball": {"size": [0.035], "footprint": 0.035},  # a fruit-sized ball
    "pouch": {"size": [0.09, 0.06, 0.025], "footprint": 0.054},  # a flat soft box
    "tube": {"size": [0.013, 0.13], "footprint": 0.066},  # a marker lying down
}
DISTRACTOR_TYPES = tuple(DISTRACTORS)
DISTRACTOR_COLOURS = [(0.86, 0.45, 0.15), (0.55, 0.74, 0.25), (0.2, 0.2, 0.22), (0.9, 0.85, 0.7), (0.35, 0.45, 0.7), (0.7, 0.2, 0.25)]
COLOUR_NAMES = {  # for the realism prompt ("a red mug") and the review page: the nearest of these names a random colour
    "red": (214, 64, 69), "blue": (52, 120, 198), "green": (68, 160, 96), "yellow": (241, 196, 46),
    "orange": (240, 140, 40), "purple": (142, 84, 189), "pink": (230, 120, 170), "brown": (120, 80, 50),
    "white": (240, 240, 236), "black": (45, 45, 50), "grey": (140, 140, 145),
}

TABLE_SURFACES = {  # key: (label, how the diffusion prompt describes it)
    "dark_wood": ("Dark wood", "a dark wooden table"),
    "light_wood": ("Light wood", "a light wooden table"),
    "grey_laminate": ("Grey laminate", "a grey laminate table"),
    "white_laminate": ("White laminate", "a white table"),
    "granite": ("Granite", "a granite countertop"),
    "checked_cloth": ("Checked cloth", "a table with a checked tablecloth"),
}

# The realism pass: Stable Diffusion repaints this share of the images, guided by the render's depth.
DIFFUSION_SHARE = 50  # % of images
DIFFUSION_STRENGTH = (0.3, 0.6)
STYLE_PROMPTS = [  # each becomes "a photo of <objects> on <table>, <style prompt>"
    "in a kitchen, soft morning light",
    "in an office, overhead fluorescent light",
    "in a workshop, warm lamp light",
    "in a laboratory, bright even light",
    "in a dining room, evening light",
]
NEGATIVE_PROMPT = "cartoon, illustration, painting, 3d render, cgi, extra objects, duplicate objects, deformed, text, watermark"

# Blender and the realism pass run at one quality (Phase 3's "Standard").
SAMPLES_PER_PIXEL = 64  # Cycles samples per pixel (then denoised)
DIFFUSION_STEPS = 5  # LCM steps actually run (scaled up by 1 / strength for image-to-image)
BLENDER_SECONDS = 3.0  # measured per 640x480 image on an M1 Pro (see README)
DIFFUSION_SECONDS = 7.4  # measured per 640x480 image while Blender renders too
STARTUP_SECONDS = 6  # starting Blender and building the scene, once per run
DIFFUSION_STARTUP_SECONDS = 25  # loading the diffusion model, once per run (in parallel with Blender's start)
# Blender and diffusion share the GPU: while Blender renders, diffusion runs about 2.3x slower.
GPU_SHARING = 2.3

TABLE_HALF_X, TABLE_HALF_Y = 0.38, 0.24  # objects stand inside this area around the table centre
GAP = 0.01  # minimum space between two objects' footprints
TOUCH_GAP = 0.003  # "touching" objects are this far apart (a hair's breadth, so meshes never intersect)


@dataclass
class Draw:
    """What one image draws from: each axis's parameter values at the image's strength."""

    values: dict

    def value(self, axis: str, param: str):
        return self.values[axis][param]


def object_pool(config: RunConfig) -> list[str]:
    """The objects Blender builds once per run: max_objects of every type, so any image's choice fits."""
    return [model for model in CLASSES for _ in range(config.max_objects)]


def estimate_seconds(config: RunConfig) -> float:
    """Roughly how long a run takes. Blender and the realism pass run side by side on the same GPU: while
    Blender renders, diffusion runs GPU_SHARING times slower; once Blender is done, it runs at full speed."""
    scale = (config.image_width * config.image_height) / (640 * 480)
    blender = STARTUP_SECONDS + BLENDER_SECONDS * scale * config.samples
    each = DIFFUSION_SECONDS * min(scale, 1.9)
    work = each * config.samples * DIFFUSION_SHARE / 100  # diffusion time at full speed
    done_alongside = max(0.0, blender - DIFFUSION_STARTUP_SECONDS) / GPU_SHARING
    return blender + max(work - done_alongside, each)  # at least the last image


def build_job(config: RunConfig) -> dict:
    """Everything the Blender worker needs, as plain JSON-ready data. The generated textures' files
    (job["textures"]) are added by the Generator once its texture stage has made them."""
    pool = object_pool(config)
    slots = extreme("arrangement", "distractors")[1]
    return {
        "width": config.image_width,
        "height": config.image_height,
        "samples_per_pixel": SAMPLES_PER_PIXEL,
        "models": {key: {"size": list(model.size), "material": model.material} for key, model in MODELS.items()},
        "objects": pool,
        "distractors": [{"type": DISTRACTOR_TYPES[i % len(DISTRACTOR_TYPES)], "size": DISTRACTORS[DISTRACTOR_TYPES[i % len(DISTRACTOR_TYPES)]]["size"]}
                        for i in range(slots)],
        "scenes": [plan_scene(config, index) for index in range(config.samples)],
        "textures": {},
    }


def plan_scene(config: RunConfig, index: int) -> dict:
    def stream(name: str) -> random.Random:
        return random.Random(f"{config.seed}-{index}-{name}")

    pool = object_pool(config)
    strength_stream = stream("strength")
    strengths = {axis: _r(strength_stream.uniform(*strength_range(config.edge_cases[axis]))) for axis in AXES}
    draw = Draw({axis: values_at(axis, s) for axis, s in strengths.items()})

    present, colours = _choose_objects(stream("objects"), config, pool)
    camera = _camera(stream("camera"), draw)
    lights = _lights(stream("lighting"), draw, camera)
    poses = _poses(stream("orientation"), draw, pool)
    arrangement = stream("arrangement")
    footprints = [MODELS[model].footprint(pose) for model, pose in zip(pool, poses)]
    spots, turns, touching = _place(arrangement, draw, present, footprints)
    occlusion = stream("occlusion")
    behind = _behind(occlusion, draw, camera, present, spots, footprints)
    distractors = _distractors(arrangement, draw, present, spots, footprints)
    looks, table = _looks(stream("texture"), draw, colours, len(pool))
    generated = _generated(stream("textures"), draw, pool)

    objects = []
    for i, model in enumerate(pool):
        x, y = spots[i]
        objects.append({
            "model": model, "present": present[i], "x": _r(x), "y": _r(y), "turn": _r(turns[i]),
            "pose": poses[i], "scale": 1.0, "push_out": 0.0, **looks[i],
        })
    pushed = None
    if occlusion.random() * 100 < draw.value("occlusion", "cut_off"):
        # Not the object just placed behind another: sliding it to the edge would undo that.
        pushed = occlusion.choice([i for i, p in enumerate(present) if p and (behind is None or i != behind[1])] or [behind[1]])
        objects[pushed]["push_out"] = _r(occlusion.uniform(*draw.value("occlusion", "cut_amount")) / 100)

    sensor = _sensor(stream("sensor"), draw)
    names = {i: f"{colour_name(colours[i])} {pool[i]}" for i in colours}
    table_theme = slot_themes("table")[generated["table"]["slot"]] if generated else None
    diffusion = _diffusion(stream("diffusion"), [names[i] for i in sorted(names)], table, table_theme)

    shown = sorted(names)
    params = {  # how this image was generated: kept with your accept/reject decision, to learn from later
        **{f"strength.{axis}": s for axis, s in strengths.items()},
        "objects": len(shown),
        "distractors": len(distractors),
        "tilted": sum(1 for i in shown if poses[i] != "upright"),
        "camera_elevation": camera["elevation"],
        "camera_azimuth": camera["azimuth"],
        "camera_distance": camera["distance"],
        "gloss_change": max((abs(objects[i]["gloss_change"]) for i in shown), default=0.0),
        "patterned": sum(1 for i in shown if objects[i]["pattern"]),
        "generated_textures": generated is not None,
        "diffusion_strength": diffusion["strength"] if diffusion else 0.0,
        "kelvin": lights["kelvin"],
        "key_power": lights["key"]["power"],
        "backlit": lights["backlit"],
        "dim": lights["dim"],
        **{key: sensor[key] for key in ("grain", "exposure", "white_balance", "motion_blur", "defocus", "jpeg_quality")},
    }
    gap = _closest_gap([spots[i] for i in shown] + [(d["x"], d["y"]) for d in distractors],
                       [footprints[i] for i in shown] + [DISTRACTORS[d["type"]]["footprint"] for d in distractors])
    if gap is not None:
        params["closest_gap_cm"] = round(100 * gap, 1)

    return {
        "index": index,
        "seed": stream("render").randrange(2**31),  # Cycles noise pattern
        "camera": camera,
        "lights": lights,
        "table": table,
        "textures": generated,
        "objects": objects,
        "distractors": distractors,
        "sensor": sensor,
        "diffusion": diffusion,
        "params": params,
        "info": {
            "objects": [names[i] for i in shown],
            "table": f"Generated: {table_theme}" if table_theme else TABLE_SURFACES[table][0],
        },
    }


# ---------- objects: how many, which types, which colours ----------


def _choose_objects(rng: random.Random, config: RunConfig, pool: list[str]) -> tuple[list[bool], dict[int, list[float]]]:
    """min_objects to max_objects objects, each of a random type (the same type may come twice) and a random colour.
    Returns which pool objects are present, and each present one's colour (0-1 sRGB)."""
    present = [False] * len(pool)
    colours = {}
    used = {model: 0 for model in CLASSES}
    for _ in range(rng.randint(config.min_objects, config.max_objects)):
        model = rng.choice(CLASSES)
        slot = CLASSES.index(model) * config.max_objects + used[model]
        used[model] += 1
        present[slot] = True
        colours[slot] = [_r(rng.random()) for _ in range(3)]
    return present, colours


def colour_name(rgb: list[float]) -> str:
    """The nearest everyday colour name for a 0-1 sRGB colour."""
    return min(COLOUR_NAMES, key=lambda name: sum((255 * c - n) ** 2 for c, n in zip(rgb, COLOUR_NAMES[name])))


def _looks(rng: random.Random, draw: Draw, colours: dict, count: int) -> tuple[list[dict], str]:
    """Each pool object's colour (absent ones grey), gloss and pattern, and the built-in table surface."""
    looks = []
    for i in range(count):
        colour = colours.get(i, [0.5, 0.5, 0.5])
        gloss = rng.uniform(*draw.value("texture", "gloss"))
        pattern = rng.choice(("stripes", "dots")) if rng.random() * 100 < draw.value("texture", "pattern") else None
        light = 0.2126 * colour[0] + 0.7152 * colour[1] + 0.0722 * colour[2]
        looks.append({
            "colour": colour, "gloss_change": _r(gloss), "pattern": pattern,
            "pattern_colour": ([0.08, 0.08, 0.09] if light > 0.5 else [0.95, 0.95, 0.93]) if pattern else None,
        })
    surfaces = list(TABLE_SURFACES)[: int(draw.value("texture", "surfaces"))]
    return looks, rng.choice(surfaces)


# ---------- camera and lights ----------


def _camera(rng: random.Random, draw: Draw) -> dict:
    return {
        "azimuth": _r(rng.uniform(*draw.value("orientation", "azimuth"))),
        "elevation": _r(rng.uniform(*draw.value("orientation", "elevation"))),
        "distance": _r(rng.uniform(*draw.value("orientation", "distance"))),
        "target": [_r(rng.uniform(-0.05, 0.05)), _r(rng.uniform(-0.04, 0.04)), 0.05],
        "fov": 50.0,
    }


def camera_xy(camera: dict) -> tuple[float, float]:
    """Where the camera stands, seen from above."""
    az, el = math.radians(camera["azimuth"]), math.radians(camera["elevation"])
    reach = camera["distance"] * math.cos(el)
    return camera["target"][0] + reach * math.sin(az), camera["target"][1] - reach * math.cos(az)


def _lights(rng: random.Random, draw: Draw, camera: dict) -> dict:
    kelvin = rng.uniform(*draw.value("lighting", "kelvin"))
    key = {
        "azimuth": rng.uniform(-180, 180),
        "elevation": rng.uniform(35, 75),
        "power": rng.uniform(*draw.value("lighting", "power")),
        "colour": kelvin_to_rgb(kelvin),
        "size": 1.0 - 0.95 * rng.uniform(*draw.value("lighting", "hardness")),  # small lights cast hard shadows
    }
    fill, ambient = rng.uniform(0.15, 0.45), rng.uniform(0.1, 0.4)
    backlit = rng.random() * 100 < draw.value("lighting", "backlit")
    if backlit:  # the key light shines from behind the objects, towards the camera
        key["azimuth"], key["elevation"] = camera["azimuth"] + 180 + rng.uniform(-25, 25), rng.uniform(15, 35)
    dim = rng.random() * 100 < draw.value("lighting", "dim")
    if dim:
        key["power"], fill, ambient = key["power"] * 0.3, fill * 0.25, ambient * 0.2
    key = {k: _r(v) if isinstance(v, float) else v for k, v in key.items()}
    return {"key": key, "fill_power": _r(fill), "ambient": _r(ambient), "kelvin": round(kelvin), "backlit": backlit, "dim": dim}


def kelvin_to_rgb(kelvin: float) -> list[float]:
    """Approximate colour of light at a colour temperature (Tanner Helland's fit), as 0-1 sRGB."""
    t = kelvin / 100
    red = 255 if t <= 66 else 329.698727446 * (t - 60) ** -0.1332047592
    green = 99.4708025861 * math.log(t) - 161.1195681661 if t <= 66 else 288.1221695283 * (t - 60) ** -0.0755148492
    blue = 255 if t >= 66 else 0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    return [round(min(255, max(0, c)) / 255, 4) for c in (red, green, blue)]


# ---------- placing objects ----------


def _poses(rng: random.Random, draw: Draw, pool: list[str]) -> list[str]:
    side, upside_down = draw.value("orientation", "side"), draw.value("orientation", "upside_down")
    poses = []
    for model in pool:
        roll = rng.random() * 100
        if roll < side:
            poses.append("side" if MODELS[model].can_lie else "upright")
        elif roll < side + upside_down:
            poses.append("upside_down")
        else:
            poses.append("upright")
    return poses


def _place(rng: random.Random, draw: Draw, present: list[bool], footprints: list[float]):
    """Spots and turns for every object (absent ones get (0, 0)), and the pair placed touching, if any."""
    spots = [(0.0, 0.0)] * len(footprints)
    shown = [i for i, p in enumerate(present) if p]
    spread = rng.uniform(*draw.value("arrangement", "spread")) / 100
    placed: dict[int, tuple[float, float]] = {}
    for i in sorted(shown, key=lambda i: -footprints[i]):  # biggest first: small ones still fit in the gaps
        taken, sizes = list(placed.values()), [footprints[j] for j in placed]
        # If the used part of the table is full, use the whole table rather than let objects intersect.
        placed[i] = _free_spot(rng, footprints[i], taken, sizes, spread) or _free_spot(rng, footprints[i], taken, sizes, 1.0, fallback=True)
    turns = [rng.uniform(0, 360) for _ in footprints]

    touching = None
    if len(shown) >= 2 and rng.random() * 100 < draw.value("arrangement", "touching"):
        a, b = rng.sample(shown, 2)
        for _ in range(40):
            angle = rng.uniform(0, 2 * math.pi)
            reach = footprints[a] + footprints[b] + TOUCH_GAP
            spot = (placed[a][0] + reach * math.cos(angle), placed[a][1] + reach * math.sin(angle))
            others = [j for j in placed if j not in (a, b)]
            if _on_table(spot, footprints[b]) and all(math.dist(spot, placed[j]) - footprints[b] - footprints[j] >= GAP for j in others):
                placed[b], touching = spot, (a, b)
                break
    for i, spot in placed.items():
        spots[i] = spot
    return spots, turns, touching


def _behind(rng: random.Random, draw: Draw, camera: dict, present: list[bool], spots: list, footprints: list[float]):
    """Move one object straight behind another as the camera sees it, so it's partly hidden. Returns (front, back) or None."""
    shown = [i for i, p in enumerate(present) if p]
    if len(shown) < 2 or rng.random() * 100 >= draw.value("occlusion", "behind"):
        return None
    eye = camera_xy(camera)
    for _ in range(40):
        front, back = rng.sample(shown, 2)
        overlap = rng.uniform(*draw.value("occlusion", "overlap")) / 100
        away = (spots[front][0] - eye[0], spots[front][1] - eye[1])
        length = math.hypot(*away) or 1.0
        away = (away[0] / length, away[1] / length)
        across = (-away[1], away[0])
        depth = footprints[front] + footprints[back] + GAP + rng.uniform(0, 0.04)
        lateral = rng.choice((-1, 1)) * (1 - overlap) * (footprints[front] + footprints[back])
        spot = (spots[front][0] + away[0] * depth + across[0] * lateral, spots[front][1] + away[1] * depth + across[1] * lateral)
        others = [j for j in shown if j not in (front, back)]
        if _on_table(spot, footprints[back]) and all(math.dist(spot, spots[j]) - footprints[back] - footprints[j] >= GAP for j in others):
            spots[back] = spot
            return front, back
    return None


def _distractors(rng: random.Random, draw: Draw, present: list[bool], spots: list, footprints: list[float]) -> list[dict]:
    low, high = draw.value("arrangement", "distractors")
    count = rng.randint(int(low), int(high))
    taken = [spots[i] for i, p in enumerate(present) if p]
    sizes = [footprints[i] for i, p in enumerate(present) if p]
    chosen = []
    for slot in sorted(rng.sample(range(int(high)), count)):
        kind = DISTRACTOR_TYPES[slot % len(DISTRACTOR_TYPES)]
        size = DISTRACTORS[kind]["footprint"]
        spot = _free_spot(rng, size, taken, sizes, 1.0)
        if spot is None:  # no room left: leave this distractor out
            continue
        x, y = spot
        taken.append((x, y))
        sizes.append(size)
        chosen.append({"slot": slot, "type": kind, "x": _r(x), "y": _r(y), "turn": _r(rng.uniform(0, 360)),
                       "colour": list(rng.choice(DISTRACTOR_COLOURS))})
    return chosen


# ---------- after rendering: sensor effects, generated textures and the realism pass ----------


def _sensor(rng: random.Random, draw: Draw) -> dict:
    value = lambda key: draw.value("sensor", key)  # noqa: E731
    return {
        "grain": _r(rng.uniform(*value("grain"))),
        "exposure": _r(rng.uniform(*value("exposure"))),
        "white_balance": _r(rng.uniform(*value("white_balance"))),
        "motion_blur": _r(rng.uniform(*value("motion_px"))) if rng.random() * 100 < value("motion_chance") else 0.0,
        "motion_angle": _r(rng.uniform(0, 180)),
        "defocus": _r(rng.uniform(*value("defocus_px"))) if rng.random() * 100 < value("defocus_chance") else 0.0,
        "jpeg_quality": rng.randint(*[int(q) for q in value("jpeg_quality")]) if rng.random() * 100 < value("jpeg_chance") else 100,
        "seed": rng.randrange(2**31),
    }


def _generated(rng: random.Random, draw: Draw, pool: list[str]) -> dict | None:
    """Whether this image's surfaces get generated textures (all of them together), and per surface which swatch
    (slot), shifted and turned how. Finishes: one per pool object, among the swatches whose theme suits its material."""
    if rng.random() * 100 >= draw.value("texture", "generated"):
        return None

    def placement(slots: list[int]) -> dict:
        return {"slot": rng.choice(slots), "offset": [_r(rng.random()), _r(rng.random())], "turn": rng.choice((0, 90, 180, 270))}

    plan = {s: placement(list(range(COUNTS[s]))) for s in ("table", "wall", "floor")}
    themes = slot_themes("finish")
    finishes = []
    for model in pool:
        slots = [i for i, theme in enumerate(themes) if finish_material(theme) == MODELS[model].material]
        finishes.append(placement(slots) if slots else None)
    plan["finish"] = finishes
    return plan


def _diffusion(rng: random.Random, names: list[str], table: str, table_theme: str | None) -> dict | None:
    if rng.random() * 100 >= DIFFUSION_SHARE:
        return None
    strength = _r(rng.uniform(*DIFFUSION_STRENGTH))
    style = rng.choice(STYLE_PROMPTS)
    things = [f"{article(name)} {name}" for name in names]
    listed = things[0] if len(things) == 1 else ", ".join(things[:-1]) + " and " + things[-1]
    # Name a generated table's theme, so the realism pass keeps it rather than repainting it as the built-in surface.
    surface = f"a table with {article(table_theme)} {table_theme} surface" if table_theme else TABLE_SURFACES[table][1]
    return {
        "strength": strength,
        "prompt": f"a photo of {listed} on {surface}, {style}",
        "negative": NEGATIVE_PROMPT,
        "seed": rng.randrange(2**31),
    }


# ---------- helpers ----------


def _free_spot(rng: random.Random, footprint: float, taken: list, footprints: list[float], spread: float,
               fallback: bool = False) -> tuple[float, float] | None:
    """A random spot on the used part of the table that doesn't overlap the objects already placed.
    None when there's no room, or with fallback=True the spot that overlaps least (objects would intersect)."""
    reach_x, reach_y = max(0.0, TABLE_HALF_X * spread - footprint), max(0.0, TABLE_HALF_Y * spread - footprint)
    best, best_clearance = (0.0, 0.0), -math.inf
    for _ in range(300):
        spot = (rng.uniform(-reach_x, reach_x), rng.uniform(-reach_y, reach_y))
        clearance = min((math.dist(spot, other) - footprint - footprints[j] - GAP for j, other in enumerate(taken)), default=0.0)
        if clearance >= 0:
            return spot
        if clearance > best_clearance:
            best, best_clearance = spot, clearance
    return best if fallback else None


def _on_table(spot: tuple[float, float], footprint: float) -> bool:
    return abs(spot[0]) <= TABLE_HALF_X - footprint and abs(spot[1]) <= TABLE_HALF_Y - footprint


def _closest_gap(spots: list, footprints: list[float]) -> float | None:
    gaps = [math.dist(spots[i], spots[j]) - footprints[i] - footprints[j]
            for i in range(len(spots)) for j in range(i + 1, len(spots))]
    return max(0.0, min(gaps)) if gaps else None


def _r(value: float) -> float:
    return round(value, 4)
