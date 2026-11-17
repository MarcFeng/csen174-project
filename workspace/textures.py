"""Generated textures: Stable Diffusion paints seamless swatches, and Blender puts them on surfaces.

A swatch is a 512 x 512 image whose left edge continues its right edge and its top
edge continues its bottom one, so it tiles without seams (the diffusion worker pads
every convolution circularly). Swatches are made once and kept in a library:

    <data_dir>/textures/<id>.png    the swatch
    store table `textures`          its surface, theme, prompt, seed and mean brightness

Four surfaces get them: the table top, the wall, the floor, and the objects' finishes
(detail only: the swatch's light and dark pattern multiplies the object's own colour).
Nothing here is a setting: every run uses the same themes and counts below, and draws
at random which images get generated textures and which swatch each surface wears.
Slot i of a surface has theme i of its themes (cycling); each slot takes the oldest
kept swatch of its theme that no other slot has taken, and when there is none, a new
one is reserved ("pending") and made by the run's texture stage, before Blender starts.
"""

import random
import threading
from dataclasses import dataclass

import numpy as np
from PIL import Image

SIZE = 512  # swatch side in pixels: what SD 1.5 makes best
STEPS = 6  # fast mode (LCM): 6 steps, no guidance
SECONDS_EACH = 5.6  # measured per swatch on an M1 Pro, 16 GB (see README)
LOAD_SECONDS = 20  # loading the model, once per batch
FIRST_EXTRA_SECONDS = 15  # the first swatch of a batch is slower
MATERIALS = ("ceramic", "cardboard", "plastic", "metal")  # finish themes say which material they suit
THEMES = {
    "table": ["oak wood", "dark walnut wood", "white marble", "polished concrete", "beige linen tablecloth", "cork board"],
    "wall": ["painted plaster", "red brick", "white ceramic tiles"],
    "floor": ["oak parquet", "grey carpet", "slate stone tiles"],
    "finish": [
        "ceramic: glazed ceramic with fine speckles",
        "cardboard: corrugated kraft cardboard", "cardboard: printed packaging paper with a small pattern",
        "plastic: textured matte plastic", "plastic: scratched glossy plastic",
        "metal: brushed aluminium", "metal: scratched steel",
    ],
}
COUNTS = {surface: len(themes) for surface, themes in THEMES.items()}  # one swatch per theme


@dataclass
class Texture:
    """One swatch in the library. mean_linear is None until it has been made."""

    texture_id: str
    surface: str
    theme: str
    status: str  # pending (reserved, not made yet) or kept
    created_at: str = ""
    prompt: str = ""
    seed: int = 0
    seconds: float | None = None
    mean_linear: float | None = None  # mean brightness in linear light: finishes divide by it to keep the object's colour

    @property
    def gain(self) -> float:
        return 1.0 / max(self.mean_linear or 0.5, 0.02)


def prompt_for(surface: str, theme: str) -> str:
    """A photo of the material seen from straight above. ("Seamless tileable texture of ..." drifted into 3D relief
    patterns, knobs and leaf prints for a third of the themes.) The seams are the worker's job."""
    subject = theme.split(":", 1)[1].strip() if surface == "finish" and ":" in theme else theme.strip()
    return (f"close-up photo of {article(subject)} {subject} surface, flat lay, shot from directly above, even soft light, "
            "fine natural detail, photorealistic")


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def finish_material(theme: str) -> str:
    return theme.split(":", 1)[0].strip().lower() if ":" in theme else ""


def slot_themes(surface: str) -> list[str]:
    """Slot i of a surface has theme i."""
    return list(THEMES[surface])


def stage_seconds(to_make: int) -> float:
    return LOAD_SECONDS + FIRST_EXTRA_SECONDS + to_make * SECONDS_EACH if to_make else 0.0


def mean_linear(image: Image.Image) -> float:
    srgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    return round(float((linear @ np.array([0.2126, 0.7152, 0.0722])).mean()), 4)


class TextureLibrary:
    """The swatches made so far (records in the store, images in <data_dir>/textures)."""

    def __init__(self, store):
        self.store = store
        self.folder = store.data_dir / "textures"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()  # held while a batch is made (minutes): one batch at a time, they share the GPU
        self._records = threading.Lock()  # held while choosing or reserving swatches (milliseconds), so the form never waits

    def path(self, texture_id: str):
        return self.folder / f"{texture_id}.png"

    def all(self) -> list[Texture]:
        return self.store.list_textures()

    def resolve(self, reserve: bool = True) -> dict[str, list[Texture]]:
        """The swatch for every slot of every surface: existing kept or pending ones first (oldest first), new pending
        ones for the rest. reserve=False only counts (for the form's estimate)."""
        with self._records:
            everything = self.all()
            chosen = {}
            for surface in THEMES:
                taken, slots = set(), []
                number = self._next_number(everything, surface)
                for theme in slot_themes(surface):
                    match = next((t for t in everything if t.surface == surface and t.theme == theme and t.texture_id not in taken), None)
                    if match is None:
                        match = self._new(surface, theme, number)
                        number += 1
                        everything.append(match)
                        if reserve:
                            self.store.add_texture(match)
                    taken.add(match.texture_id)
                    slots.append(match)
                chosen[surface] = slots
            return chosen

    def to_make(self) -> int:
        return sum(1 for slots in self.resolve(reserve=False).values() for t in slots if t.status == "pending")

    def add_made(self, texture: Texture, png_path, info: dict) -> Texture:
        """A swatch the worker finished: move it into the library, measure it, mark it kept."""
        with Image.open(png_path) as image:
            image = image.convert("RGB")
            image.save(self.path(texture.texture_id))
            texture.mean_linear = mean_linear(image)
        texture.seconds, texture.seed = info.get("seconds"), info.get("seed", texture.seed)
        texture.status = "kept"
        self.store.update_texture(texture)
        return texture

    def _new(self, surface: str, theme: str, number: int) -> Texture:
        texture_id = f"{surface}-{number:03d}"
        return Texture(texture_id, surface, theme, "pending", prompt=prompt_for(surface, theme),
                       seed=random.Random(f"{texture_id}-{theme}-fast").randrange(2**31))

    @staticmethod
    def _next_number(everything: list[Texture], surface: str) -> int:
        numbers = [int(t.texture_id.rsplit("-", 1)[1]) for t in everything if t.surface == surface]
        return max(numbers, default=0) + 1
