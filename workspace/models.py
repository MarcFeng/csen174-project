"""Plain data objects shared by every part of the workspace."""

from dataclasses import dataclass, field

from workspace.axes import AXES, DEFAULT_AVERAGE


@dataclass
class RunConfig:
    """Everything you choose for a run. Built only by config.parse_config, so it is always valid.
    Everything else (object types and colours, each image's edge-case strengths, textures, the realism pass) is drawn at random."""

    samples: int
    min_objects: int
    max_objects: int
    image_width: int = 640
    image_height: int = 480
    # Per axis, the average strength of its edge cases, in % from Typical (0) to Extreme (100).
    edge_cases: dict[str, int] = field(default_factory=lambda: {axis: DEFAULT_AVERAGE for axis in AXES})
    seed: int = 0  # picked at random when the run is created; the same seed gives the same images
    name: str = ""  # made up when the run is created ("Run 2026-11-16 19:30")

    def to_dict(self) -> dict:
        return {
            "name": self.name, "seed": self.seed, "samples": self.samples,
            "objects": {"min": self.min_objects, "max": self.max_objects},
            "image": {"width": self.image_width, "height": self.image_height},
            "edge_cases": dict(self.edge_cases),
        }


@dataclass
class Box:
    class_name: str  # the label: the object's type for a generated box ("mug"), or any text you give it
    bbox: list[int]  # [xmin, ymin, xmax, ymax] in pixels
    visible: float | None = None  # share of the object that is visible (0-1); None for a box you drew

    @property
    def area(self) -> int:
        xmin, ymin, xmax, ymax = self.bbox
        return max(0, xmax - xmin) * max(0, ymax - ymin)


@dataclass
class Sample:
    """One generated image and its labels, as stored after generation."""

    sample_id: str
    index: int
    width: int
    height: int
    boxes: list[Box]
    params: dict = field(default_factory=dict)  # how it was generated: each axis's strength, camera, lights, ... (the feedback record)
    meta: dict = field(default_factory=dict)  # what the review page shows: objects, diffused?, drift, textures

    @property
    def diffused(self) -> bool:
        return bool(self.meta.get("diffused"))

    @property
    def drift(self) -> bool:
        """The realism pass may have moved an object away from its box (see camera.outline_kept)."""
        return bool(self.meta.get("drift"))


@dataclass
class Decision:
    """Your call on one image: accept or reject, any boxes you added for objects the labels missed, and any
    generated box you gave a label of your own."""

    sample_id: str
    accepted: bool | None = None  # None: not decided yet (you may add or relabel boxes before deciding)
    added: list[Box] = field(default_factory=list)
    labels: dict[int, str] = field(default_factory=dict)  # generated box number -> your label for it

    def boxes(self, sample: Sample) -> list[Box]:
        """The image's final boxes: the generated ones under your labels, then the ones you added."""
        relabelled = [Box(self.labels.get(i, box.class_name), box.bbox, box.visible) for i, box in enumerate(sample.boxes)]
        return relabelled + self.added


@dataclass
class RenderedSample:
    """What a generator's render(index) returns, on its way into the store."""

    png: bytes
    boxes: list[Box]
    params: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
