"""Turning the New run form into a RunConfig.

The settings: an optional name, how many images, how many objects per image (a range), the
image size, and one slider per edge-case axis (its average strength, 0% Typical to 100% Extreme).
parse_config never raises on bad input: it returns field-level error messages, so the
form can show each one next to its field.
"""

from workspace.axes import AXES, DEFAULT_AVERAGE
from workspace.models import RunConfig

MAX_SAMPLES = 1000
MAX_OBJECTS = 8  # per image: more don't fit on the table without touching
MIN_IMAGE_SIDE, MAX_IMAGE_SIDE = 64, 2048
MAX_SEED = 2**31 - 1
MAX_NAME = 80
DEFAULTS = {"samples": 40, "objects": {"min": 2, "max": 6}, "image": {"width": 640, "height": 480},
            "edge_cases": {axis: DEFAULT_AVERAGE for axis in AXES}}


def parse_config(data) -> tuple[RunConfig | None, dict[str, str]]:
    """Return (config, {}) when valid, or (None, {field: message}) when not."""
    if not isinstance(data, dict):
        return None, {"form": "Settings must be a mapping of fields."}
    errors: dict[str, str] = {}
    objects = data.get("objects") if isinstance(data.get("objects"), dict) else {}
    image = data.get("image") if isinstance(data.get("image"), dict) else {}
    samples = _int(data.get("samples"), "samples", 1, MAX_SAMPLES, errors)
    low = _int(objects.get("min"), "min_objects", 1, MAX_OBJECTS, errors)
    high = _int(objects.get("max"), "max_objects", 1, MAX_OBJECTS, errors)
    if "min_objects" not in errors and "max_objects" not in errors and low > high:
        errors["max_objects"] = "Must be at least the minimum."
    width = _int(image.get("width"), "image_width", MIN_IMAGE_SIDE, MAX_IMAGE_SIDE, errors)
    height = _int(image.get("height"), "image_height", MIN_IMAGE_SIDE, MAX_IMAGE_SIDE, errors)
    raw_edges = data.get("edge_cases") if isinstance(data.get("edge_cases"), dict) else {}  # runs from before the sliders: 75%
    edge_cases = {axis: _int(raw_edges.get(axis, DEFAULT_AVERAGE), f"edge_{axis}", 0, 100, errors) for axis in AXES}
    seed = _int(data.get("seed", 0), "seed", 0, MAX_SEED, errors)
    name = clean_name(data.get("name", ""))
    if name is None:
        errors["name"] = f"Keep the name under {MAX_NAME} characters."
    if errors:
        return None, errors
    return RunConfig(samples, low, high, width, height, edge_cases, seed, name), {}


def clean_name(raw) -> str | None:
    """A run name with its spaces tidied ("" if blank), or None if it isn't text or is too long."""
    name = " ".join(raw.split()) if isinstance(raw, str) else None
    return name if name is not None and len(name) <= MAX_NAME else None


def form_to_dict(form) -> dict:
    """The submitted form fields (a starlette FormData or a plain dict) in the config layout."""

    def number(key, default=""):
        text = str(form.get(key, default)).strip()
        try:
            return int(text)
        except ValueError:
            return text  # left as it is, so parse_config reports it

    return {
        "name": str(form.get("name", "")),
        "samples": number("samples"),
        "objects": {"min": number("min_objects"), "max": number("max_objects")},
        "image": {"width": number("image_width"), "height": number("image_height")},
        "edge_cases": {axis: number(f"edge_{axis}", DEFAULT_AVERAGE) for axis in AXES},
    }


def _int(value, field: str, minimum: int, maximum: int, errors: dict) -> int:
    if not isinstance(value, int) or isinstance(value, bool):  # bool is a subclass of int in Python
        errors[field] = "Must be a whole number."
        return 0
    if not minimum <= value <= maximum:
        errors[field] = f"Must be between {minimum} and {maximum}."
    return value
