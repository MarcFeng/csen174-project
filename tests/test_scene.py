"""Scene planning: everything about an image is drawn at random in plain Python before Blender or diffusion run."""

import math

import pytest
from conftest import make_config

from workspace.axes import AXES, strength_range, values_at
from workspace.scene import CLASSES, MODELS, TABLE_SURFACES, build_job, colour_name, object_pool
from workspace.textures import THEMES, slot_themes


@pytest.fixture(scope="module")
def scenes():
    return build_job(make_config(samples=200, low=2, high=6))["scenes"]


def test_the_same_seed_gives_the_same_plan_and_another_seed_a_different_one():
    assert build_job(make_config(seed=5)) == build_job(make_config(seed=5))
    assert build_job(make_config(seed=5))["scenes"] != build_job(make_config(seed=6))["scenes"]


def test_object_counts_stay_in_the_range_and_types_are_random(scenes):
    config = make_config(samples=200, low=2, high=6)
    pool = object_pool(config)
    counts, kinds = [], []
    for scene in scenes:
        shown = [pool[i] for i, obj in enumerate(scene["objects"]) if obj["present"]]
        counts.append(len(shown))
        kinds += shown
        assert scene["params"]["objects"] == len(shown) == len(scene["info"]["objects"])
    assert min(counts) == 2 and max(counts) == 6
    assert set(kinds) == set(CLASSES)  # every type turns up
    assert any(len(set(n.split()[-1] for n in s["info"]["objects"])) < len(s["info"]["objects"]) for s in scenes)  # a type twice


def test_colours_are_random_and_named(scenes):
    colours = [tuple(obj["colour"]) for s in scenes for obj in s["objects"] if obj["present"]]
    assert len(set(colours)) > 0.95 * len(colours)
    assert colour_name([1.0, 0.0, 0.0]) == "red" and colour_name([0.05, 0.05, 0.05]) == "black"


def test_the_pool_holds_max_objects_of_every_type():
    pool = object_pool(make_config(high=3))
    assert len(pool) == 3 * len(MODELS) and pool[:3] == ["mug"] * 3


def test_each_axis_draws_a_strength_from_halfway_to_extreme_by_default(scenes):
    for scene in scenes:
        for axis in AXES:
            assert 0.5 <= scene["params"][f"strength.{axis}"] <= 1.0
    strengths = [s["params"]["strength.lighting"] for s in scenes]
    assert min(strengths) < 0.6 and max(strengths) > 0.9


def test_values_at_blend_typical_and_extreme():
    assert values_at("orientation", 1.0)["azimuth"] == [-100, 100]
    assert values_at("orientation", 0.5)["azimuth"] == [-80, 80]  # halfway between Typical (±60) and Extreme (±100)
    assert values_at("arrangement", 0.5)["distractors"] == [1, 4]  # whole numbers
    assert values_at("texture", 0.5)["generated"] == 65


def test_planned_values_respect_the_drawn_strength(scenes):
    for scene in scenes:
        orientation = values_at("orientation", scene["params"]["strength.orientation"])
        assert orientation["elevation"][0] <= scene["camera"]["elevation"] <= orientation["elevation"][1]
        assert len(scene["distractors"]) <= values_at("arrangement", scene["params"]["strength.arrangement"])["distractors"][1]
        assert scene["table"] in TABLE_SURFACES


def test_shown_objects_never_overlap_much(scenes):
    config = make_config(samples=200, low=2, high=6)
    pool = object_pool(config)
    for scene in scenes:
        shown = [(o, MODELS[pool[i]].footprint(o["pose"])) for i, o in enumerate(scene["objects"]) if o["present"]]
        for a in range(len(shown)):
            for b in range(a + 1, len(shown)):
                (oa, ra), (ob, rb) = shown[a], shown[b]
                assert math.dist((oa["x"], oa["y"]), (ob["x"], ob["y"])) > 0.5 * (ra + rb)


def test_about_half_the_images_get_the_realism_pass_with_a_good_prompt(scenes):
    diffused = [s for s in scenes if s["diffusion"]]
    assert 70 < len(diffused) < 130
    for scene in diffused:
        prompt = scene["diffusion"]["prompt"]
        assert prompt.startswith("a photo of ") and all(name in prompt for name in scene["info"]["objects"])
        assert 0.3 <= scene["diffusion"]["strength"] <= 0.6
        assert " a oak" not in prompt and " a apple" not in prompt
    assert any("with an oak wood surface" in s["diffusion"]["prompt"] for s in diffused)


def test_most_images_get_generated_textures_and_finishes_suit_the_material(scenes):
    config = make_config(samples=200, low=2, high=6)
    pool = object_pool(config)
    generated = [s for s in scenes if s["textures"]]
    assert 0.6 * len(scenes) < len(generated) < 0.85 * len(scenes)  # 65-80% of images
    finishes = slot_themes("finish")
    for scene in generated:
        assert set(scene["textures"]) == {"table", "wall", "floor", "finish"}
        for model, finish in zip(pool, scene["textures"]["finish"]):
            assert finishes[finish["slot"]].startswith(MODELS[model].material)
        theme = THEMES["table"][scene["textures"]["table"]["slot"]]
        assert scene["info"]["table"] == f"Generated: {theme}"


def test_crackle_glaze_is_gone():
    assert not any("crackle" in theme for themes in THEMES.values() for theme in themes)


def test_the_sliders_set_the_average_strength():
    assert strength_range(75) == (0.5, 1.0) and strength_range(50) == (0.25, 0.75)
    assert strength_range(0) == (0.0, 0.0) and strength_range(100) == (1.0, 1.0) and strength_range(90) == (0.8, 1.0)
    scenes = build_job(make_config(samples=100, edge_cases={"lighting": 0, "sensor": 100, "occlusion": 50}))["scenes"]
    assert all(s["params"]["strength.lighting"] == 0.0 and s["params"]["strength.sensor"] == 1.0 for s in scenes)
    occlusion = [s["params"]["strength.occlusion"] for s in scenes]
    assert 0.25 <= min(occlusion) < 0.35 and 0.65 < max(occlusion) <= 0.75 and abs(sum(occlusion) / len(occlusion) - 0.5) < 0.05
    typical = values_at("lighting", 0.0)
    assert all(typical["kelvin"][0] <= s["lights"]["kelvin"] <= typical["kelvin"][1] for s in scenes)


def test_other_axes_keep_their_draws_when_one_slider_moves():
    a = build_job(make_config(samples=10))["scenes"]
    b = build_job(make_config(samples=10, edge_cases={"sensor": 20}))["scenes"]
    assert [s["camera"] for s in a] == [s["camera"] for s in b]
    assert [s["sensor"] for s in a] != [s["sensor"] for s in b]
