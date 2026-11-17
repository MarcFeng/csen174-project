"""Config parsing: the New run form's settings become a RunConfig through parse_config."""

from conftest import make_config

from workspace.axes import AXES
from workspace.config import DEFAULTS, form_to_dict, parse_config


def test_the_defaults_are_valid():
    config, errors = parse_config(DEFAULTS)
    assert errors == {}
    assert (config.samples, config.min_objects, config.max_objects, config.image_width, config.image_height) == (40, 2, 6, 640, 480)


def test_each_bad_field_gets_its_own_message():
    _, errors = parse_config({"samples": 0, "objects": {"min": 0, "max": 9}, "image": {"width": 10, "height": "tall"}})
    assert set(errors) == {"samples", "min_objects", "max_objects", "image_width", "image_height"}
    assert errors["image_height"] == "Must be a whole number."


def test_the_object_range_must_not_be_upside_down():
    _, errors = parse_config({**DEFAULTS, "objects": {"min": 5, "max": 3}})
    assert errors == {"max_objects": "Must be at least the minimum."}
    assert make_config(low=3, high=3).max_objects == 3


def test_the_form_round_trips():
    data = form_to_dict({"samples": "12", "min_objects": "1", "max_objects": "4", "image_width": "800", "image_height": "600"})
    config, errors = parse_config(data)
    assert not errors and config.to_dict()["objects"] == {"min": 1, "max": 4} and config.image_width == 800
    assert parse_config(form_to_dict({"samples": "lots"}))[1]["samples"] == "Must be a whole number."


def test_a_stored_config_reads_back_the_same():
    config = make_config(seed=1234)
    assert parse_config(config.to_dict()) == (config, {})


def test_edge_case_sliders_default_to_75_and_are_checked():
    assert make_config().edge_cases == {axis: 75 for axis in AXES}
    assert make_config(edge_cases={"lighting": 100, "sensor": 0}).edge_cases["lighting"] == 100
    _, errors = parse_config({**DEFAULTS, "edge_cases": {"lighting": 120, "sensor": "lots"}})
    assert errors == {"edge_lighting": "Must be between 0 and 100.", "edge_sensor": "Must be a whole number."}
    form = {"samples": "4", "min_objects": "1", "max_objects": "2", "image_width": "320", "image_height": "240", "edge_occlusion": "40"}
    assert parse_config(form_to_dict(form))[0].edge_cases == {**{axis: 75 for axis in AXES}, "occlusion": 40}


def test_a_run_saved_before_the_sliders_reads_as_75():
    stored = {"samples": 8, "objects": {"min": 1, "max": 3}, "image": {"width": 320, "height": 240}, "seed": 3, "name": "Old"}
    assert parse_config(stored)[0].edge_cases == {axis: 75 for axis in AXES}  # what every image was drawn with before
