"""Generated textures: the library and its prompts. (The texture stage is tested in test_generator.py; the fake
texture worker paints seamless waves, so these run without Stable Diffusion. test_real.py makes a real one.)"""

from PIL import Image

from workspace.textures import COUNTS, THEMES, mean_linear, prompt_for


def test_runs_reserve_one_swatch_per_theme_then_reuse_the_ones_made(library):
    chosen = library.resolve()
    assert [t.theme for t in chosen["table"]] == THEMES["table"]
    assert all(t.status == "pending" for slots in chosen.values() for t in slots)
    assert library.to_make() == sum(COUNTS.values()) == 19  # and asking again reserves nothing new
    assert len(library.all()) == 19
    path = library.folder / "made.png"
    Image.new("RGB", (8, 8), (128, 128, 128)).save(path)
    for texture in library.all():
        library.add_made(texture, path, {"seconds": 1.0})
    assert library.to_make() == 0
    again = library.resolve()
    assert [t.texture_id for t in again["table"]] == [t.texture_id for t in chosen["table"]]


def test_counting_reserves_nothing(library):
    assert library.to_make() == 19 and library.all() == []


def test_prompts_name_the_subject_with_the_right_article():
    assert prompt_for("table", "oak wood").startswith("close-up photo of an oak wood surface")
    assert prompt_for("finish", "metal: brushed aluminium").startswith("close-up photo of a brushed aluminium surface")


def test_finishes_divide_by_their_mean_brightness():
    grey = Image.new("RGB", (4, 4), (188, 188, 188))  # about 0.5 in linear light
    assert 0.49 < mean_linear(grey) < 0.51
