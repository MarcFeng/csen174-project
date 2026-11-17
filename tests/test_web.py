"""The web app, end to end through HTTP (with the fake Blender and diffusion workers)."""

import io
import json
import re
import zipfile

import pytest
from conftest import form_data

from workspace.config import DEFAULTS


def decide_all(client, run_id, accepted=True):
    samples = re.findall(r'data-sample="(sample_\d{4})"', client.get(f"/runs/{run_id}/review").text)
    for sample_id in samples:
        assert client.post(f"/api/runs/{run_id}/samples/{sample_id}/decision", json={"accepted": accepted}).status_code == 200
    return samples


def test_the_new_run_form_has_the_settings_and_six_sliders(client):
    page = client.get("/runs/new").text
    names = set(re.findall(r'<input[^>]* name="([^"]+)"', page))
    assert names == {"name", "samples", "min_objects", "max_objects", "image_width", "image_height",
                     *(f"edge_{axis}" for axis in ("arrangement", "occlusion", "orientation", "texture", "lighting", "sensor"))}
    assert page.count('type="range"') == 6 and page.count(">75%</output>") == 6
    for gone in ("scenario", "seed", "preset", "YAML", "Style prompts", "Themes"):
        assert gone not in page


def test_reuse_settings_fills_the_form(client, run_id):
    store = client.app.state.store
    page = client.get(f"/runs/new?settings={run_id}").text
    assert 'name="samples" type="number" min="1" max="1000" value="6"' in page and 'value="3" aria-label="Most objects"' in page
    response = client.post("/runs", data=form_data(edge_lighting="100"), follow_redirects=False)
    copy = store.get_run(response.headers["location"].rsplit("/", 1)[-1])
    assert copy["config"].edge_cases["lighting"] == 100
    assert 'id="edge_lighting" name="edge_lighting" min="0" max="100" step="5" value="100"' in client.get(f"/runs/new?settings={copy['run_id']}").text


def test_the_live_check_reports_errors_and_the_time(client):
    result = client.post("/api/config/check", data=form_data()).json()
    assert result["errors"] == {} and result["estimate"].startswith("Takes") and "19 new texture(s)" in result["estimate"]
    result = client.post("/api/config/check", data=form_data(min_objects="5", max_objects="2")).json()
    assert result["errors"] == {"max_objects": "Must be at least the minimum."} and result["estimate"] is None


def test_blender_and_diffusion_must_be_set_up(client, blender, diffusion):
    blender.is_ready, diffusion.is_ready = False, False
    response = client.post("/runs", data=form_data())
    assert response.status_code == 422 and "Blender isn&#39;t set up yet" in response.text and "diffusion model isn&#39;t set up" in response.text


def test_a_run_gets_a_name_and_a_random_seed_and_opens_for_review(client, run_id):
    run = client.app.state.store.get_run(run_id)
    assert run["status"] == "review" and run["config"].name.startswith("Run 20") and run["config"].samples == 6
    assert client.get(f"/runs/{run_id}", follow_redirects=False).headers["location"] == f"/runs/{run_id}/review"
    page = client.get(f"/runs/{run_id}/review").text
    assert page.count('class="tile open"') == 6 and "0 / 6" in page


def test_decisions_can_change_until_finalize_then_lock(client, run_id):
    samples = decide_all(client, run_id, accepted=False)
    counts = client.post(f"/api/runs/{run_id}/samples/{samples[0]}/decision", json={"accepted": True}).json()
    assert counts == {"total": 6, "decided": 6, "accepted": 1}
    assert client.post(f"/runs/{run_id}/finalize", follow_redirects=False).status_code == 303
    assert client.app.state.store.get_run(run_id)["status"] == "finalized"
    assert client.post(f"/api/runs/{run_id}/samples/{samples[1]}/decision", json={"accepted": True}).status_code == 409
    assert client.post(f"/api/runs/{run_id}/samples/{samples[1]}/boxes", json={"label": "mug", "bbox": [1, 1, 50, 50]}).status_code == 409
    assert "decisions are locked" in client.get(f"/runs/{run_id}/review").text


def test_unlock_reopens_a_finalized_run(client, run_id):
    samples = decide_all(client, run_id)
    client.post(f"/runs/{run_id}/finalize")
    assert client.get(f"/runs/{run_id}/export").status_code == 200
    assert client.post(f"/runs/{run_id}/unlock", follow_redirects=False).status_code == 303
    assert client.app.state.store.get_run(run_id)["status"] == "review"
    assert client.get(f"/runs/{run_id}/export").status_code == 409  # until the next Finalize
    assert client.post(f"/api/runs/{run_id}/samples/{samples[0]}/decision", json={"accepted": False}).status_code == 200
    assert client.post(f"/runs/{run_id}/unlock").status_code == 409  # only a finalized run
    client.post(f"/runs/{run_id}/finalize")
    assert "Unlock to edit" in client.get(f"/runs/{run_id}/review").text


def test_duplicate_makes_an_editable_copy(client, run_id):
    store = client.app.state.store
    decide_all(client, run_id)
    client.post(f"/runs/{run_id}/finalize")
    response = client.post(f"/runs/{run_id}/duplicate", follow_redirects=False)
    copy_id = response.headers["location"].split("/")[2]
    assert store.get_run(copy_id)["status"] == "review" and len(store.list_samples(copy_id)) == 6
    assert client.post(f"/api/runs/{copy_id}/samples/sample_0000/decision", json={"accepted": False}).status_code == 200
    assert store.get_decision(run_id, "sample_0000").accepted is True
    page = client.get("/").text
    assert page.count("/duplicate") == 2 and page.count("Reuse settings") == 2
    store.set_status(copy_id, "failed")
    assert client.post(f"/runs/{copy_id}/duplicate").status_code == 409


def test_finalize_waits_for_every_image(client, run_id):
    samples = re.findall(r'data-sample="(sample_\d{4})"', client.get(f"/runs/{run_id}/review").text)
    client.post(f"/api/runs/{run_id}/samples/{samples[0]}/decision", json={"accepted": True})
    response = client.post(f"/runs/{run_id}/finalize")
    assert response.status_code == 422 and "5 still open" in response.text
    assert client.get(f"/runs/{run_id}/export").status_code == 409  # no export before Finalize


def test_a_bad_decision_is_refused(client, run_id):
    assert client.post(f"/api/runs/{run_id}/samples/sample_0000/decision", json={"accepted": "yes"}).status_code == 422
    assert client.post(f"/api/runs/{run_id}/samples/sample_9999/decision", json={"accepted": True}).status_code == 404


def test_boxes_you_draw_are_kept_checked_and_exported(client, run_id):
    api = f"/api/runs/{run_id}/samples/sample_0000/boxes"
    added = client.post(api, json={"label": "bowl", "bbox": [300, 200, 340.4, 260]}).json()["added"]
    assert added == [{"class_name": "bowl", "bbox": [300, 200, 320, 240], "visible": None}]  # clipped to the 320 x 240 image
    assert client.post(api, json={"label": "  ", "bbox": [1, 1, 50, 50]}).json()["error"] == "Type a label first."
    assert "too small" in client.post(api, json={"label": "mug", "bbox": [5, 5, 6, 6]}).json()["error"]
    client.post(api, json={"label": "wooden  spoon", "bbox": [10, 10, 40, 40]})  # any label, spaces tidied
    assert [b["class_name"] for b in client.delete(f"{api}/0").json()["added"]] == ["wooden spoon"]
    assert client.delete(f"{api}/5").status_code == 404
    assert "stroke-dasharray" in client.get(f"/runs/{run_id}/samples/sample_0000").text  # drawn dashed

    decide_all(client, run_id)
    client.post(f"/runs/{run_id}/finalize")
    archive = zipfile.ZipFile(io.BytesIO(client.get(f"/runs/{run_id}/export").content))
    coco = json.loads(archive.read("annotations.json"))
    assert len(coco["images"]) == 6 and len(archive.namelist()) == 7
    spoon = next(c["id"] for c in coco["categories"] if c["name"] == "wooden spoon")
    assert {"bbox": [10, 10, 30, 30], "category_id": spoon}.items() <= next(a for a in coco["annotations"] if a["bbox"] == [10, 10, 30, 30]).items()


def test_any_box_can_get_a_label_of_your_own(client, run_id):
    store = client.app.state.store
    sample = store.get_sample(run_id, "sample_0000")
    api = f"/api/runs/{run_id}/samples/sample_0000/labels"
    boxes = client.post(api, json={"box": "generated", "number": 0, "label": "chipped red mug"}).json()["boxes"]
    assert boxes[0]["class_name"] == "chipped red mug" and boxes[0]["bbox"] == sample.boxes[0].bbox
    assert "chipped red mug" in client.get(f"/runs/{run_id}/samples/sample_0000").text
    client.post(api, json={"box": "generated", "number": 0, "label": sample.boxes[0].class_name})  # back to the type
    assert store.get_decision(run_id, "sample_0000").labels == {}
    client.post(f"/api/runs/{run_id}/samples/sample_0000/boxes", json={"label": "cup", "bbox": [10, 10, 40, 40]})
    assert client.post(api, json={"box": "added", "number": 0, "label": "teacup"}).json()["boxes"][-1]["class_name"] == "teacup"
    assert client.post(api, json={"box": "generated", "number": 99, "label": "x"}).status_code == 404
    assert client.post(api, json={"box": "added", "number": 0, "label": "x" * 61}).status_code == 422


def test_the_sample_page_shows_boxes_keys_and_how_it_was_made(client, run_id):
    page = client.get(f"/runs/{run_id}/samples/sample_0000").text
    assert "Accept <kbd>A</kbd>" in page and "Reject <kbd>R</kbd>" in page and "How it was made" in page
    assert 'class="box-label"' in page and "Image 1 of 6" in page


def test_runs_can_be_deleted_but_not_while_generating(client, run_id):
    store = client.app.state.store
    store.set_status(run_id, "generating")
    assert client.post(f"/runs/{run_id}/delete").status_code == 409
    store.set_status(run_id, "review")
    assert client.post(f"/runs/{run_id}/delete", follow_redirects=False).status_code == 303
    assert store.get_run(run_id) is None and client.get(f"/runs/{run_id}").status_code == 404
    assert "No runs yet" in client.get("/").text


def test_the_dashboard_shows_progress_and_delete(client, run_id):
    decide_all(client, run_id)
    page = client.get("/").text
    assert "6 / 6" in page and "To review" in page and f'/runs/{run_id}/delete' in page


@pytest.mark.parametrize("path", ["/textures", "/rules", "/compare", "/runs/20260101-000000-abcd/report"])
def test_removed_pages_are_gone(client, path):
    assert client.get(path).status_code == 404


def test_defaults_fill_the_form(client):
    page = client.get("/runs/new").text
    assert f'value="{DEFAULTS["samples"]}"' in page and 'value="640"' in page


def test_a_run_takes_your_name_or_the_date(client):
    store = client.app.state.store
    named = client.post("/runs", data=form_data(name="  Mugs   under dim light "), follow_redirects=False)
    assert store.get_run(named.headers["location"].rsplit("/", 1)[-1])["config"].name == "Mugs under dim light"
    blank = client.post("/runs", data=form_data(name=""), follow_redirects=False)
    assert store.get_run(blank.headers["location"].rsplit("/", 1)[-1])["config"].name.startswith("Run 20")
    too_long = client.post("/runs", data=form_data(name="x" * 81))
    assert too_long.status_code == 422 and "Keep the name under 80 characters." in too_long.text
    assert client.post("/api/config/check", data=form_data(name="x" * 81)).json()["errors"] == {"name": "Keep the name under 80 characters."}


def test_any_run_can_be_renamed(client, run_id):
    store = client.app.state.store
    response = client.post(f"/runs/{run_id}/rename", data={"name": "Cluttered table, set A", "back": f"/runs/{run_id}/review"},
                           follow_redirects=False)
    assert response.headers["location"] == f"/runs/{run_id}/review"
    run = store.get_run(run_id)
    assert run["config"].name == "Cluttered table, set A" and run["config"].seed and len(store.list_samples(run_id)) == 6
    assert "Cluttered table, set A" in client.get("/").text and "Rename" in client.get(f"/runs/{run_id}/review").text
    assert client.post(f"/runs/{run_id}/rename", data={"name": "   "}).status_code == 422
    assert client.post(f"/runs/{run_id}/rename", data={"name": "ok", "back": "//evil.example"}, follow_redirects=False).headers["location"] == "/"
    decide_all(client, run_id)
    client.post(f"/runs/{run_id}/finalize")
    assert client.post(f"/runs/{run_id}/rename", data={"name": "Final set A"}, follow_redirects=False).status_code == 303  # finalized too
    assert store.get_run(run_id)["status"] == "finalized"
    assert 'id="name" name="name" maxlength="80" value=""' in client.get(f"/runs/new?settings={run_id}").text  # a new run, a new name


def test_pages_link_the_current_stylesheet_and_scripts(client, run_id):
    """Each link carries a fingerprint of the static files, so a browser never keeps an old copy after they change
    (an old app.css left the sliders unstyled, an old form.js left their numbers frozen)."""
    from workspace.app import static_version

    version = static_version()
    assert len(version) == 10
    assert f'href="/static/app.css?v={version}"' in client.get("/").text
    assert f'src="/static/form.js?v={version}"' in client.get("/runs/new").text
    assert f'src="/static/review.js?v={version}"' in client.get(f"/runs/{run_id}/samples/sample_0000").text
    assert client.get(f"/static/form.js?v={version}").status_code == 200
