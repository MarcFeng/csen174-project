"""The generator: textures, Blender and the realism pass, the camera, drift, failures and cancel.

These use the fake workers, so they run without Blender or the diffusion model (see test_real.py for those)."""

import threading
from collections import Counter

import pytest
from conftest import fake_generator, make_config

from workspace.generator import Generator, RenderError
from workspace.runner import JobRunner
from workspace.scene import object_pool


def render_all(config, library=None):
    generator = fake_generator(config, library)
    try:
        return [generator.render(i) for i in range(config.samples)], generator.job
    finally:
        generator.close()


def test_boxes_follow_the_objects_shown():
    config = make_config(samples=10, low=2, high=5)
    rendered, job = render_all(config)
    pool = object_pool(config)
    for sample, scene in zip(rendered, job["scenes"]):
        shown = [pool[i] for i, spec in enumerate(scene["objects"]) if spec["present"]]
        assert 0 < len(sample.boxes) <= len(shown)
        assert Counter(b.class_name for b in sample.boxes) <= Counter(shown)  # a hidden object gets no box
        assert all(0 <= b.bbox[0] < b.bbox[2] <= 320 and 0 <= b.bbox[1] < b.bbox[3] <= 240 for b in sample.boxes)


def test_samples_keep_how_they_were_made():
    config = make_config(samples=6)
    rendered, job = render_all(config)
    for sample, scene in zip(rendered, job["scenes"]):
        assert {k: sample.params[k] for k in scene["params"]} == scene["params"]
        assert sample.meta["objects"] == scene["info"]["objects"] and sample.meta["diffused"] == (scene["diffusion"] is not None)
        assert ("textures" in sample.params) == (scene["textures"] is not None)


def test_repainted_samples_are_checked_for_drift():
    rendered, job = render_all(make_config(samples=8, seed=3))
    diffused = [s for s in rendered if s.meta["diffused"]]
    assert diffused and all(0.3 <= s.meta["strength"] <= 0.6 for s in diffused)
    assert not any(s.meta["drift"] for s in diffused)  # the fake repaint only changes colours
    assert all("drift" not in s.meta for s in rendered if not s.meta["diffused"])


def test_moved_objects_get_the_drift_hint(monkeypatch):
    monkeypatch.setenv("FAKE_DIFFUSION_DRIFT", "1")
    rendered, _ = render_all(make_config(samples=8, seed=3))
    assert any(s.meta.get("drift") for s in rendered)


def test_the_texture_stage_runs_first_and_later_runs_reuse_the_library(library):
    config = make_config(samples=4, seed=3)
    messages = []
    generator = fake_generator(config, library)
    generator.on_progress = messages.append
    try:
        [generator.render(i) for i in range(config.samples)]
    finally:
        generator.close()
    assert len(library.all()) == 19 and all(t.status == "kept" and t.mean_linear for t in library.all())
    assert messages[0].startswith("Making textures: 1 of 19 done") and "starting Blender" in messages[-1]
    assert fake_generator(config, library).to_make == []  # the next run makes nothing


def test_a_texture_worker_failure_is_reported(library, monkeypatch):
    monkeypatch.setenv("FAKE_TEXTURES_FAIL", "1")
    generator = fake_generator(make_config(samples=4, seed=3), library)
    try:
        with pytest.raises(RenderError, match="stopped before making texture"):
            generator.render(0)
        assert "told to fail" in generator.log_tail()
    finally:
        generator.close()
    assert all(t.status == "pending" for t in library.all())  # reserved: the next run makes them


def test_the_workers_must_be_available(library):
    config = make_config(samples=8, seed=3)
    with pytest.raises(RenderError, match="realism pass"):
        Generator(config, lambda job, out: [], None, library)
    with pytest.raises(RenderError, match="needs new textures"):
        Generator(config, lambda job, out: [], lambda *a: [], library, None)


@pytest.mark.parametrize("variable, who", [("FAKE_WORKER_FAIL_AT", "Blender"), ("FAKE_DIFFUSION_FAIL_AT", "diffusion")])
def test_a_failing_worker_is_reported_with_its_log(monkeypatch, store, variable, who):
    config = make_config(samples=8, seed=3)
    failing = next(i for i, s in enumerate(fake_generator(config).job["scenes"]) if s["diffusion"] and i > 0)
    monkeypatch.setenv(variable, str(failing))
    run_id = store.create_run(config)
    with pytest.raises(RenderError):
        JobRunner(store, fake_generator, background=False).start(run_id)
    run = store.get_run(run_id)
    assert run["status"] == "failed" and who in run["message"] and "told to fail" in run["message"]
    assert len(store.list_samples(run_id)) == failing  # the samples before the failure are kept


def test_cancel_stops_the_workers(monkeypatch, store):
    monkeypatch.setenv("FAKE_WORKER_DELAY", "0.3")
    config = make_config(samples=30)
    run_id = store.create_run(config)
    runner = JobRunner(store, fake_generator, background=True)
    runner.start(run_id)
    while store.get_run(run_id)["progress"] < 1:
        threading.Event().wait(0.05)
    runner.cancel(run_id)
    while store.get_run(run_id)["status"] == "generating":
        threading.Event().wait(0.05)
    run = store.get_run(run_id)
    assert run["status"] == "cancelled" and run["progress"] < 30


def test_the_runner_saves_images_ready_for_review(store):
    config = make_config(samples=5)
    run_id = store.create_run(config)
    JobRunner(store, fake_generator, background=False).start(run_id)
    assert store.get_run(run_id)["status"] == "review"
    samples = store.list_samples(run_id)
    assert len(samples) == 5 and all(s.params and s.meta and store.image_path(run_id, s.sample_id).is_file() for s in samples)


def test_a_black_image_turns_attention_slicing_off_and_paints_again(capsys):
    """Sliced attention overflows into an all-black image at some sizes (480 x 360 every time on the M1 Pro): the worker
    then turns slicing off for the rest of its run and paints the image again. Without slicing, black is a real failure."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("diffusion_worker", Path(__file__).parents[1] / "workspace" / "diffusion_worker.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)  # numpy and PIL only: torch is imported inside its functions

    class Pipe:
        sliced = True

        def disable_attention_slicing(self):
            self.sliced = False

    pipe = Pipe()
    worker.SLICING["on"] = True

    def paint():
        if pipe.sliced:
            raise worker.BlackImage()
        return "picture"

    assert worker.unsliced_if_black(pipe, paint) == "picture"
    assert not pipe.sliced and worker.SLICING["on"] is False and "DIFFUSION_SLICING_OFF" in capsys.readouterr().out
    with pytest.raises(worker.BlackImage):
        worker.unsliced_if_black(pipe, lambda: (_ for _ in ()).throw(worker.BlackImage()))
