"""The web app: every page and endpoint of the workspace.

Pages are rendered on the server with Jinja templates; a little JavaScript adds the live
form check, the progress bar, and the review page's keys and box drawing.
Run with `python -m workspace`.

The cycle: New run (images, objects per image, size, six edge-case sliders) → generate → review
every image (accept or reject, add a box an object is missing, give any box your own label) →
Finalize → export. Unlock takes a finalized run back to review. From the Runs page a run can be
deleted, duplicated (a copy of its images, boxes, labels and decisions to edit separately), or its
settings reused for a new run.
"""

import hashlib
import random
import re
import zlib
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from workspace.blender import BlenderInstall
from workspace.axes import AXES
from workspace.config import DEFAULTS, MAX_NAME, MAX_OBJECTS, MAX_SEED, clean_name, form_to_dict, parse_config
from workspace.diffusion import DOWNLOAD_GB, DiffusionInstall
from workspace.exporter import build_export
from workspace.generator import Generator
from workspace.models import Box, Decision
from workspace.runner import JobRunner, describe_duration
from workspace.scene import CLASSES, estimate_seconds
from workspace.store import Store
from workspace.textures import TextureLibrary, stage_seconds

HERE = Path(__file__).parent
SAMPLE_ID = re.compile(r"^sample_\d{4}$")
RUN_ID = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")
PALETTE = ["#e8590c", "#1c7ed6", "#2f9e44", "#ae3ec9", "#f08c00", "#0c8599", "#e64980", "#5c940d", "#d6336c", "#1971c2"]
CLASS_COLOURS = dict(zip(CLASSES, PALETTE))
MIN_BOX_SIDE = 3  # px: a drawn box smaller than this is a slip of the mouse
MAX_LABEL = 60  # characters


def static_version() -> str:
    """A short fingerprint of the stylesheet and scripts. Pages link them as /static/app.css?v=<it>, so a browser
    fetches them again whenever they change instead of using an old copy from its cache (which left the sliders
    unstyled and their numbers frozen)."""
    digest = hashlib.sha1()
    for path in sorted((HERE / "static").glob("*")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:10]


def colour_for(label: str) -> str:
    """The object types keep fixed colours; any other label gets one from the palette by its text, so it's the same everywhere."""
    return CLASS_COLOURS.get(label) or PALETTE[zlib.crc32(label.encode()) % len(PALETTE)]


def create_app(data_dir: Path | str, background: bool = True, blender: BlenderInstall | None = None,
               diffusion: DiffusionInstall | None = None) -> FastAPI:
    """`blender` and `diffusion` say how to run the two workers (tests pass stand-ins that run fake workers)."""
    store = Store(data_dir)
    store.mark_interrupted_runs()
    blender = blender or BlenderInstall()
    diffusion = diffusion or DiffusionInstall()
    library = TextureLibrary(store)

    def make_generator(config) -> Generator:
        return Generator(config, lambda job, out: blender.command(str(job), str(out)), diffusion.command, library, diffusion.texture_command)

    runner = JobRunner(store, make_generator, background=background)

    app = FastAPI(title="Synthetic Data Workspace")
    app.state.store, app.state.runner, app.state.library = store, runner, library
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.globals.update(classes=CLASSES, colour_for=colour_for, axes=AXES, max_objects=MAX_OBJECTS, max_name=MAX_NAME, download_gb=DOWNLOAD_GB,
                                 static_version=static_version())

    def page(request: Request, name: str, status_code: int = 200, **context) -> HTMLResponse:
        return templates.TemplateResponse(request, name, context, status_code=status_code)

    def load_run(run_id: str) -> dict:
        run = store.get_run(run_id) if RUN_ID.match(run_id) else None
        if run is None:
            raise HTTPException(404, "Run not found.")
        return run

    def load_sample(run_id: str, sample_id: str):
        sample = store.get_sample(run_id, sample_id) if SAMPLE_ID.match(sample_id) else None
        if sample is None:
            raise HTTPException(404, "Image not found.")
        return sample

    def open_for_review(run_id: str) -> dict:
        """Decisions can change only while the run is in review (not before it's generated, not once finalized)."""
        run = load_run(run_id)
        if run["status"] != "review":
            raise HTTPException(409, "This run is finalized: its decisions are locked." if run["status"] == "finalized"
                                else "This run has no images to review.")
        return run

    def progress_counts(run_id: str) -> dict:
        samples = store.list_samples(run_id)
        decisions = store.list_decisions(run_id)
        decided = [decisions[s.sample_id] for s in samples if s.sample_id in decisions and decisions[s.sample_id].accepted is not None]
        return {"total": len(samples), "decided": len(decided), "accepted": sum(1 for d in decided if d.accepted)}

    # ---------- runs ----------

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        rows = [{"run": run, **progress_counts(run["run_id"])} for run in store.list_runs()]
        return page(request, "dashboard.html", rows=rows)

    @app.post("/runs/{run_id}/delete")
    def delete_run(run_id: str):
        run = load_run(run_id)
        if run["status"] == "generating":
            raise HTTPException(409, "This run is still generating. Cancel it first.")
        store.delete_run(run_id)
        return RedirectResponse("/", status_code=303)

    @app.post("/runs/{run_id}/rename")
    async def rename_run(request: Request, run_id: str):
        """Any run, any time (even while generating or finalized): the name is only a label for you."""
        load_run(run_id)
        form = await request.form()
        name = clean_name(form.get("name", ""))
        if not name:
            raise HTTPException(422, f"Give the run a name (up to {MAX_NAME} characters).")
        store.rename_run(run_id, name)
        back = str(form.get("back", "/"))
        return RedirectResponse(back if back.startswith("/") and not back.startswith("//") else "/", status_code=303)

    @app.post("/runs/{run_id}/duplicate")
    def duplicate_run(run_id: str):
        """A copy of the dataset (images, boxes, labels, decisions) to edit separately; nothing is re-generated."""
        if load_run(run_id)["status"] not in ("review", "finalized"):
            raise HTTPException(409, "Only a generated run can be duplicated.")
        return RedirectResponse(f"/runs/{store.duplicate_run(run_id)}/review", status_code=303)

    # ---------- new run ----------

    @app.get("/runs/new", response_class=HTMLResponse)
    def new_run(request: Request, settings: str | None = None):
        """A blank form, or (Reuse settings) one filled in with an earlier run's settings."""
        values = {**load_run(settings)["config"].to_dict(), "name": ""} if settings else DEFAULTS  # a new run gets its own name
        return form_page(request, values, {})

    def form_page(request: Request, values: dict, errors: dict, status_code: int = 200) -> HTMLResponse:
        return page(request, "run_form.html", status_code=status_code, values=values, errors=errors,
                    blender=blender.status(), diffusion=diffusion.status())

    def check(data: dict):
        """parse_config plus what depends on this computer: Blender and the diffusion model must be set up."""
        config, errors = parse_config(data)
        if not blender.ready:
            errors = {**errors, "blender": "Blender isn't set up yet. Set it up above."}
        if not diffusion.ready:
            errors = {**errors, "diffusion": "The diffusion model isn't set up yet. Set it up above."}
        return config, errors

    @app.post("/runs")
    async def create_run(request: Request):
        data = form_to_dict(await request.form())
        config, errors = check(data)
        if errors:
            return form_page(request, data, errors, status_code=422)
        config = replace(config, seed=random.randint(0, MAX_SEED), name=config.name or f"Run {datetime.now():%Y-%m-%d %H:%M}")
        run_id = store.create_run(config)
        runner.start(run_id)
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.post("/api/config/check")
    async def check_config(request: Request):
        config, errors = check(form_to_dict(await request.form()))
        estimate = None
        if config is not None:
            to_make = library.to_make()
            estimate = f"Takes {describe_duration(estimate_seconds(config) + stage_seconds(to_make))}"
            if to_make:
                estimate += f", including {to_make} new texture(s) made first"
        return {"errors": errors, "estimate": estimate}

    @app.get("/api/blender/status")
    def blender_status():
        return blender.status()

    @app.post("/api/blender/setup")
    def blender_setup():
        blender.start_setup()
        return blender.status()

    @app.get("/api/diffusion/status")
    def diffusion_status():
        return diffusion.status()

    @app.post("/api/diffusion/setup")
    def diffusion_setup():
        diffusion.start_setup()
        return diffusion.status()

    # ---------- generation ----------

    @app.get("/runs/{run_id}", response_class=HTMLResponse)
    def run_page(request: Request, run_id: str):
        run = load_run(run_id)
        if run["status"] in ("review", "finalized"):
            return RedirectResponse(f"/runs/{run_id}/review", status_code=303)
        return page(request, "progress.html", run=run)

    @app.get("/api/runs/{run_id}/progress")
    def progress(run_id: str):
        run = load_run(run_id)
        return {"status": run["status"], "progress": run["progress"], "total": run["config"].samples, "message": run["message"]}

    @app.post("/runs/{run_id}/cancel")
    def cancel(run_id: str):
        load_run(run_id)
        runner.cancel(run_id)
        return RedirectResponse(f"/runs/{run_id}", status_code=303)

    @app.get("/runs/{run_id}/images/{sample_id}.png")
    def image(run_id: str, sample_id: str):
        # No database lookup: a gallery asks for dozens of images at once, and the IDs are checked by pattern.
        path = store.image_path(run_id, sample_id)
        if not RUN_ID.match(run_id) or not SAMPLE_ID.match(sample_id) or not path.is_file():
            raise HTTPException(404, "Image not found.")
        return FileResponse(path, media_type="image/png")

    # ---------- review ----------

    @app.get("/runs/{run_id}/review", response_class=HTMLResponse)
    def review(request: Request, run_id: str):
        return review_page(request, run_id)

    def review_page(request: Request, run_id: str, error: str | None = None, status_code: int = 200):
        run = load_run(run_id)
        if run["status"] not in ("review", "finalized"):
            return RedirectResponse(f"/runs/{run_id}", status_code=303)
        samples = store.list_samples(run_id)
        saved = store.list_decisions(run_id)
        decisions = {s.sample_id: saved.get(s.sample_id) or Decision(s.sample_id) for s in samples}
        first_open = next((s.sample_id for s in samples if decisions[s.sample_id].accepted is None), samples[0].sample_id if samples else None)
        return page(request, "review.html", status_code=status_code, run=run, samples=samples, decisions=decisions,
                    counts=progress_counts(run_id), first_open=first_open, error=error)

    @app.get("/runs/{run_id}/samples/{sample_id}", response_class=HTMLResponse)
    def sample_page(request: Request, run_id: str, sample_id: str):
        run = load_run(run_id)
        sample = load_sample(run_id, sample_id)
        ids = [s.sample_id for s in store.list_samples(run_id)]
        position = ids.index(sample_id)
        decision = store.get_decision(run_id, sample_id)
        used = [b.class_name for d in store.list_decisions(run_id).values() for b in d.added] + \
               [label for d in store.list_decisions(run_id).values() for label in d.labels.values()]
        return page(request, "sample.html", run=run, s=sample, decision=decision, final=decision.boxes(sample),
                    suggestions=list(dict.fromkeys(CLASSES + used)), position=position + 1, total=len(ids), counts=progress_counts(run_id),
                    prev_id=ids[position - 1] if position > 0 else None,
                    next_id=ids[position + 1] if position + 1 < len(ids) else None)

    @app.post("/api/runs/{run_id}/samples/{sample_id}/decision")
    async def decide(run_id: str, sample_id: str, request: Request):
        open_for_review(run_id)
        load_sample(run_id, sample_id)
        body = await _json(request)
        if not isinstance(body.get("accepted"), bool):
            return JSONResponse({"error": "Send {\"accepted\": true or false}."}, status_code=422)
        decision = store.get_decision(run_id, sample_id)
        store.save_decision(run_id, replace(decision, accepted=body["accepted"]))
        return progress_counts(run_id)

    @app.post("/api/runs/{run_id}/samples/{sample_id}/boxes")
    async def add_box(run_id: str, sample_id: str, request: Request):
        open_for_review(run_id)
        sample = load_sample(run_id, sample_id)
        box, error = _parse_box(await _json(request), sample.width, sample.height)
        if error:
            return JSONResponse({"error": error}, status_code=422)
        decision = store.get_decision(run_id, sample_id)
        store.save_decision(run_id, replace(decision, added=[*decision.added, box]))
        return {"added": [asdict(b) for b in store.get_decision(run_id, sample_id).added]}

    @app.delete("/api/runs/{run_id}/samples/{sample_id}/boxes/{number}")
    def remove_box(run_id: str, sample_id: str, number: int):
        open_for_review(run_id)
        load_sample(run_id, sample_id)
        decision = store.get_decision(run_id, sample_id)
        if not 0 <= number < len(decision.added):
            raise HTTPException(404, "No such box.")
        store.save_decision(run_id, replace(decision, added=[b for i, b in enumerate(decision.added) if i != number]))
        return {"added": [asdict(b) for b in store.get_decision(run_id, sample_id).added]}

    @app.post("/api/runs/{run_id}/samples/{sample_id}/labels")
    async def relabel(run_id: str, sample_id: str, request: Request):
        """Your own label for one box: {"box": "generated" or "added", "number": n, "label": "any text"}."""
        open_for_review(run_id)
        sample = load_sample(run_id, sample_id)
        body = await _json(request)
        label, error = _label(body.get("label"))
        if error:
            return JSONResponse({"error": error}, status_code=422)
        decision = store.get_decision(run_id, sample_id)
        number = body.get("number")
        if body.get("box") == "generated" and isinstance(number, int) and 0 <= number < len(sample.boxes):
            labels = {k: v for k, v in decision.labels.items() if k != number}
            if label != sample.boxes[number].class_name:  # back to the object's type: no label of your own
                labels[number] = label
            decision = replace(decision, labels=labels)
        elif body.get("box") == "added" and isinstance(number, int) and 0 <= number < len(decision.added):
            decision = replace(decision, added=[replace(b, class_name=label) if i == number else b for i, b in enumerate(decision.added)])
        else:
            raise HTTPException(404, "No such box.")
        store.save_decision(run_id, decision)
        return {"boxes": [asdict(b) for b in decision.boxes(sample)]}

    @app.post("/runs/{run_id}/finalize")
    def finalize(request: Request, run_id: str):
        open_for_review(run_id)
        counts = progress_counts(run_id)
        if counts["decided"] < counts["total"]:
            return review_page(request, run_id, error=f"Decide on every image first: {counts['total'] - counts['decided']} still open.",
                          status_code=422)
        store.set_status(run_id, "finalized")
        return RedirectResponse(f"/runs/{run_id}/review", status_code=303)

    @app.post("/runs/{run_id}/unlock")
    def unlock(run_id: str):
        """Back to review: decisions, boxes and labels can change again, and the export waits for the next Finalize."""
        if load_run(run_id)["status"] != "finalized":
            raise HTTPException(409, "Only a finalized run can be unlocked.")
        store.set_status(run_id, "review")
        return RedirectResponse(f"/runs/{run_id}/review", status_code=303)

    @app.get("/runs/{run_id}/export")
    def export(run_id: str):
        run = load_run(run_id)
        if run["status"] != "finalized":
            raise HTTPException(409, "Finalize the run first: review every image, then press Finalize.")
        filename = f"{_slug(run['config'].name)}.zip"
        return Response(build_export(store, run_id), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    return app


async def _json(request: Request) -> dict:
    try:
        body = await request.json()
    except ValueError:
        body = None
    return body if isinstance(body, dict) else {}


def _label(raw) -> tuple[str | None, str | None]:
    """Any text, with spaces tidied: labels are free, for whatever the downstream policy aligns them with."""
    label = " ".join(raw.split()) if isinstance(raw, str) else ""
    if not label:
        return None, "Type a label first."
    if len(label) > MAX_LABEL:
        return None, f"Keep the label under {MAX_LABEL} characters."
    return label, None


def _parse_box(body: dict, width: int, height: int) -> tuple[Box | None, str | None]:
    """A box you drew: a label (any text) and [xmin, ymin, xmax, ymax], inside the image."""
    label, error = _label(body.get("label"))
    if error:
        return None, error
    bbox = body.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox):
        return None, "The box must be [xmin, ymin, xmax, ymax]."
    xmin, ymin, xmax, ymax = (round(v) for v in bbox)
    xmin, xmax = max(0, min(xmin, xmax)), min(width, max(xmin, xmax))
    ymin, ymax = max(0, min(ymin, ymax)), min(height, max(ymin, ymax))
    if xmax - xmin < MIN_BOX_SIDE or ymax - ymin < MIN_BOX_SIDE:
        return None, "The box is too small: drag across the whole object."
    return Box(label, [xmin, ymin, xmax, ymax]), None


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "run"
