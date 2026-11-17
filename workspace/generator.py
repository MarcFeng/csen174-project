"""The generator: Blender renders every planned scene, the diffusion worker repaints the chosen ones,
and the simulated camera adds sensor effects. render(index) returns one finished sample.

On the first render(index) call:
1. if the run uses generated textures the library doesn't have yet, the diffusion worker makes
   them first (the texture stage), with the GPU to itself;
2. then Blender and the realism pass start side by side, each in its own process: Blender
   writes raw files for every scene into one folder, and the diffusion worker picks up the
   ones it should repaint as soon as Blender finishes them.
render(index) waits for sample `index` (and its repainted version, if any), then checks the
repainted one for drift, applies the camera, and cleans up.
"""

import atexit
import io
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image

from workspace.camera import DRIFT_HINT, apply_sensor, outline_kept
from workspace.models import Box, RenderedSample, RunConfig
from workspace.runner import describe_duration
from workspace.scene import DIFFUSION_STEPS, build_job, object_pool
from workspace.textures import SIZE, STEPS, Texture, TextureLibrary, stage_seconds

STALL_SECONDS = 600  # no new sample for this long means a worker is stuck


class RenderError(RuntimeError):
    """A worker stopped before finishing the run."""


class Worker:
    """One worker process with its own log, in its own process group so stop() ends everything it started."""

    def __init__(self, name: str, log_name: str, command: list[str], folder: Path):
        self.name = name
        self.log_path = folder / f"{log_name}.log"
        with open(self.log_path, "wb") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                            cwd=folder, start_new_session=True)

    def wait_for(self, path: Path, what: str) -> None:
        waited = time.monotonic()
        while not path.exists():
            if self.process.poll() is not None and not path.exists():
                raise RenderError(f"{self.name} stopped before {what}.\n{self.log_tail()}".strip())
            if time.monotonic() - waited > STALL_SECONDS:
                self.stop()
                raise RenderError(f"{self.name} made no progress for {STALL_SECONDS // 60} minutes.\n{self.log_tail()}".strip())
            time.sleep(0.05)

    def stop(self) -> None:
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass  # it already exited (macOS reports a just-exited group as PermissionError)
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)

    def log_tail(self, lines: int = 6) -> str:
        if not self.log_path.exists():
            return ""
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        useful = [line for line in text.splitlines() if line.strip() and "Fra:" not in line and "%|" not in line]
        return "\n".join(useful[-lines:])


_RUNNING: set["Generator"] = set()


@atexit.register
def _stop_all() -> None:
    """Don't leave Blender or the diffusion model running in the background when the app quits."""
    for generator in list(_RUNNING):
        generator.close()


def make_textures(library: TextureLibrary, textures: list[Texture], command, folder: Path, on_progress=None, on_worker=None) -> None:
    """Paint pending swatches in one diffusion worker process, adding each to the library as it lands.
    `command(job, out)` gives the worker command line; `on_worker(worker)` lets the caller stop it (Cancel)."""
    out = folder / "textures"
    out.mkdir(parents=True, exist_ok=True)
    job = {"fast": True, "steps": STEPS, "size": SIZE,
           "items": [{"id": t.texture_id, "prompt": t.prompt, "seed": t.seed} for t in textures]}
    path = folder / "textures.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    worker = Worker("The diffusion model", "textures", command(path, out), folder)
    if on_worker:
        on_worker(worker)
    seconds = []
    for done, texture in enumerate(textures, start=1):
        info_path = out / f"{texture.texture_id}.json"
        worker.wait_for(info_path, f"making texture {texture.texture_id}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        library.add_made(texture, out / f"{texture.texture_id}.png", info)
        seconds.append(info.get("seconds") or 0.0)
        if on_progress:
            each = sum(seconds[1:]) / (len(seconds) - 1) if len(seconds) > 1 else seconds[0]  # the first one warms up
            left = each * (len(textures) - done)
            on_progress(f"Making textures: {done} of {len(textures)} done · {each:.1f} s each"
                        + (f" · {describe_duration(left)} left" if done < len(textures) else " · starting Blender…"))
    try:
        worker.process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        worker.stop()


class Generator:
    def __init__(self, config: RunConfig, blender_command, diffusion_command, library: TextureLibrary, texture_command=None):
        """`blender_command(job, out)`, `diffusion_command(job, blender_out, out)` and `texture_command(job, out)` give the
        worker command lines (tests pass fake workers). Without a texture command, every generated texture the run
        uses must already be in the library."""
        self.config = config
        self.blender_command = blender_command
        self.diffusion_command = diffusion_command
        self.texture_command = texture_command
        self.library = library
        self.job = build_job(config)
        self.pool = object_pool(config)
        self.diffused = [s["index"] for s in self.job["scenes"] if s["diffusion"]]
        if self.diffused and diffusion_command is None:
            raise RenderError("This run needs the realism pass, but the diffusion model isn't available.")
        # The swatch for every slot of every surface; pending ones are made by the texture stage.
        uses_textures = any(s["textures"] for s in self.job["scenes"])
        self.textures: dict[str, list[Texture]] = library.resolve() if uses_textures else {}
        if self.to_make and texture_command is None:
            raise RenderError("This run needs new textures, but the diffusion model isn't available.")
        self.on_progress = None  # set by the runner: shows the texture stage's progress
        self._dir: Path | None = None
        self._blender: Worker | None = None
        self._diffusion: Worker | None = None
        self._texture_worker: Worker | None = None

    @property
    def to_make(self) -> list[Texture]:
        return [t for slots in self.textures.values() for t in slots if t.status == "pending"]

    @property
    def starting_message(self) -> str:
        message = "Starting Blender… (the very first run on this computer also prepares the GPU: about 2 minutes)"
        if self.to_make:
            message = (f"Making {len(self.to_make)} new texture(s) for the library first "
                       f"({describe_duration(stage_seconds(len(self.to_make)))}, loading the model included). Blender starts after that.")
        if self.diffused:
            message += " The diffusion model loads alongside Blender (about 20 s)."
        return message

    def render(self, index: int) -> RenderedSample:
        if self._blender is None:
            self._start()
        scene = self.job["scenes"][index]
        stem = self._dir / "blender" / f"sample_{index:04d}"
        self._blender.wait_for(stem.with_suffix(".json"), f"sample {index}")
        info = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        w, h = self.config.image_width, self.config.image_height
        rendered = Image.frombytes("RGB", (w, h), stem.with_suffix(".rgb").read_bytes())
        ids = Image.frombytes("L", (w, h), stem.with_suffix(".ids").read_bytes())

        repainted = None
        if scene["diffusion"]:
            path = self._dir / "diffused" / f"sample_{index:04d}.png"
            self._diffusion.wait_for(path, f"repainting sample {index}")
            with Image.open(path) as image:
                repainted = image.convert("RGB")
            path.unlink(missing_ok=True)
        for suffix in (".rgb", ".ids", ".depth", ".json"):
            stem.with_suffix(suffix).unlink(missing_ok=True)
        return self._finish(scene, info, rendered, ids, repainted)

    def stop(self) -> None:
        """Stop every worker now (used by Cancel). render() then raises RenderError."""
        for worker in (self._texture_worker, self._blender, self._diffusion):
            if worker is not None:
                worker.stop()

    def close(self) -> None:
        self.stop()
        _RUNNING.discard(self)
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def log_tail(self, lines: int = 6) -> str:
        """The last lines of whichever worker stopped first (Blender if both are still running)."""
        workers = [w for w in (self._blender, self._diffusion, self._texture_worker) if w is not None]
        stopped = [w for w in workers if w.process.poll() not in (None, 0)]
        return (stopped or workers)[0].log_tail(lines) if workers else ""

    # ---------- internals ----------

    def _start(self) -> None:
        self._dir = Path(tempfile.mkdtemp(prefix="sdw-run-"))
        _RUNNING.add(self)
        for folder in ("blender", "diffused"):
            (self._dir / folder).mkdir()
        if self.textures:
            self._make_textures()
            self.job["textures"] = {surface: [{"path": str(self.library.path(t.texture_id)), "gain": round(t.gain, 4)} for t in slots]
                                    for surface, slots in self.textures.items()}
        job_path = self._dir / "job.json"
        job_path.write_text(json.dumps(self.job), encoding="utf-8")
        self._blender = Worker("Blender", "blender", self.blender_command(job_path, self._dir / "blender"), self._dir)
        if self.diffused:
            items = [{"index": s["index"], **s["diffusion"]} for s in self.job["scenes"] if s["diffusion"]]
            diffusion_job = {"width": self.config.image_width, "height": self.config.image_height,
                             "fast": True, "steps": DIFFUSION_STEPS, "items": items}
            path = self._dir / "diffusion.json"
            path.write_text(json.dumps(diffusion_job), encoding="utf-8")
            self._diffusion = Worker("The diffusion model", "diffusion", self.diffusion_command(path, self._dir / "blender", self._dir / "diffused"), self._dir)

    def _make_textures(self) -> None:
        """The texture stage: before Blender starts, so the diffusion model has the GPU to itself. One batch at a time
        across the app (another run may be making swatches too)."""
        with self.library.lock:
            current = {t.texture_id: t for t in self.library.all()}
            for slots in self.textures.values():
                for i, texture in enumerate(slots):
                    slots[i] = current.get(texture.texture_id, texture)  # another run may have made it meanwhile
            if self.to_make:
                make_textures(self.library, self.to_make, self.texture_command, self._dir, self.on_progress,
                              on_worker=lambda worker: setattr(self, "_texture_worker", worker))
        if any(t.status != "kept" for slots in self.textures.values() for t in slots):
            raise RenderError("A texture this run uses was not made. Start the run again.")

    def _texture_ids(self, scene: dict) -> dict | None:
        """Which swatch each surface wore (part of the record of how the image was made)."""
        plan = scene["textures"]
        if not plan:
            return None
        used = {s: self.textures[s][plan[s]["slot"]].texture_id for s in ("table", "wall", "floor")}
        used["finish"] = [self.textures["finish"][spec["slot"]].texture_id if spec and shown["present"] else None
                          for spec, shown in zip(plan["finish"], scene["objects"])]
        return used

    def _finish(self, scene: dict, info: dict, rendered: Image.Image, ids: Image.Image, repainted: Image.Image | None) -> RenderedSample:
        # One box per object with at least one visible pixel; an absent or completely hidden object gets none.
        boxes, relabel = [], [0] * 256
        for k, (model, seen, spec) in enumerate(zip(self.pool, info["objects"], scene["objects"]), start=1):
            if spec["present"] and seen["pixels"] > 0:
                boxes.append(Box(model, seen["bbox"], seen["visible"]))
                relabel[k] = len(boxes)
        image = apply_sensor(repainted or rendered, scene["sensor"])
        params = dict(scene["params"])
        meta = {**scene["info"], "diffused": repainted is not None}
        if repainted is not None:
            mask = ids.point(relabel)  # mask values now point at boxes: k = boxes[k - 1]
            kept = [k for k in outline_kept(rendered, repainted, mask, len(boxes)) if k is not None]
            if kept:
                params["outline_kept"] = min(kept)
            meta.update(strength=scene["diffusion"]["strength"], drift=bool(kept) and min(kept) < DRIFT_HINT)
        textures = self._texture_ids(scene)
        if textures:
            params["textures"] = textures
        return RenderedSample(_png(image), boxes, params, meta)


def _png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
