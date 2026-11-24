# Synthetic Data Workspace: Lab 8 MVP

**Project description:** A browser app that generates labelled training images of tabletop objects for robot vision, focused on **edge cases** (clutter, occlusion, odd viewpoints, textures, harsh lighting, sensor noise). A human keeps only the images where every object is where its label says, and exports them as a training set.

**What it does:**

- **Generate:** scenes are rendered in 3D with Blender, so every box is exact. Each image gets a random mix of objects (mug, bowl, box, bottle, can, plate) in random colours. Stable Diffusion paints seamless textures for the table, room and objects, and repaints half the images to look more like photos. A simulated camera adds sensor noise.
- **Vary:** six edge-case sliders, from Typical to Extreme, set how hard each axis is on average; every image draws its own strength around that.
- **Review:** accept or reject each image, draw a box for an object the labels missed, and rename any label in free text. **Finalize** locks the decisions.
- **Export:** a zip of the accepted images and a COCO file with each object's box and label.

## Run the code

You need **Python 3.10 or newer**.

```bash
cd lab8_mvp
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m workspace                    # opens http://127.0.0.1:8000 in your browser
```

- If port 8000 is busy, add `--port 8001`. Add `--no-browser` to skip opening a tab. Stop the app with Ctrl+C.
- Run the tests with `python -m pytest -q` (71 tests, about 40 s). They use stand-in workers, so they need neither Blender nor a GPU; the one test that uses the real Blender and diffusion model is skipped without them.

**No 3D software or GPU is needed to use the app:** `data/` already holds **three generated runs**, so you can review, label, finalize and export right away. Generating *new* images requires Blender and the diffusion model (see the last section).

## What to try

1. **Runs** (the home page) lists the three sample runs:
   - **Extreme Case - Occlusion** (8 images): occlusion at Extreme, every other axis at Typical;
   - **Extreme Case - Lighting** (8 images): lighting at Extreme, the rest Typical;
   - **All Extreme** (12 images, 1280 × 640, 6–8 objects each): every axis at Extreme.
2. Open **All Extreme**. The grid shows every image with its boxes. Click **✓** or **✕** under an image to accept or reject it.
3. Click an image to open it large:
   - **A** accepts, **R** rejects (both move to the next image), **← →** move without deciding;
   - to add a missing box: type a label under *Label for a new box*, then **drag across the object**;
   - to rename a label: edit it in the *Boxes and labels* list and press Enter (any text, e.g. "chipped red mug").
4. Back on the run, once every image is decided, click **Finalize**, then **Export** to download the dataset. **Unlock to edit** reopens the run.
5. On **Runs**, try **Rename**, **Duplicate** (a copy of the run's images, labels and decisions to edit separately), **Reuse settings** and **Delete**.
6. **New run** shows the settings: name, images, objects per image, image size, and the six sliders. **Generate** stays disabled until Blender and the diffusion model are set up.

Your decisions are saved in `data/`. To start over with the untouched sample runs, unzip the project again.

## Main functionality

| Step | Page | What it does |
|---|---|---|
| Configure | New run | Optional name, number of images, objects per image (min–max), image size, one slider per edge-case axis (Typical → Extreme); a time estimate |
| Generate | Progress | Generated textures first (if any are missing), then Blender and the diffusion model side by side in their own processes; live progress, time left, Cancel |
| Review | Run → image | Accept / reject per image (grid or keyboard), draw missing boxes, rename any label; a "may have moved" tag where the realism pass may have shifted an object |
| Finalize | Run | Locks decisions, boxes and labels; Unlock reopens |
| Export | Run or Runs → Export | `images/` (accepted images) + `annotations.json` (COCO: box `[x, y, width, height]` and label per object) |
| Manage | Runs | Rename, Duplicate, Reuse settings, Delete |

## Code structure

The pipeline **ConfigImporter → Generator → Validator → Exporter** maps onto these modules in `workspace/`:

| Pipeline stage | Modules |
|---|---|
| Config | `config.py`, `models.py`, `axes.py` |
| Generator | `generator.py`, with `scene.py`, `textures.py`, `blender_worker.py`, `diffusion_worker.py` and `camera.py` |
| Validator | your review in the web app (`app.py`), stored by `store.py` |
| Exporter | `exporter.py` |

```
workspace/
  __main__.py          `python -m workspace`: starts the web server
  app.py               FastAPI routes: pages and JSON endpoints
  config.py            the New run form → a validated RunConfig, with per-field errors
  models.py, axes.py   data classes; the six edge-case axes and their Typical / Extreme values
  scene.py             plans every image in plain Python (objects, colours, camera, lights, noise): same seed, same images
  textures.py          the texture library: which swatches a run needs, prompts
  generator.py         runs the texture stage, then the Blender and diffusion workers side by side
  blender_worker.py    runs inside Blender (via BlenderProc): builds and renders each scene, measures boxes
  diffusion_worker.py  Stable Diffusion 1.5: seamless textures, and the depth-guided realism repaint
  camera.py            simulated camera (grain, blur, exposure, JPEG) and the drift check
  store.py, runner.py  SQLite + image files; background generation with progress and cancel
  exporter.py          the export zip (images + COCO)
  blender.py, diffusion.py   one-time set-up of Blender and the diffusion model
  templates/, static/  server-rendered pages, one stylesheet, two small scripts
tests/                 71 pytest tests; stand-in Blender and diffusion workers keep them fast
data/                  the three sample runs and the texture library (SQLite database + PNG images)
```

## Optional: installation for live generation

Tested on macOS with Apple silicon only. A new run needs **both** of these.

1. **Blender:** `python -m pip install -r requirements-blender.txt`. Then, in the app, go to **New run** and click **Set up Blender**: a one-time download of about 400 MB (1.4 GB on disk, in `~/blender`). The very first render on a computer takes about 2 minutes longer while the GPU shaders compile.
2. **Diffusion model:** `python -m pip install -r requirements-diffusion.txt` (it installs PyTorch). Then click **Set up diffusion**: a one-time download of about 2.8 GB.

On an M1 Pro, a 640 × 480 image takes about 3 s in Blender and 7–11 s through the realism pass (the two run side by side); 8 images take about a minute. The first run also paints the 19 texture swatches if `data/textures` is missing (about 2 minutes).
