"""One run with the real Blender and the real diffusion model: two small images, one repainted by the realism pass and
wearing generated textures (made here, in fast mode, into a temporary library).

Skipped when either isn't set up on this computer. It takes about a minute, most of it loading the model twice. Everything
else is tested with the fake workers.
"""

import io
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import make_config
from PIL import Image

from workspace.blender import BlenderInstall
from workspace.diffusion import DiffusionInstall
from workspace.generator import Generator
from workspace.scene import build_job
from workspace.store import Store
from workspace.textures import TextureLibrary

blender, diffusion = BlenderInstall(), DiffusionInstall()
PROJECT_DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.mark.skipif(not blender.ready, reason="Blender isn't set up on this computer")
@pytest.mark.skipif(not diffusion.ready, reason="The diffusion model isn't downloaded on this computer")
def test_real_blender_and_diffusion(tmp_path):
    # A seed whose plan repaints sample 0 with generated textures, and leaves sample 1 a plain built-in render.
    seed = next(s for s in range(500)
                if [(scene["diffusion"] is not None, scene["textures"] is not None)
                    for scene in build_job(make_config(samples=2, seed=s, high=3))["scenes"]] == [(True, True), (False, False)])
    config = make_config(samples=2, seed=seed, high=3)
    library = TextureLibrary(Store(tmp_path / "data"))
    # Start from this project's library minus one swatch, so the texture stage makes exactly one real swatch.
    project = TextureLibrary(Store(PROJECT_DATA))
    for texture in project.all()[1:]:
        if texture.status == "kept" and project.path(texture.texture_id).is_file():
            shutil.copy(project.path(texture.texture_id), library.path(texture.texture_id))
            library.store.add_texture(texture)
    assert library.to_make() >= 1
    generator = Generator(config, lambda job, out: blender.command(str(job), str(out)), diffusion.command, library, diffusion.texture_command)
    try:
        diffused, plain = generator.render(0), generator.render(1)
    finally:
        generator.close()
    for sample in (diffused, plain):
        pixels = np.asarray(Image.open(io.BytesIO(sample.png)).convert("RGB"), dtype=float)
        assert pixels.shape == (240, 320, 3) and pixels.std() > 5  # a real picture, not a blank or black frame
        assert sample.boxes and all(0 < b.visible <= 1 for b in sample.boxes)
    assert diffused.meta["diffused"] and not plain.meta["diffused"]
    assert 0 <= diffused.params.get("outline_kept", 100) <= 100
    assert all(t.status == "kept" for t in library.all())
    assert "textures" in diffused.params and "textures" not in plain.params
