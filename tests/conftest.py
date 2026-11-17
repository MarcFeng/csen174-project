import sys
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from workspace.app import create_app
from workspace.blender import BlenderInstall
from workspace.config import parse_config
from workspace.diffusion import DiffusionInstall
from workspace.generator import Generator
from workspace.store import Store
from workspace.textures import TextureLibrary

FAKE_BLENDER = Path(__file__).with_name("fake_blender_worker.py")
FAKE_DIFFUSION = Path(__file__).with_name("fake_diffusion_worker.py")


def make_config(samples: int = 8, low: int = 2, high: int = 4, width: int = 320, height: int = 240, seed: int = 42, edge_cases=None):
    config, errors = parse_config({"samples": samples, "objects": {"min": low, "max": high}, "edge_cases": edge_cases or {},
                                   "image": {"width": width, "height": height}, "seed": seed, "name": "Test run"})
    assert not errors, errors
    return config


def form_data(**overrides) -> dict:
    """What the browser submits from the New run form."""
    return {"samples": "6", "min_objects": "2", "max_objects": "3", "image_width": "320", "image_height": "240", **overrides}


class FakeBlender(BlenderInstall):
    """A Blender install that runs fake_blender_worker.py instead of Blender. `is_ready` switches it on and off."""

    def __init__(self, install_dir, is_ready: bool = True):
        super().__init__(install_dir, launcher=sys.executable)
        self.is_ready = is_ready

    @property
    def ready(self) -> bool:
        return self.is_ready

    def command(self, *worker_args: str) -> list[str]:
        return [sys.executable, str(FAKE_BLENDER), *worker_args]


class FakeDiffusion(DiffusionInstall):
    """A diffusion install that runs fake_diffusion_worker.py instead of Stable Diffusion."""

    def __init__(self, is_ready: bool = True):
        super().__init__()
        self.is_ready = is_ready

    @property
    def ready(self) -> bool:
        return self.is_ready

    def status(self) -> dict:
        state = "ready" if self.is_ready else "missing"
        return {"state": state, "ready": self.is_ready, "message": f"Fake diffusion ({state}).", "log": []}

    def start_setup(self) -> bool:
        return False

    def command(self, job, blender_out, out) -> list[str]:
        return [sys.executable, str(FAKE_DIFFUSION), str(job), str(blender_out), str(out)]

    def texture_command(self, job, out) -> list[str]:
        return [sys.executable, str(FAKE_DIFFUSION), "--textures", str(job), str(out)]


def fake_generator(config, library: TextureLibrary | None = None) -> Generator:
    """A generator with fake workers. Without a library, one in a new temporary folder."""
    diffusion = FakeDiffusion()
    library = library or TextureLibrary(Store(tempfile.mkdtemp(prefix="sdw-test-")))
    return Generator(config, lambda job, out: [sys.executable, str(FAKE_BLENDER), str(job), str(out)],
                     diffusion.command, library, diffusion.texture_command)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "data")


@pytest.fixture
def library(store):
    return TextureLibrary(store)


@pytest.fixture
def blender(tmp_path):
    return FakeBlender(tmp_path / "blender")


@pytest.fixture
def diffusion():
    return FakeDiffusion()


@pytest.fixture
def client(tmp_path, blender, diffusion):
    # background=False: generation finishes before the request returns, so tests need no waiting.
    return TestClient(create_app(tmp_path / "data", background=False, blender=blender, diffusion=diffusion))


@pytest.fixture
def run_id(client):
    """A finished run (6 images, about half repainted) created through the web form, ready for review."""
    response = client.post("/runs", data=form_data(), follow_redirects=False)
    assert response.status_code == 303, response.text
    return response.headers["location"].rsplit("/", 1)[-1]
