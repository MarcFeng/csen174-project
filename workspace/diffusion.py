"""The diffusion model (the realism pass and generated textures): whether it can run here, and its one-time set-up (downloading the models).

The pass itself runs in its own process (diffusion_worker.py), started by the
Generator, so the web app never imports torch. Here we only check that the
Python packages exist and the model files are in the Hugging Face cache
(~/.cache/huggingface), and download what's missing.
"""

import importlib.util
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path

WORKER = Path(__file__).with_name("diffusion_worker.py")
MODELS = {  # repository: the files it needs (fp16 weights only; no safety checker)
    "stable-diffusion-v1-5/stable-diffusion-v1-5": [
        "model_index.json", "scheduler/scheduler_config.json", "feature_extractor/preprocessor_config.json",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.json",
        "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
    ],
    "lllyasviel/control_v11f1p_sd15_depth": ["config.json", "diffusion_pytorch_model.fp16.safetensors"],
    "latent-consistency/lcm-lora-sdv1-5": ["pytorch_lora_weights.safetensors"],
}
DOWNLOAD_GB = 2.8  # measured: SD 1.5 fp16 without the safety checker, depth ControlNet fp16, LCM LoRA
PACKAGES = ("torch", "diffusers", "transformers", "accelerate", "peft", "huggingface_hub")


class DiffusionInstall:
    def __init__(self, python: str = sys.executable):
        self.python = python
        self.setting_up = False
        self.failed = ""
        self.log: deque[str] = deque(maxlen=12)
        self._lock = threading.Lock()

    @property
    def missing_packages(self) -> list[str]:
        return [name for name in PACKAGES if importlib.util.find_spec(name) is None]

    @property
    def missing_files(self) -> list[str]:
        from huggingface_hub import try_to_load_from_cache

        return [f"{repo}/{name}" for repo, names in MODELS.items() for name in names
                if not isinstance(try_to_load_from_cache(repo, name), str)]

    @property
    def ready(self) -> bool:
        return not self.setting_up and not self.missing_packages and not self.missing_files

    def status(self) -> dict:
        if self.missing_packages:
            state = "no_packages"
            message = ("The diffusion packages aren't installed (missing: " + ", ".join(self.missing_packages) + "). "
                       "Run: python -m pip install -r requirements-diffusion.txt")
        elif self.setting_up:
            state, message = "setting_up", self.log[-1] if self.log else "Starting set-up…"
        elif not self.missing_files:
            state, message = "ready", "Stable Diffusion 1.5 with the depth ControlNet is ready."
        elif self.failed:
            state, message = "failed", self.failed
        else:
            state, message = "missing", "The diffusion models aren't downloaded yet."
        return {"state": state, "ready": state == "ready", "message": message, "log": list(self.log)}

    def command(self, job: Path, blender_out: Path, out: Path) -> list[str]:
        return [self.python, str(WORKER), str(job), str(blender_out), str(out)]

    def texture_command(self, job: Path, out: Path) -> list[str]:
        """Generated textures (Phase 4): text to image with Stable Diffusion 1.5 only (no ControlNet needed)."""
        return [self.python, str(WORKER), "--textures", str(job), str(out)]

    def start_setup(self) -> bool:
        """Download the models in the background. False if it's already running or there's nothing to do."""
        with self._lock:
            if self.setting_up or self.missing_packages or not self.missing_files:
                return False
            self.setting_up, self.failed = True, ""
            self.log.clear()
        threading.Thread(target=self._setup, daemon=True, name="diffusion-setup").start()
        return True

    def _setup(self) -> None:
        try:
            from huggingface_hub import snapshot_download

            for number, (repo, names) in enumerate(MODELS.items(), start=1):
                self.log.append(f"Downloading model {number} of {len(MODELS)}: {repo} (about {DOWNLOAD_GB:g} GB in all)…")
                snapshot_download(repo, allow_patterns=names)
            self.log.append("Checking that the model loads…")
            output = subprocess.run([self.python, str(WORKER), "--check"], capture_output=True, text=True, timeout=900)
            if "DIFFUSION_READY" not in output.stdout:
                tail = (output.stdout + output.stderr).strip().splitlines()[-3:]
                raise RuntimeError("The model didn't load: " + " / ".join(tail))
            self.log.append("The diffusion model is ready.")
        except Exception as error:  # shown on the New run page
            self.failed = f"Set-up failed: {error}"
        finally:
            self.setting_up = False
