# Diffusion worker for the Synthetic Data Workspace: the realism pass, and generated textures.
#
# Realism pass: it repaints Blender renders with Stable Diffusion 1.5 (image-to-image), guided
# by a depth ControlNet so the 3D layout stays where Blender put it.
# Textures (Phase 4): it paints seamless swatches from text (text-to-image), with every
# convolution in the UNet and the VAE padded circularly, so the left edge continues the right.
#
# It runs as its own process, next to the Blender worker (or before it, for textures), and
# must not import the workspace package (so the web app never loads torch):
#
#     python workspace/diffusion_worker.py <job.json> <blender_out_dir> <out_dir>
#     python workspace/diffusion_worker.py --textures <job.json> <out_dir>
#     python workspace/diffusion_worker.py --check
#
# Realism pass: for each job item, in order, it waits until Blender has finished that sample
# (sample_0007.json appears in blender_out_dir), reads the raw render and depth,
# and writes out_dir/sample_0007.png (atomically, so the app never reads half a file).
# Textures: for each item it writes out_dir/<id>.png, then out_dir/<id>.json (seed, seconds) last.
#
# On a Mac, attention is sliced (faster, and much less swapping at large sizes). At some image sizes sliced
# attention overflows in half precision and the result is all black (NaN): measured at 480 x 360 and 480 x 480,
# every time in a fresh worker. When that happens the worker turns slicing off for the rest of its run and
# paints the image again (see unsliced_if_black).
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

SD_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEPTH_CONTROLNET = "lllyasviel/control_v11f1p_sd15_depth"
FAST_LORA = "latent-consistency/lcm-lora-sdv1-5"
MAX_SIDE = 768  # SD 1.5 works best around 512-768 px; bigger images are diffused smaller and scaled back up
SLICING = {"on": False}  # whether attention slicing is on in this process (see load_pipeline, unsliced_if_black)


class BlackImage(RuntimeError):
    """The diffusion model produced an all-black image (half precision overflowed into NaN)."""

    def __init__(self):
        super().__init__("The diffusion model produced a black image.")


def main() -> None:
    if "--check" in sys.argv:
        pipe, device = load_pipeline(fast=True)
        print("DIFFUSION_READY", device, flush=True)
        return
    if "--textures" in sys.argv:
        make_textures(sys.argv[-2], sys.argv[-1])
        return

    job_path, blender_dir, out_dir = sys.argv[-3], sys.argv[-2], sys.argv[-1]
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    started = time.time()
    pipe, device = load_pipeline(job["fast"])
    print(f"DIFFUSION_LOADED {device} {time.time() - started:.1f}s", flush=True)

    width, height = job["width"], job["height"]
    work = working_size(width, height)
    for item in job["items"]:
        stem = os.path.join(blender_dir, f"sample_{item['index']:04d}")
        while not os.path.exists(stem + ".json"):
            time.sleep(0.05)
        started = time.time()
        rgb = Image.frombytes("RGB", (width, height), read(stem + ".rgb"))
        depth = np.frombuffer(read(stem + ".depth"), dtype=np.float32).reshape(height, width)
        image, control = rgb.resize(work, Image.Resampling.LANCZOS), depth_image(depth).resize(work, Image.Resampling.BILINEAR)
        result = unsliced_if_black(pipe, lambda: repaint(pipe, job, item, image, control))
        if result.size != (width, height):
            result = result.resize((width, height), Image.Resampling.LANCZOS)
        target = os.path.join(out_dir, f"sample_{item['index']:04d}.png")
        result.save(target + ".tmp.png")
        os.replace(target + ".tmp.png", target)
        print(f"DIFFUSION_SAMPLE {item['index']} {time.time() - started:.2f}s", flush=True)


def make_textures(job_path: str, out_dir: str) -> None:
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)
    started = time.time()
    pipe, device = load_pipeline(job["fast"], textures=True)
    seamless(pipe)
    print(f"TEXTURES_LOADED {device} {time.time() - started:.1f}s", flush=True)
    for item in job["items"]:
        started = time.time()
        image = unsliced_if_black(pipe, lambda: paint_texture(pipe, job, item, item["seed"]))
        target = os.path.join(out_dir, item["id"])
        image.save(target + ".tmp.png")
        os.replace(target + ".tmp.png", target + ".png")
        info = {"seed": item["seed"], "seconds": round(time.time() - started, 2)}
        with open(target + ".tmp.json", "w", encoding="utf-8") as f:
            json.dump(info, f)
        os.replace(target + ".tmp.json", target + ".json")
        print(f"TEXTURE_DONE {item['id']} {info['seconds']:.2f}s", flush=True)


def paint_texture(pipe, job: dict, item: dict, seed: int) -> Image.Image:
    import torch

    generator = torch.Generator("cpu").manual_seed(seed)
    options = {"guidance_scale": 1.0} if job["fast"] else {"guidance_scale": 7.0, "negative_prompt": item.get("negative", "")}
    image = pipe(prompt=item["prompt"], width=job["size"], height=job["size"], num_inference_steps=job["steps"],
                 generator=generator, **options).images[0]
    if np.asarray(image).max() == 0:  # half precision can overflow into a black image on some GPUs
        raise BlackImage()
    return image


def unsliced_if_black(pipe, paint):
    """paint() once; if it comes out black while attention is sliced, turn slicing off for the rest of this process
    (the size that overflowed would overflow again) and paint again. Black without slicing is a real failure."""
    try:
        return paint()
    except BlackImage:
        if not SLICING["on"]:
            raise
        pipe.disable_attention_slicing()
        SLICING["on"] = False
        print("DIFFUSION_SLICING_OFF: a black image with sliced attention; painting again without it", flush=True)
        return paint()


def seamless(pipe) -> None:
    """Pad every convolution circularly: each layer sees the far edge as its neighbour, so the result tiles."""
    import torch

    for model in (pipe.unet, pipe.vae):
        for module in model.modules():
            if isinstance(module, torch.nn.Conv2d):
                module.padding_mode = "circular"


def load_pipeline(fast: bool, textures: bool = False):
    import torch
    from diffusers import (ControlNetModel, DPMSolverMultistepScheduler, LCMScheduler, StableDiffusionControlNetImg2ImgPipeline,
                           StableDiffusionPipeline)

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if device == "cpu" else torch.float16
    common = {"torch_dtype": dtype, "variant": "fp16", "local_files_only": True,
              "safety_checker": None, "feature_extractor": None, "requires_safety_checker": False}
    if textures:  # text to image: nothing to follow, so no ControlNet
        pipe = StableDiffusionPipeline.from_pretrained(SD_MODEL, **common)
    else:
        controlnet = ControlNetModel.from_pretrained(DEPTH_CONTROLNET, torch_dtype=dtype, variant="fp16", local_files_only=True)
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(SD_MODEL, controlnet=controlnet, **common)
    if fast:  # LCM: a few steps instead of 20+, at some cost in detail
        pipe.load_lora_weights(FAST_LORA, weight_name="pytorch_lora_weights.safetensors", local_files_only=True)
        pipe.fuse_lora()
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    else:
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.to(device)
    if device == "mps":
        # Measured on a 16 GB M1 Pro: 8-9 s per image instead of 12-29 s, because the GPU shares memory with
        # everything else and smaller attention blocks avoid swapping (also diffusers' advice for Macs).
        # Sliced attention overflows in half precision (NaN -> black images), so its scores are computed in fp32.
        from diffusers.models.attention_processor import Attention

        pipe.enable_attention_slicing()
        SLICING["on"] = True
        controlnet = pipe.controlnet.modules() if getattr(pipe, "controlnet", None) is not None else []
        for module in [*pipe.unet.modules(), *controlnet, *pipe.vae.modules()]:
            if isinstance(module, Attention):
                module.upcast_attention = module.upcast_softmax = True
    pipe.set_progress_bar_config(disable=True)
    return pipe, device


def repaint(pipe, job: dict, item: dict, image: Image.Image, control: Image.Image) -> Image.Image:
    import torch

    strength = item["strength"]
    # Image-to-image runs only the last `strength` share of the steps, so ask for more to get job["steps"] real ones.
    steps = max(job["steps"], math.ceil(job["steps"] / strength))
    generator = torch.Generator("cpu").manual_seed(item["seed"])
    options = {"guidance_scale": 1.0} if job["fast"] else {"guidance_scale": 6.0, "negative_prompt": item["negative"]}
    result = pipe(
        prompt=item["prompt"], image=image, control_image=control, strength=strength, num_inference_steps=steps,
        controlnet_conditioning_scale=1.0, generator=generator, **options,
    ).images[0]
    if np.asarray(result).max() == 0:  # half precision can overflow into a black image on some GPUs
        raise BlackImage()
    return result


def depth_image(depth: np.ndarray) -> Image.Image:
    """Blender's depth (metres) as the near-is-bright image the depth ControlNet was trained on."""
    finite = np.isfinite(depth) & (depth > 0) & (depth < 1e4)
    far = float(np.percentile(depth[finite], 99)) if finite.any() else 10.0
    inverse = 1.0 / np.clip(np.where(finite, depth, far), 1e-3, far)
    low, high = 1.0 / far, float(inverse.max())
    scaled = np.clip((inverse - low) / max(high - low, 1e-6), 0, 1)
    grey = (255 * scaled).astype(np.uint8)
    return Image.fromarray(np.stack([grey] * 3, axis=-1))


def working_size(width: int, height: int) -> tuple[int, int]:
    """The size to diffuse at: at most MAX_SIDE on the long side, both sides multiples of 8."""
    scale = min(1.0, MAX_SIDE / max(width, height))
    return max(64, round(width * scale / 8) * 8), max(64, round(height * scale / 8) * 8)


def read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


if __name__ == "__main__":
    main()
