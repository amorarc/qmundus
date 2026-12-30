"""Everything painted with stable-diffusion.cpp: the panorama, and what a shot could not see.

Usage: python -m qmundus.paint PICTURE MASK OUTPUT

It imagines what goes in the white parts of the mask, which hold noise in the picture. FLUX.2 klein 4B (8-bit) with
Qwen3-4B (4-bit) is shown the picture too, so it continues what is there instead of inventing objects. The scene step
calls it for every shot.
"""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING

from qmundus.models import environment, model, program

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

SMALL_CARD = [
    *("--rng", "cuda", "--attn-type", "int8", "--linear-type", "dit=i8", "--offload-to-cpu"),
    *("--vae-tiling", "--vae-tile-size", "1024x1024", "-v"),
]

SHOT = (
    "Remove the noise from this photo. Where the noise is, paint real, detailed, sharp surfaces: continue the objects, "
    "walls and floor next to them. No fog, no blur, no people. Same light and colours. Keep everything else the same."
)
SURFACES = " Add no new objects. Surfaces of this room, for where they are missing: "
DEPTH = (
    " The second picture is a depth map of this same photo: bright is near, dark is far. Follow its shapes and "
    "distances, not its grey colours."
)
VAE = "vae/diffusion_pytorch_model.safetensors"


def panorama(prompt: str, sigmas: str, seed: int, output: str, *, photos: Sequence[str] = ()) -> list[str]:
    """Return the command that makes the panorama with the 4-bit iris-360, from a text and up to four photos."""
    return [
        *(program("sd-cli"), "--diffusion-model", model("iris-360-fast-Q4_K_M.gguf")),
        *("--llm", model("Qwen3-8B-UD-Q4_K_XL.gguf"), "--vae", model(VAE), "-p", prompt),
        *("--cfg-scale", "1.0", "--sampling-method", "euler", "--steps", str(sigmas.count(",")), "--sigmas", sigmas),
        *("-W", "3232", "-H", "1600", "--seed", str(seed), "--max-vram", "6.5", *SMALL_CARD, "-o", output),
        *(word for photo in photos for word in ("-r", photo)),
    ]


def shot(picture: str, mask: str, output: str, env: Mapping[str, str]) -> list[str]:
    """Return the command that paints the missing part of a shot."""
    prompt, more = SHOT, []
    if env.get("SHOT_SURFACES"):
        prompt += SURFACES + env["SHOT_SURFACES"]
    if env.get("SHOT_DEPTH"):
        prompt, more = prompt + DEPTH, ["-r", env["SHOT_DEPTH"]]
    return [
        *(program("sd-cli"), "--diffusion-model", model("flux-2-klein-4b-Q8_0.gguf")),
        *("--llm", model("Qwen3-4B-UD-Q4_K_XL.gguf"), "--vae", model(VAE), "-p", prompt),
        *("--init-img", picture, "--mask", mask, "--strength", "1.0", "-r", picture, *more),
        *("--steps", "4", "--cfg-scale", "1.0", "--sampling-method", "euler", "-W", "1024", "-H", "1024"),
        *("--seed", env.get("SHOT_SEED") or "7", "--max-vram", "5.0", *SMALL_CARD, "-o", output),
    ]


if __name__ == "__main__":
    command = shot(*sys.argv[1:4], os.environ)
    os.execve(command[0], command, environment())  # noqa: S606  the arguments are a list, no shell reads them
