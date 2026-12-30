"""Where the models and the two C++ programs are. Files are downloaded from Hugging Face the first time.

QMUNDUS_MODELS is a folder with model files of your own: a file found there is not downloaded.
QMUNDUS_BIN is the folder of sd-cli and llama-server; without it they are looked for in tools/bin and in PATH.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

IRIS = ("speridlabs/iris-360", "062d32569f5299e904003916be7141e9cce19244")
FILES = {  # file: repository, revision
    "iris-360-fast-Q4_K_M.gguf": ("amorarc/qmundus", None),
    "Qwen3-8B-UD-Q4_K_XL.gguf": ("unsloth/Qwen3-8B-GGUF", "a6adef130ffb23ddaf1a62fec9dced968c9bc482"),
    "vae/diffusion_pytorch_model.safetensors": IRIS,
    "flux-2-klein-4b-Q8_0.gguf": ("unsloth/FLUX.2-klein-4B-GGUF", "a09d5bb51ac4000ccd9643d10e9db3ed14200508"),
    "Qwen3-4B-UD-Q4_K_XL.gguf": ("unsloth/Qwen3-4B-GGUF", "22c9fc8a8c7700b76a1789366280a6a5a1ad1120"),
    "Qwen3.5-2B-UD-Q4_K_XL.gguf": ("unsloth/Qwen3.5-2B-GGUF", "f6d5376be1edb4d416d56da11e5397a961aca8ae"),
    "mmproj-F16.gguf": ("unsloth/Qwen3.5-2B-GGUF", "f6d5376be1edb4d416d56da11e5397a961aca8ae"),
}
FAST = tuple(FILES)[:3]
"""What both variants read; ``custom-dev`` reads all of `FILES`."""

BIN = Path(__file__).resolve().parents[1] / "tools" / "bin"


def model(name: str) -> str:
    """Return the path of a model file, downloading it when it is not here."""
    own = Path(os.environ.get("QMUNDUS_MODELS", "")) / name
    if os.environ.get("QMUNDUS_MODELS") and own.is_file():
        return str(own.resolve())
    from huggingface_hub import hf_hub_download  # noqa: PLC0415  only downloads need it

    repository, revision = FILES[name]
    return hf_hub_download(repository, name, revision=revision)


def tokenizer() -> str:
    """Return the folder of iris-360's tokenizer."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    repository, revision = IRIS
    return str(Path(snapshot_download(repository, revision=revision, allow_patterns=["tokenizer/*"])) / "tokenizer")


def program(name: str) -> str:
    """Return the path of sd-cli or llama-server."""
    folder = os.environ.get("QMUNDUS_BIN")
    found = shutil.which(name, path=folder) if folder else shutil.which(name, path=str(BIN)) or shutil.which(name)
    if not found:
        msg = f"{name} not found: build it with tools/build_tools.sh, or say where it is with QMUNDUS_BIN"
        raise SystemExit(msg)
    return found


def environment(env: Mapping[str, str] = os.environ) -> dict[str, str]:
    """Return the environment for the C++ programs: the library path is the one qmundus was started with."""
    env = dict(env)
    path = env.get("QMUNDUS_LIBRARY_PATH", env.get("LD_LIBRARY_PATH", ""))
    env.pop("LD_LIBRARY_PATH", None)
    return {**env, "LD_LIBRARY_PATH": path} if path else env
