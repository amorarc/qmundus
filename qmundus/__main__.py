"""Make a 3D scene from a prompt on a card with 8 GB: ``python -m qmundus --variant fast --prompt "..." --out lake/``.

fast        one panorama and its gaussians, sharpened. Seen from its centre; what is hidden from there stays empty.
custom-dev  then moves the camera in rounds: it finds what the panorama could not see, photographs it from new places,
            repaints the missing parts, turns them into gaussians and refits the scene.

``--image photo.jpg``, up to four times, starts from photos of a place, with a prompt or without one: the first is put
straight ahead. ``--panorama home.jpg``, in place of both, starts from a 360-degree panorama of your own.

Writes panorama.png, world.sog (``--format``: world.ply, or both) and logs/summary.txt (time and GPU memory).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from qmundus import paint
from qmundus.models import check_card, environment, model, needed, program

HERE = Path(__file__).resolve().parent
VARIANTS = ("fast", "custom-dev")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the command."""
    parser = argparse.ArgumentParser(
        prog="python -m qmundus", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--prompt", default="", help="what the place is; with photos, what they do not show")
    parser.add_argument("--image", action="append", default=[], type=Path, help="a photo of the place; up to 4 times")
    parser.add_argument("--panorama", type=Path, help="your own 2:1 panorama, at least 2048 x 1024, in place of both")
    parser.add_argument("--variant", choices=VARIANTS, default="fast", help="default: fast")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the scene")
    parser.add_argument("--format", choices=("sog", "ply", "both"), default="sog", help="sog: small; ply: uncompressed")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, choices=(8, 6), default=8, help="6 is for drafts: visible mistakes")
    parser.add_argument("--rounds", type=int, default=2, help="custom-dev: rounds of shots, each goes further away")
    parser.add_argument("--shots", type=int, default=8, help="custom-dev: pictures imagined in each round")
    parser.add_argument("--stages", type=Path, help="custom-dev: keep every stage in this folder, about 5 GB")
    return parser


def step(logs: Path, name: str, command: list[str], env: dict[str, str]) -> None:
    """Run one step, with its time and GPU memory in ``logs/name.log``."""
    print(f"== {name}", flush=True)
    log = logs / f"{name}.log"
    if subprocess.run([sys.executable, "-m", "qmundus.measure", str(log), *command], env=env, check=False).returncode:
        lines = [line for line in log.read_text().splitlines() if "#mem" not in line]
        raise SystemExit("\n".join([f"step {name} failed, everything it said is in {log}:", *lines[-15:]]))


def wrapper(path: Path, module: str) -> str:
    """Write the one-file command the scene step calls for a module of this package."""
    path.write_text(f'#!/bin/sh\nunset PYTHONPATH\ncd "{HERE.parent}" && exec "{sys.executable}" -m {module} "$@"\n')
    path.chmod(0o755)
    return str(path)


def scene(args: argparse.Namespace, logs: Path, env: dict[str, str]) -> dict[str, str]:
    """Return the environment of the scene step: what tells the two variants apart."""
    settings = {"MOVES": "0", "SHOTS": "0"}
    if args.variant == "custom-dev":
        settings |= {
            "SHOTS": str(args.shots),
            "ROUNDS": str(args.rounds),
            "SHOTS_FOLDER": str(logs / "shots"),
            "SHOTS_SAVE": str(args.stages.resolve()) if args.stages else "",
            "SHOT_COMMAND": wrapper(logs / "paint_shot.sh", "qmundus.paint"),
            "CAPTION_COMMAND": wrapper(logs / "caption.sh", "qmundus.caption"),
        }
    return {**env, **settings}


def check(args: argparse.Namespace) -> None:
    """Refuse what cannot work before any work: the pictures, the card, the programs and the model files."""
    if args.panorama or args.image:
        from mundus.errors import MundusError  # noqa: PLC0415  loads PyTorch
        from mundus.request import Request  # noqa: PLC0415

        try:
            Request.of("", args.image or None, args.panorama)
        except MundusError as error:
            if args.panorama:
                msg = (
                    f"cannot use {args.panorama}: a panorama is twice as wide as it is high, at least 2048 x 1024.\n"
                    "Ordinary photographs go in --image"
                )
            else:
                msg = f"cannot use the photos: {error}"
            raise SystemExit(msg) from error
    check_card()
    files = needed(args.variant, painted=not args.panorama)
    for name in ("sd-cli", "llama-server") if files else ():
        program(name)
    for name in files:
        model(name)


def save_photos(images: list[Path], logs: Path) -> list[Path]:
    """Write the photos as iris-360 takes them: upright, and cropped to the nearest of its shapes."""
    if not images:
        return []
    from iris360.inputs.views import conform_view  # noqa: PLC0415  only photos need it
    from iris360.recipe import VIEW_SHAPES  # noqa: PLC0415

    photos = [logs / f"photo{number}.png" for number in range(1, len(images) + 1)]
    for image, photo in zip(images, photos, strict=True):
        conform_view(image.expanduser(), VIEW_SHAPES).image.save(photo)
    return photos


def paint_panorama(args: argparse.Namespace, logs: Path, env: dict[str, str]) -> Path:
    """Rewrite the prompt and paint its panorama; with photos, the prompt goes as typed."""
    photos = save_photos(args.image, logs)
    words = [args.prompt, str(args.seed), str(logs), *(["photos"] if photos else [])]
    step(logs, "1_rewrite", [sys.executable, "-m", "qmundus.rewrite", *words], env)
    levels = (logs / "sigmas.txt").read_text().split(",")
    if args.steps == 6:  # noqa: PLR2004  leave out the 2nd and 4th noise levels, almost the same as their neighbours
        levels = [levels[0], levels[2], *levels[4:]]
    prompt = (logs / "prompt_sent.txt").read_text().rstrip("\n")
    raw, panorama = logs / "raw.png", logs / "panorama.png"
    painting = paint.panorama(prompt, ",".join(levels), args.seed, str(raw), photos=[str(photo) for photo in photos])
    step(logs, "2_panorama", painting, environment(env))
    subprocess.run([sys.executable, "-m", "qmundus.seam", str(raw), str(panorama)], env=env, check=True)
    for file in (raw, *photos):
        file.unlink()
    return panorama


def main() -> None:
    """Run the command."""
    parser = build_parser()
    args = parser.parse_args()
    if args.rounds < 1 or args.shots < 1:
        parser.error("--rounds and --shots start at 1; without shots, it is --variant fast")
    if bool(args.panorama) == bool(args.prompt.strip() or args.image):
        parser.error("start from --prompt, --image or both, or from --panorama alone")
    if args.out.exists():
        parser.error(f"{args.out} already exists: choose another folder")
    check(args)
    out = args.out.resolve()
    logs = out / "logs"
    logs.mkdir(parents=True)
    if args.stages:
        args.stages.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONWARNINGS": "ignore",
        "PYTHONPATH": os.pathsep.join(filter(None, (str(HERE.parent), os.environ.get("PYTHONPATH")))),
        "QMUNDUS_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
    }

    panorama = args.panorama.resolve() if args.panorama else paint_panorama(args, logs, env)
    python = os.environ.get("QMUNDUS_WORLD_PYTHON", sys.executable)
    world = [python, str(HERE / "scene/world_low_memory.py"), "--variant", "fast"]
    world += ["--panorama", str(panorama), "--out", str(out), "--format", args.format]
    step(logs, "3_world", world, scene(args, logs, env))
    if not args.panorama:
        panorama.unlink()  # the scene step wrote it in the folder
    subprocess.run([sys.executable, "-m", "qmundus.summary", str(logs)], env=env, check=True)
    print(out)


if __name__ == "__main__":
    main()
