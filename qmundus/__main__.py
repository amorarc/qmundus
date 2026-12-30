"""Make a 3D scene from a prompt on a card with 8 GB: ``python -m qmundus --variant fast --prompt "..." --out lake/``.

fast        one panorama and its gaussians, sharpened. Seen from its centre; what is hidden from there stays empty.
custom-dev  then moves the camera in rounds: it finds what the panorama could not see, photographs it from new places,
            repaints the missing parts, turns them into gaussians and refits the scene.

Writes panorama.png, world.sog and logs/summary.txt (time and GPU memory) in the folder.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from qmundus import paint
from qmundus.models import FAST, FILES, check_card, environment, model, program

HERE = Path(__file__).resolve().parent
VARIANTS = ("fast", "custom-dev")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the command."""
    parser = argparse.ArgumentParser(
        prog="python -m qmundus", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--prompt", required=True, help="what the place is")
    parser.add_argument("--variant", choices=VARIANTS, default="fast", help="default: fast")
    parser.add_argument("--out", type=Path, required=True, help="a new folder for the scene")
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


def main() -> None:
    """Run the command."""
    parser = build_parser()
    args = parser.parse_args()
    if args.rounds < 1 or args.shots < 1:
        parser.error("--rounds and --shots start at 1; without shots, it is --variant fast")
    if args.out.exists():
        parser.error(f"{args.out} already exists: choose another folder")
    check_card()
    for name in ("sd-cli", "llama-server"):
        program(name)
    for name in FILES if args.variant == "custom-dev" else FAST:
        model(name)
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

    step(logs, "1_rewrite", [sys.executable, "-m", "qmundus.rewrite", args.prompt, str(args.seed), str(logs)], env)
    levels = (logs / "sigmas.txt").read_text().split(",")
    if args.steps == 6:  # noqa: PLR2004  leave out the 2nd and 4th noise levels, almost the same as their neighbours
        levels = [levels[0], levels[2], *levels[4:]]
    prompt = (logs / "prompt_sent.txt").read_text().rstrip("\n")
    raw, panorama = logs / "raw.png", logs / "panorama.png"
    step(logs, "2_panorama", paint.panorama(prompt, ",".join(levels), args.seed, str(raw)), environment(env))
    subprocess.run([sys.executable, "-m", "qmundus.seam", str(raw), str(panorama)], env=env, check=True)
    python = os.environ.get("QMUNDUS_WORLD_PYTHON", sys.executable)
    world = [python, str(HERE / "scene/world_low_memory.py"), "--variant", "fast"]
    step(logs, "3_world", [*world, "--panorama", str(panorama), "--out", str(out)], scene(args, logs, env))
    raw.unlink()
    panorama.unlink()
    subprocess.run([sys.executable, "-m", "qmundus.summary", str(logs)], env=env, check=True)
    print(out)


if __name__ == "__main__":
    main()
