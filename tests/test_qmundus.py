"""qmundus: what tells its two variants apart, and the commands it runs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qmundus import __main__ as command
from qmundus import models, paint
from qmundus.__main__ import build_parser, scene

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in models.FILES:
        path = tmp_path / "models" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    monkeypatch.setenv("QMUNDUS_MODELS", str(tmp_path / "models"))
    monkeypatch.setenv("QMUNDUS_BIN", str(tmp_path / "bin"))
    (tmp_path / "bin").mkdir()
    for name in ("sd-cli", "llama-server"):
        (tmp_path / "bin" / name).write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
        (tmp_path / "bin" / name).chmod(0o755)
    return tmp_path


def arguments(*more: str) -> object:
    return build_parser().parse_args(["--prompt", "a lake", "--out", "x", *more])


def test_fast_is_the_default_and_never_moves_the_camera(tmp_path: Path) -> None:
    env = scene(arguments(), tmp_path, {})
    assert env == {"MOVES": "0", "SHOTS": "0"}


def test_custom_dev_moves_and_repaints(tmp_path: Path) -> None:
    env = scene(arguments("--variant", "custom-dev", "--rounds", "3"), tmp_path, {})
    assert (env["SHOTS"], env["ROUNDS"], env["SHOTS_SAVE"]) == ("8", "3", "")
    assert all(os.access(env[name], os.X_OK) for name in ("SHOT_COMMAND", "CAPTION_COMMAND"))


def test_there_are_two_variants() -> None:
    with pytest.raises(SystemExit):
        arguments("--variant", "custom")


def test_a_shot_reaches_the_painter_through_the_wrapper(files: Path) -> None:
    env = scene(arguments("--variant", "custom-dev"), files, dict(os.environ))
    env |= {"SHOT_SURFACES": "Floor: oak.", "SHOT_DEPTH": "/d.png", "SHOT_SEED": "9"}
    done = subprocess.run([env["SHOT_COMMAND"], "/p.png", "/m.png", "/o.png"], env=env, capture_output=True, check=True)
    sent = json.loads(done.stdout)
    assert sent == paint.shot("/p.png", "/m.png", "/o.png", env)[1:]
    assert sent[sent.index("--seed") + 1] == "9"
    assert "Floor: oak." in sent[sent.index("-p") + 1]
    assert [sent[i + 1] for i, word in enumerate(sent) if word == "-r"] == ["/p.png", "/d.png"]


def test_a_missing_program_says_what_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QMUNDUS_BIN", str(tmp_path))
    with pytest.raises(SystemExit, match="build_tools"):
        models.program("sd-cli")


def test_no_path_of_one_machine_is_left() -> None:
    for file in (ROOT / "qmundus").rglob("*.py"):
        assert "/mnt/" not in file.read_text()
        assert "/home/" not in file.read_text()


@pytest.mark.parametrize(
    ("answer", "refusal"),
    [("580.65, 8192", None), ("570.23, 24576", "driver"), ("590.10, 6144", "memory"), ("", "no NVIDIA card")],
)
def test_a_card_that_cannot_finish_is_refused_first(
    answer: str, refusal: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "nvidia-smi").write_text(f"#!/bin/sh\necho '{answer}'\n" if answer else "#!/bin/sh\nexit 9\n")
    (tmp_path / "nvidia-smi").chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    monkeypatch.delenv("QMUNDUS_WORLD_PYTHON", raising=False)
    if refusal is None:
        models.check_card()
    else:
        with pytest.raises(SystemExit, match=refusal):
            models.check_card()


def test_a_download_that_fails_says_what_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    def fail(*_: object, **__: object) -> str:
        raise LocalEntryNotFoundError("offline")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fail)
    monkeypatch.setenv("QMUNDUS_MODELS", str(tmp_path))
    with pytest.raises(SystemExit, match="QMUNDUS_MODELS"):
        models.model("iris-360-fast-Q4_K_M.gguf")


def run(files: Path, monkeypatch: pytest.MonkeyPatch, *words: str) -> list[tuple[str, list[str]]]:
    """Run the command with its steps recorded instead of run."""
    steps: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(command, "check_card", lambda: None)
    monkeypatch.setattr(command, "step", lambda _, name, words, __: steps.append((name, words)))
    monkeypatch.setattr(command.subprocess, "run", lambda *_, **__: None)
    monkeypatch.setattr(sys, "argv", ["qmundus", "--out", str(files / "out"), *words])
    command.main()
    return steps


def picture(path: Path, width: int, height: int) -> Path:
    from PIL import Image

    Image.new("RGB", (width, height)).save(path)
    return path


def test_a_panorama_of_your_own_goes_straight_to_the_scene_and_is_kept(
    files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    own = picture(files / "home.jpg", 2048, 1024)
    monkeypatch.setenv("QMUNDUS_BIN", str(files / "nothing"))  # fast needs neither program then
    ((name, words),) = run(files, monkeypatch, "--panorama", str(own), "--format", "both")
    assert name == "3_world"
    assert words[words.index("--panorama") + 1] == str(own)
    assert words[words.index("--format") + 1] == "both"
    assert own.is_file()


def test_a_panorama_of_another_shape_is_refused_first(files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    own = picture(files / "photo.jpg", 2048, 1536)
    with pytest.raises(SystemExit, match="twice as wide"):
        run(files, monkeypatch, "--panorama", str(own))
    assert not (files / "out").exists()


@pytest.mark.parametrize(
    "words",
    [
        [],
        ["--prompt", " "],
        ["--prompt", "a lake", "--panorama", "x.png"],
        ["--image", "a.jpg", "--panorama", "x.png"],
    ],
)
def test_a_run_starts_from_one_thing(words: list[str], files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(SystemExit):
        run(files, monkeypatch, *words)


def test_only_the_models_a_run_reads_are_downloaded() -> None:
    assert models.needed("fast", painted=True) == models.FAST
    assert models.needed("custom-dev", painted=True) == tuple(models.FILES)
    assert models.needed("fast", painted=False) == ()
    shots = models.needed("custom-dev", painted=False)
    assert paint.VAE in shots
    assert not any(name.startswith(("iris", "Qwen3-8B")) for name in shots)


@pytest.mark.parametrize("prompt", [[], ["--prompt", "a kitchen"]])
def test_photos_reach_the_painter_at_shapes_it_takes(
    prompt: list[str], files: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from iris360.recipe import VIEW_SHAPES
    from PIL import Image

    sizes: list[tuple[int, int]] = []

    def record(logs: Path, name: str, words: list[str], _: object) -> None:
        if name == "1_rewrite":
            assert words[-1] == "photos"
            assert words[3] == "".join(prompt[1:])
            (logs / "sigmas.txt").write_text("1,0")
            (logs / "prompt_sent.txt").write_text("a room")
        if name == "2_panorama":
            sizes.extend(Image.open(words[i + 1]).size for i, word in enumerate(words) if word == "-r")
            (logs / "raw.png").touch()
            (logs / "panorama.png").touch()

    monkeypatch.setattr(command, "check_card", lambda: None)
    monkeypatch.setattr(command, "step", record)
    monkeypatch.setattr(command.subprocess, "run", lambda *_, **__: None)
    one, two = picture(files / "wide.jpg", 1600, 1200), picture(files / "tall.jpg", 900, 1600)
    monkeypatch.setattr(
        sys, "argv", ["qmundus", "--out", str(files / "out"), "--image", str(one), "--image", str(two), *prompt]
    )
    command.main()
    assert sizes == [(1152, 864), (720, 1280)]
    assert set(sizes) <= set(VIEW_SHAPES)
    assert one.is_file()
    assert not list((files / "out").rglob("photo*"))


def test_five_photos_are_refused_first(files: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    photo = str(picture(files / "a.jpg", 1600, 1200))
    with pytest.raises(SystemExit, match="at most 4"):
        run(files, monkeypatch, *(["--image", photo] * 5))
    assert not (files / "out").exists()


@pytest.mark.parametrize(("photos", "shift"), [(False, 3.0), (True, 1.86499306)])
def test_the_noise_levels_are_those_of_iris_360(photos: bool, shift: float) -> None:
    from diffusers import FlowMatchEulerDiscreteScheduler

    from qmundus.rewrite import PHOTO_NODES, TEXT_NODES, noise_levels

    levels = [float(level) for level in noise_levels(photos).split(",")]
    schedule = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
    schedule.set_timesteps(sigmas=[1 - i / 50 for i in range(50)], mu=shift)
    nodes = PHOTO_NODES if photos else TEXT_NODES
    assert levels == pytest.approx([*(schedule.sigmas[i].item() for i in nodes), 0.0], abs=1e-5)


def test_the_painter_is_built_with_the_patch_photos_need() -> None:
    script = (ROOT / "tools" / "build_tools.sh").read_text()
    patch = (ROOT / "tools" / "sd-photos.patch").read_text()
    assert script.index("git -C src/sd.cpp apply ../../sd-photos.patch") < script.index("cmake --build src/sd.cpp")
    assert "+++ b/src/model/diffusion/flux.hpp" in patch
