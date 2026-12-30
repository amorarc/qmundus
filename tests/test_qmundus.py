"""qmundus: what tells its two variants apart, and the commands it runs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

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
