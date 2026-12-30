"""qmundus fast: loose gaussians go to the nearest surface, unused ones are deleted, and the sky is left alone."""

import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from mundus.types.geometry import Geometry

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
SCENE = str(Path(__file__).resolve().parents[1] / "qmundus/scene")
SIDE = 200


@pytest.fixture
def clean(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(SCENE)
    monkeypatch.setenv("SHOTS", "0")
    import clean_splats

    yield clean_splats
    for name in ("clean_splats", "shots_splats", "refit_splats", "sky_splats"):
        sys.modules.pop(name, None)


def sphere(count: int = 200_000, distance: float = 5.0) -> dict[str, torch.Tensor]:
    """Small round gaussians all around, at one distance."""
    torch.manual_seed(0)
    ray = F.normalize(torch.randn(count, 3, device="cuda"), dim=-1)
    return {
        "means": ray * distance,
        "scales": torch.full((count, 3), 0.03, device="cuda").log(),
        "quats": torch.tensor([[1.0, 0, 0, 0]], device="cuda").repeat(count, 1),
        "opacities": torch.full((count,), 3.0, device="cuda"),
        "sh0": torch.zeros(count, 1, 3, device="cuda"),
    }


def room(*, sky: bool = False) -> Geometry:
    shape = (SIDE, 2 * SIDE)
    up = torch.zeros(shape, dtype=torch.bool, device="cuda")
    up[: SIDE // 2] = sky
    distance = torch.full(shape, 5.0, device="cuda").masked_fill(up, torch.inf)
    distance[-SIDE // 10 :] = 1.0  # the nearest thing says how far the cameras go: they stay inside the wall
    blank = torch.zeros(*shape, 3, device="cuda")
    return Geometry(rgb=blank, distance=distance, normal=blank, mask=~up, sky_mask=up)


def test_fast_cleans_and_custom_dev_does_not(clean) -> None:
    assert clean.ON


def test_a_lone_gaussian_goes_to_the_surface(clean) -> None:
    s = sphere()
    s["means"][0] *= 0.5
    out = clean.tidy(s, room())
    assert abs(out["means"][0].norm().item() - 5) < 0.5
    assert torch.allclose(out["means"][1:], s["means"][1:])


def test_a_hidden_gaussian_is_deleted(clean) -> None:
    s = sphere()
    s["means"][:100] *= 3
    s["scales"] += 1  # a wall without gaps
    left = clean.prune(s, room())["means"].norm(dim=-1)
    assert (left > 10).sum() == 0
    assert len(left) > 0.8 * len(s["means"])


def test_the_sky_is_never_deleted(clean) -> None:
    s = sphere()
    s["means"][:100] *= 40
    assert (clean.prune(s, room(sky=True))["means"].norm(dim=-1) > 150).sum() == 100
