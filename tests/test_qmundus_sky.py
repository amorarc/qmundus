"""qmundus: the sky is one distance away and behind everything, and the pixels at its edge go to the right side."""

import importlib.util
from pathlib import Path

import pytest
import torch

from mundus.types.geometry import Geometry

BLUE, BROWN = torch.tensor([0.4, 0.6, 0.9]), torch.tensor([0.4, 0.2, 0.1])
HEIGHT, WIDTH = 400, 800
MAST = (slice(100, 200), slice(300, 320))


@pytest.fixture(scope="module")
def sky():
    path = Path(__file__).resolve().parents[1] / "qmundus/scene/sky_splats.py"
    spec = importlib.util.spec_from_file_location("sky_splats", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def harbour() -> tuple[Geometry, torch.Tensor]:
    """Sky above ground 5 m away, with a mast 3 m away in front of the sky."""
    thing = torch.zeros(HEIGHT, WIDTH, dtype=torch.bool)
    thing[200:] = thing[MAST] = True
    distance = torch.full((HEIGHT, WIDTH), torch.inf)
    distance[200:], distance[MAST] = 5.0, 3.0
    rgb = torch.where(thing[..., None], BROWN, BLUE)
    normal = torch.zeros(HEIGHT, WIDTH, 3)
    return Geometry(rgb=rgb, distance=distance, normal=normal, mask=thing, sky_mask=~thing), thing.float()


def test_a_clear_scene_stays_as_it_is(sky) -> None:
    geometry, probability = harbour()
    out = sky.sort_out(geometry, probability)
    assert torch.equal(out.sky_mask, geometry.sky_mask)
    assert torch.equal(out.distance, geometry.distance)


def test_unsure_pixels_in_the_colour_of_the_sky_are_sky(sky) -> None:
    geometry, probability = harbour()
    halo = (slice(100, 200), slice(320, 330))
    geometry.sky_mask[halo], geometry.mask[halo], geometry.distance[halo], probability[halo] = False, True, 40.0, 0.6
    out = sky.sort_out(geometry, probability)
    assert out.sky_mask[halo].all()
    assert not out.mask[halo].any()


def test_unsure_pixels_in_another_colour_join_the_nearest_thing(sky) -> None:
    geometry, probability = harbour()
    part = (slice(120, 180), slice(320, 330))
    geometry.rgb[part], probability[part] = BROWN, 0.3
    out = sky.sort_out(geometry, probability)
    assert not out.sky_mask[part].any()
    assert (out.distance[part] == 3.0).all()


def test_a_speck_in_the_sky_is_sky(sky) -> None:
    geometry, probability = harbour()
    speck = (slice(50, 52), slice(600, 602))
    geometry.rgb[speck], geometry.sky_mask[speck], geometry.mask[speck] = BROWN, False, True
    geometry.distance[speck], probability[speck] = 9.0, 1.0
    assert sky.sort_out(geometry, probability).sky_mask[speck].all()


def test_a_room_is_left_alone(sky) -> None:
    geometry, probability = harbour()
    geometry.sky_mask[:] = False
    assert sky.sort_out(geometry, probability) is geometry


def test_the_sky_is_one_distance_away_behind_everything(sky) -> None:
    geometry, _ = harbour()
    distance = sky.complete_distance(geometry)
    assert distance[geometry.sky_mask].unique().tolist() == [150.0]
    assert torch.equal(distance[~geometry.sky_mask], geometry.distance[~geometry.sky_mask])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_plain_sky_takes_few_gaussians(sky) -> None:
    geometry, _ = harbour()
    fields = {name: getattr(geometry, name).cuda() for name in ("rgb", "distance", "normal", "mask", "sky_mask")}
    out = sky.sky_gaussians(Geometry(**fields))
    samples = 6 * sky.FACE**2 / 2
    assert 0 < len(out["means"]) < samples / 20
    assert out["means"].norm(dim=-1).min() > 149
    assert (out["sh0"][:, 0].cpu() * sky.SH_C0 + 0.5 - BLUE).abs().max() < 0.02
