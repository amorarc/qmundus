"""Sharper gaussians for the 3D step, and faster distances. Changes Mundus and Orb in memory only, not their files.

- GAUSSIANS (default 3,840,000, as many as the panorama has pixels to give; Mundus stops at 2,000,000).
- Fillers beside depth edges no longer reach the camera: they laid a haze over the whole scene.
- Narrower gaussians, colours sharpened to make up for their blur, edges less see-through.
- DEPTH_VIEWS=20 (default) reads the distances from 20 overlapping views instead of 42.
"""
import inspect, os
import torch
import torch.nn.functional as F
import mundus.fast.cube as cube
import mundus.fast.splats as splats
import mundus.fast.surfels as surfels
from sky_splats import ON as SMOOTH, plain

PLAIN_WIDTH, WIDTH, SHARPEN, FILLER_REACH, FILLER_WIDTH, EDGE_OPACITY = 0.85, 0.55, 0.5, 0.1, 3, 0.25


def rewrite(module, name, *changes):
    source = inspect.getsource(getattr(module, name))
    for old, new in changes:
        assert old in source, f"{name}: Mundus changed, {old!r} not found"
        source = source.replace(old, new)
    exec(source, module.__dict__)


def blur(faces, sigma):
    r = int(3 * sigma + 0.99)
    k = torch.exp(-torch.arange(-r, r + 1, device=faces.device).float() ** 2 / (2 * sigma**2))
    k = (k / k.sum()).view(1, 1, 1, -1).expand(3, 1, 1, -1)
    x = F.conv2d(F.pad(faces.permute(0, 3, 1, 2), (r, r, 0, 0), mode="replicate"), k, groups=3)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.transpose(2, 3), groups=3).permute(0, 2, 3, 1)


sample = cube.sample_cube


def sample_sharp(geometry, budget):
    c = sample(geometry, budget)
    rgb = c.rgb
    for _ in range(4):
        rgb = (rgb + c.rgb - blur(rgb, SHARPEN)).clamp(0, 1)
    if SMOOTH:
        rgb = torch.lerp(rgb, c.rgb, plain(c)[..., None])
    return cube.Cube(c.rays, c.radius, rgb, c.sky)


def width_of(c):
    return WIDTH + (PLAIN_WIDTH - WIDTH) * plain(c) if SMOOTH else WIDTH


def install():
    surfels.width_of = width_of
    rewrite(surfels, "surfels", ("0.8 *", "width_of(cube) *"), ("1 / (1 + (needle / 5).pow(1.5))", f"(1 / (1 + (needle / 5).pow(1.5))).pow({EDGE_OPACITY})"))
    splats.LONG_FILLERS = splats._fillers  # shots_splats reads them as clues
    rewrite(splats, "_fillers", ("0.4 * bounded.abs()", f"(0.4 * bounded.abs()).minimum({FILLER_REACH} * midpoint)"),
            ("4 * foot, 4 * foot", f"{FILLER_WIDTH} * foot, {FILLER_WIDTH} * foot"))
    splats.surfels, splats.sample_cube = surfels.surfels, sample_sharp
    splats.DEFAULT_BUDGET = budget = int(os.environ.get("GAUSSIANS", "3840000"))
    splats.MAX_BUDGET = max(splats.MAX_BUDGET, budget)
    splats.FastSplats.__init__.__defaults__ = (budget,)
    views = int(os.environ.get("DEPTH_VIEWS", "20"))
    assert views in (20, 42), "DEPTH_VIEWS is 20 or 42"
    if views == 20:
        from orb.stages.split import gnomonic
        from orb.stages.split.rig import _icosahedron
        from orb.types.rig import Rig

        points, faces = _icosahedron()
        centres = F.normalize(torch.stack([points[a] + points[b] + points[c] for a, b, c in faces]), dim=-1)
        gnomonic.icosphere_rig = lambda: Rig.look_at(centres, 90.0)
