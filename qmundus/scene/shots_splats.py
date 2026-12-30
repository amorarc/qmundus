"""Find what the panorama could not see, and imagine it with N normal photos ("shots").

1. clues(): gaussians stretched along the user's line of sight that are alone there: something hides what is behind them.
2. regions(): group them by direction. A clue counts for what a small step would uncover: 1/near - 1/far.
3. to_redo(): gaussians that draw no real surface (alone, or stretched with little company). A picture is unsure where they
   draw it, where it is empty or see-through, and in all of a patch where many of its pixels are.
4. candidates() look at the clues; scan() looks everywhere from places all around, new ones in every round, for what is black.
   best_shot(), aim(): the camera that sees the most unsure picture (black counts twice), with at least half known, is taken.
   apart() spreads the shots over the scene.
   Round 1 stays near the user, where most is known and the paintings fit it best; each next round goes a bit further.
   A camera that sees much smeared surface is refused: the painter would copy the damage.
5. photo(): stray() gaussians (alone in tiny groups, or very stretched) become noise, so they are painted anew, and no black of
   holes or strays gets into the colours; dotless() fills dots. captions() tells the painter what floor and walls are like.
   The strays still take part in the refit. The unsure parts get noise in the colours around, with 20 % of what is drawn there,
   and are painted, with a picture of the depth expected there beside it (depth colours in the noise stay on the walls). paint() tries another seed if the result is fog or has colours that do not belong there.
   A photo whose measured depth does not fit the known one is thrown away. match_floor() corrects painted floor.
   Only those parts are replaced, with the colours bent to meet the old ones. They are measured and turned into gaussians; one in
   front of what the panorama or an earlier photo shows is pushed behind. Old ones in front of the painting may fade in the refit. The gaussians to redo there are squashed onto the nearest surface.
6. After SHOTS shots, split(): the most blurred gaussians, imagined ones too, become two narrower ones. Then settle(): the new, the squashed and the worst old gaussians are refitted to the panorama and all shots.
7. prune(): gaussians that draw nothing from the centre, the shots or places all around are deleted. Then the next of ROUNDS.
8. polish(): at the end, only colours, fitted to the panorama from the centre.
With SHOTS_SAVE=folder every stage is written there (start, round1_photos, round1, round2_photos, ...); test_shots.sh continues from any.
"""
import json, math, os, re, subprocess, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

import refit_splats as refit
from walk_splats import gaps, spread

SHOTS = int(os.environ.get("SHOTS", "8"))
ROUNDS = int(os.environ.get("ROUNDS", "2"))  # each: SHOTS shots, one refit, one pruning
PRUNE = float(os.environ.get("PRUNE", "0.05"))  # a gaussian that never draws this much of a pixel is deleted
REACH = float(os.environ.get("SHOT_REACH", "0.8"))  # how far the camera goes, as a share of the way to the nearest things
LEAST = 0.006  # a gap smaller than this share of the picture is not worth a shot
STEPS, SHARE = int(os.environ.get("SETTLE_STEPS", "400")), float(os.environ.get("SETTLE_SHARE", "0.2"))
KEEP = float(os.environ.get("SHOT_KEEP", "0.2"))  # how much of the present picture stays under the noise
JOIN = float(os.environ.get("SHOT_JOIN", "0.02"))  # very small pull of a gaussian that touches no other towards its neighbours
HOLD = float(os.environ.get("SHOT_HOLD", "0.005"))
SLIDE = float(os.environ.get("SHOT_SLIDE", "0.005"))
SHRINK = float(os.environ.get("SHOT_SHRINK", "0.05"))
SOLID = float(os.environ.get("SHOT_SOLID", "0.1"))
POLISH = int(os.environ.get("SHOT_POLISH", "250"))  # steps of the last colour fit
SPLIT = float(os.environ.get("SHOT_SPLIT", "0.05"))  # at most this share of the gaussians is split in each round, 0: none
FIRST = float(os.environ.get("SHOT_FIRST", "0.75"))  # how far the cameras of round 1 go, in reaches
FURTHER = float(os.environ.get("SHOT_FURTHER", "1.45"))  # and how many times further those of each next round
REAL = float(os.environ.get("SHOT_REAL", "0.5"))  # at least this share of a photo must be real: drawn by gaussians of the panorama
DOUBT = float(os.environ.get("SHOT_DOUBT", "0.18"))  # a photo whose measured depth differs more than this from the known one is thrown away
DEEP = os.environ.get("SHOT_DEEP", "1") == "1"  # show the painter a depth picture too
SMEAR = float(os.environ.get("SHOT_SMEAR", "0.2"))  # no photo where more than this share is smeared
RISE = int(os.environ.get("SHOT_RISE", "3"))  # shots of each round taken from high up, the others from the usual height
AGAIN = 0.3  # a gap that a photo has already painted counts this much: it is not imagined again, only closed with a copy
SAVE = os.environ.get("SHOTS_SAVE", "")  # folder for the stages, empty: none
SIZE, SMALL, DOTS = refit.SIZE, 128, 800  # painted picture, trial picture, gaussians along a side: as fine as the panorama's


def axes_of(quats):
    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def direction_cell(ray, side):
    """Number of the cell of a cube map, `side` cells along a face, that a direction falls in."""
    size, face = ray.abs().max(-1)
    sign = ray.gather(1, face[:, None])[:, 0] < 0
    uv = torch.stack([ray[torch.arange(len(ray), device=ray.device), (face + k) % 3] for k in (1, 2)], -1) / size[:, None]
    uv = ((uv + 1) / 2 * side).long().clamp(0, side - 1)
    return ((face * 2 + sign) * side + uv[:, 0]) * side + uv[:, 1]


def clues(s, stretch=2.0, least=0.02, crowd=0.25, side=100, layer=0.03):
    """Gaussians stretched towards the user and alone: their direction, where the gap starts and where it ends."""
    r = s["means"].norm(dim=-1)
    ray, scales = s["means"] / r[:, None], s["scales"].exp()
    along2 = ((axes_of(s["quats"]) * ray[:, :, None]).sum(1) * scales).pow(2).sum(-1)
    along, across = along2.sqrt(), ((scales.pow(2).sum(-1) - along2) / 2).clamp_min(0).sqrt()
    stretched = (along > stretch * across) & (along > least * r)
    # Alone: few of the gaussians in the same direction lie at the same distance.
    cell, depth = direction_cell(ray, side), (r.log() / layer).floor().long()
    depth = (depth - depth.min() + 1).clamp_max(999)
    key, count = (cell * 1000 + depth).unique(return_counts=True)
    around = torch.zeros(len(r), device=r.device)
    for d in (-1, 0, 1):
        want = cell * 1000 + depth + d
        at = torch.searchsorted(key, want).clamp_max(len(key) - 1)
        around += torch.where(key[at] == want, count[at], 0)
    alone = around < crowd * torch.bincount(cell, minlength=6 * side * side)[cell]
    n = (stretched & alone).nonzero()[:, 0]
    near, far = (r - 1.25 * along)[n].clamp_min(0.2 * r[n]), (r + 1.25 * along)[n]
    return SimpleNamespace(ray=ray[n], near=near, far=far, weight=1 / near - 1 / far, stretched=int(stretched.sum()), alone=int(alone.sum()))


def layers(s, side=100, layer=0.03):
    """For each gaussian, the share of its direction's gaussians that lie at its distance, and the way to the nearest crowded distance."""
    r = s["means"].norm(dim=-1)
    cell, depth = direction_cell(s["means"] / r[:, None], side), (r.log() / layer).floor().long()
    depth = (depth - depth.min() + 1).clamp_max(398)
    grid = torch.bincount(cell * 400 + depth, minlength=6 * side * side * 400).view(-1, 400).float()
    around = F.avg_pool1d(grid[:, None], 3, 1, 1)[:, 0] * 3 / grid.sum(-1, keepdim=True).clamp_min(1)
    crowded, at = around > 0.4, torch.arange(400, device=r.device).expand_as(grid)
    below = torch.where(crowded, at, -10_000).cummax(-1).values
    above = -torch.where(crowded, -at, -10_000).flip(-1).cummax(-1).values.flip(-1)
    down, up = depth - below[cell, depth], above[cell, depth] - depth
    move = torch.where(down <= up, -down, up).float() * layer
    return around[cell, depth], torch.where(torch.minimum(down, up) < 400, move, 0.0)


def lengths(s):
    """Size of each gaussian along the user's line of sight, and across it."""
    ray, scales = F.normalize(s["means"], dim=-1), s["scales"].exp()
    along2 = ((axes_of(s["quats"]) * ray[:, :, None]).sum(1) * scales).pow(2).sum(-1)
    return along2.sqrt(), ((scales.pow(2).sum(-1) - along2) / 2).clamp_min(0).sqrt()


def to_redo(s):
    """Gaussians that draw no real surface: alone at their distance, or stretched towards the user with little company."""
    share, move = layers(s)
    along, across = lengths(s)
    return (share < 0.2) | ((share < 0.45) & (along > 1.5 * across)), move


def tidy(s, which, move):
    """Squash gaussians along the user's line of sight and bring them to the nearest real surface. From the centre they look the same."""
    along, across = lengths({k: s[k][which] for k in ("means", "scales", "quats")})
    from mundus.fast.surfels import quaternion

    s = {k: v.clone() for k, v in s.items()}
    ray = F.normalize(s["means"][which], dim=-1)
    squash = (0.3 * across / along.clamp_min(1e-9)).clamp_max(1)
    flat = torch.eye(3, device=ray.device) - (1 - squash)[:, None, None] * ray[:, :, None] * ray[:, None]
    shape = flat @ (axes_of(s["quats"][which]) * s["scales"][which].exp()[:, None])
    size = shape.flatten(1).norm(dim=-1)[:, None, None]
    done = [torch.linalg.eigh(b @ b.mT) for b in (shape / size).split(8192)]
    values, axes = torch.cat([d[0] for d in done]), torch.cat([d[1] for d in done]).clone()
    axes[:, :, 0] = torch.linalg.cross(axes[:, :, 1], axes[:, :, 2])
    factor = move[which].clamp(-1.5, 1.5).exp()[:, None]
    s["means"][which] *= factor
    s["scales"][which] = (values.clamp_min(1e-6).sqrt() * size[:, 0] * factor).log()
    s["quats"][which] = quaternion(axes)
    return s


def regions(c, most=10, width=25.0):
    """The directions that hold the most clues, each `width` degrees around, the best first."""
    i = torch.arange(600, device="cuda") + 0.5
    y, turn = 1 - 2 * i / 600, i * math.pi * (3 - math.sqrt(5))
    middle = torch.stack([(1 - y * y).sqrt() * turn.cos(), y, (1 - y * y).sqrt() * turn.sin()], -1)
    inside = middle @ c.ray.T > math.cos(math.radians(width))
    left, out, total = c.weight.clone(), [], c.weight.sum()
    for _ in range(most):
        worth = inside.float() @ left
        k = worth.argmax()
        if worth[k] < 0.02 * total:
            break
        w = (left * inside[k])[:, None]
        point = ((c.ray * ((c.near + c.far) / 2).clamp_max(8 * c.near)[:, None]) * w).sum(0) / w.sum()
        out.append((point, (worth[k] / total).item()))
        left = torch.where(inside[k], 0.0, left)
    return out


def camera(place, target):
    to = F.normalize(target - place, dim=0)
    view = refit.look(math.degrees(math.atan2(to[0], to[2])), math.degrees(math.asin(-to[1].clamp(-0.98, 0.98))))
    view[:3, 3] = -view[:3, :3] @ place
    return view


def candidates(found, reach):
    """Reach is that of the round. 24 places around the user for each region, all looking at it."""
    out = []
    for target, _ in found:
        for ring in (0.6, 1.0):
            for k in range(12):
                a = math.tau * k / 12
                place = torch.tensor([math.sin(a), 0.0, math.cos(a)], device="cuda") * ring * reach
                out.append((target, place, camera(place, target)))
    return out


def unsure(coverage):
    """Pixels to imagine: empty, see-through or drawn by strays; and all of a patch where many are."""
    m = coverage < 0.8
    size = 2 * (len(m) // 80) + 1
    crowd = F.avg_pool2d(m.float()[None, None], size, 1, size // 2, count_include_pad=False)[0, 0]
    return m & (crowd > 0.2) | (crowd > 0.45)


def sure(s, view, size):
    """How much of each pixel is drawn by gaussians that are not strays (s["loose"]), and the distance."""
    from fornax.rendering import rasterization

    f = size / 2
    k = torch.tensor([[[f, 0, f], [0, f, f], [0, 0, 1.0]]], device="cuda")
    c, a, _ = rasterization(s["means"], F.normalize(s["quats"], dim=-1), s["scales"].exp(), s["opacities"].sigmoid(), s["loose"].float()[:, None].expand(-1, 3),
                            view[None], k, size, size, near_plane=0.01, far_plane=1e6, render_mode="RGB+ED")
    return a[0, ..., 0] - c[0, ..., 0], c[0, ..., 3] * rays(size).norm(dim=-1)


def marked(s, shots, depths):
    """The scene as the photos show it: s["loose"] are the strays, which become noise. The scene itself keeps them. Imagined
    gaussians where a photo shows them are never strays: what is painted well is not painted again."""
    return {**{k: s[k] for k in refit.KEYS}, "made": s["made"], "loose": stray(s) & ~on_photo(s, shots, depths)}


def photo(s, view, size):
    """Colours of what is surely drawn, how much of each pixel that is, and the distance. The black of holes and strays is
    left out of the colours: where a pixel is partly known, it has the colour of the known part, not a darker one."""
    known, _ = sure(s, view, size)
    rgb, _, drawn = draw({**s, "sh0": torch.where(s["loose"][:, None, None], -0.5 / refit.SH_C0, s["sh0"])}, view, size)
    return (rgb / known[..., None].clamp_min(0.05)).clamp(0, 1), known, drawn


def dotless(rgb, known, gap):
    """Fill dots too small to be painted with the colours around them. Also gives where they are: they are holes of the scene."""
    from mundus.fast.sky import _fill_holes

    dots = ((known < 0.8) & ~gap).float()[None, None]
    wide = (F.max_pool2d(dots, 5, 1, 2)[0, 0] > 0) & ~gap
    out = torch.stack([_fill_holes(torch.where(wide | gap, 0.0, rgb[..., i]), ~(wide | gap)) for i in range(3)], -1)
    return torch.where(wide[..., None], out, rgb), (F.max_pool2d(dots, 3, 1, 1)[0, 0] > 0) & ~gap


def smeared(s, view, size, widened=1.0):
    """Share of what a camera sees that is smeared: drawn by gaussians over 4 pixels wide in the photo, so without detail.
    And the share of the picture that is real: drawn by gaussians of the panorama, not by imagined ones."""
    from fornax.rendering import rasterization

    place = -view[:3, :3].T @ view[:3, 3]
    ray = s["means"] - place
    far = ray.norm(dim=-1).clamp_min(1e-6)
    shape = axes_of(s["quats"]) * s["scales"].exp()[:, None]
    along = ((ray / far[:, None])[:, None] @ shape)[:, 0]
    wide = (shape.pow(2).sum(1) - along**2).clamp_min(0).sqrt().amax(-1) / widened / far * SIZE / 2  # in pixels of the photo
    f = size / 2
    k = torch.tensor([[[f, 0, f], [0, f, f], [0, 0, 1.0]]], device="cuda")
    c, a, _ = rasterization(s["means"], F.normalize(s["quats"], dim=-1), s["scales"].exp(), s["opacities"].sigmoid(), torch.stack([wide.clamp_max(30), (~s["made"]).float(), wide * 0], -1),
                            view[None], k, size, size, near_plane=0.01, far_plane=1e6)
    seen = a[0, ..., 0] > 0.8
    return ((c[0, ..., 0] / a[0, ..., 0].clamp_min(0.05) > 4) & seen).float().sum() / seen.float().sum().clamp_min(1), (c[0, ..., 1] > 0.5).float().mean()


def draw(s, view, size):
    """Colours, coverage and distance (along the ray) seen by a camera 90 degrees wide."""
    from fornax.rendering import rasterization

    f = size / 2
    k = torch.tensor([[[f, 0, f], [0, f, f], [0, 0, 1.0]]], device="cuda")
    c, a, _ = rasterization(s["means"], F.normalize(s["quats"], dim=-1), s["scales"].exp(), s["opacities"].sigmoid(),
                            (s["sh0"][:, 0] * refit.SH_C0 + 0.5).clamp(0, 1), view[None], k, size, size, near_plane=0.01, far_plane=1e6, render_mode="RGB+ED")
    return c[0, ..., :3], a[0, ..., 0], c[0, ..., 3] * rays(size).norm(dim=-1)


def rays(size):
    c = (torch.arange(size, device="cuda") + 0.5) / (size / 2) - 1
    y, x = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([x, y, torch.ones_like(x)], -1)


def imagined(ours, view, size):
    """What earlier photos have already painted, as this camera sees it: colours, how much of each pixel, distance. Not from behind:
    the back of a thing is not what was painted. ours: the gaussians of all photos as they were painted, with the place of their camera."""
    if ours is None:
        return torch.zeros(size, size, 3, device="cuda"), torch.zeros(size, size, device="cuda"), torch.zeros(size, size, device="cuda")
    place = -view[:3, :3].T @ view[:3, 3]
    flat = ours["scales"].argmin(-1)
    normal = axes_of(ours["quats"])[torch.arange(len(flat), device="cuda"), :, flat]
    same = ((ours["means"] - place) * normal).sum(-1) * ((ours["means"] - ours["from"]) * normal).sum(-1) > 0
    s = {k: ours[k][same] for k in ("means", "quats", "scales", "opacities", "sh0")}
    return draw(s, view, size)


def clean_copy(gap, there, far):
    """The parts of the gaps where what an earlier photo painted can be copied: closed surfaces. Not thin things in front of
    others, like a lamp: from another side they fall into pieces, and the painter would copy the damage."""
    near = lambda x, n: F.avg_pool2d(x.float()[None, None], n, 1, n // 2, count_include_pad=False)[0, 0]  # noqa: E731
    most = lambda x: F.max_pool2d(x[None, None], 5, 1, 2)[0, 0]  # noqa: E731
    solid = there > 0.6
    logs = far.clamp_min(1e-3).log()
    steps = solid & (most(torch.where(solid, logs, -99.0)) + most(torch.where(solid, -logs, -99.0)) > 0.08)
    broken = near(steps, 101) > 0.15 * near(solid, 101)
    out = gap & (near(solid, 9) > 0.5) & (there > 0.3) & ~broken
    return out & (near(out, 21) > 0.25)  # no crumbs


def together(ours, new, view):
    """The gaussians painted so far and those of one more photo: a little wider, so that they close when seen from nearer."""
    more = {k: new[k] for k in ("means", "quats", "scales", "opacities", "sh0")}
    more["scales"] = more["scales"] + math.log(1.4)
    more["from"] = (-view[:3, :3].T @ view[:3, 3]).expand(len(more["means"]), 3)
    return more if ours is None else {k: torch.cat([ours[k], more[k]]) for k in more}


def best_shot(s, tries, reach, factor=None, enough=12, ours=None):
    """Score of each camera: the unsure share of its picture that no photo has painted yet, black counted twice, times factor; 0 if too little is known,
    something is in the way, much is imagined or much is smeared (too near to a surface): the painter would copy the damage. Smear takes long to
    measure, so only until `enough` good cameras are found, best first; the others keep their order behind them. s comes from thin()."""
    scores = []
    for _, _, view in tries:
        a, d = sure(s, view, SMALL)
        gap = unsure(a)
        blocked = (~gap & (d < 0.5 * reach)).float().mean()
        fine = (gap.float().mean() < 0.35) & (blocked < 0.1)
        fresh = gap & (imagined(ours, view, SMALL)[1] < 0.5)
        count = torch.where(fresh, 1.0, AGAIN) * gap
        scores.append(torch.where(fine, count.mean() + (count * (a < 0.5)).mean(), 0.0))
    scores = torch.stack(scores) if factor is None else torch.stack(scores) * factor
    out, good = 1e-3 * scores, 0
    for k in scores.argsort(descending=True).tolist():
        if good == enough or scores[k] == 0:
            break
        smear, real = smeared(s, tries[k][2], SMALL, 2.0)  # thin() made the gaussians twice as wide
        out[k] = torch.where((smear < SMEAR) & (real > REAL), scores[k] * (1 - smear), 0.0)
        good += int(out[k] > 0)
    return out


def free_places(geometry, reach, turn, count, far=3.0):
    """Places the user can really go to, in all directions, up and down too: before the nearest thing there; new ones in every round."""
    d = torch.where(geometry.mask, geometry.distance.float(), 1e6)[None, None]
    near = -F.adaptive_max_pool2d(-d, (32, 64))[0, 0]
    near = torch.cat([near[:, -1:], near, near[:, :1]], 1)
    near = -F.max_pool2d(F.pad(-near[None, None], (0, 0, 1, 1), mode="replicate"), 3, 1)[0, 0]
    out = []
    for k in range(count):
        a, up = math.tau * (0.618034 * k + 0.37 * turn), -0.35 + 0.95 * ((0.7549 * k + 0.31 * turn) % 1)
        ray = torch.tensor([math.sin(a) * math.sqrt(1 - up * up), -up, math.cos(a) * math.sqrt(1 - up * up)], device="cuda")
        row, col = int(math.acos(up) / math.pi * 32), int(((a / math.tau + 0.5) % 1) * 64)
        out.append(ray * min(0.75 * near[min(row, 31), min(col, 63)].item(), far * reach) * math.sqrt((0.5698 * k + 0.5) % 1))
    return out


def scan(geometry, reach, turn, places=24, far=3.0):
    """Cameras in the free places, looking everywhere."""
    out = []
    for k, place in enumerate(free_places(geometry, reach, turn, places, far)):
        for yaw in range(0, 360, 45):
            for n, pitch in enumerate((-65, -20, 30)):  # also steeply down and up
                view = refit.look(yaw + 22 * turn + 11 * k + 15 * n, pitch)
                view[:3, 3] = -view[:3, :3] @ place
                out.append((None, place, view))
    return out


def rise(geometry, reach, turn, places=10, far=3.0):
    """Cameras that go up: over the user and a little to the sides, up to 3/4 of the way to the ceiling, looking down, along and up."""
    d = torch.where(geometry.mask, geometry.distance.float(), 1e6)
    out = []
    for k in range(places):
        a, up = math.tau * (0.618034 * k + 0.37 * turn), 0.75 + 0.24 * ((0.7549 * k + 0.31 * turn) % 1)  # 49 to 82 degrees up
        side = math.sqrt(1 - up * up)
        row, col = int(math.acos(up) / math.pi * geometry.height), int(((a / math.tau + 0.5) % 1) * geometry.width)
        tall, wide = geometry.height // 24, geometry.width // 24
        near = d[max(0, row - tall):row + tall + 1][:, torch.arange(col - wide, col + wide + 1, device="cuda") % geometry.width].min().item()
        place = torch.tensor([math.sin(a) * side, -up, math.cos(a) * side], device="cuda") * min(0.75 * near, 2 * far * reach) * (0.6 + 0.4 * ((0.5698 * k + 0.5) % 1))
        for yaw in range(0, 360, 45):
            for n, pitch in enumerate((-60, -30, 5)):
                view = refit.look(yaw + 22 * turn + 11 * k + 15 * n, pitch)
                view[:3, 3] = -view[:3, :3] @ place
                out.append((None, place, view))
    return out


def black_places(s, views, most=60, ours=None):
    """Where in the scene the unsure parts are: they are placed in 3D, grouped, and each group gets the 3 cameras that see it best."""
    side, deep, ray = 5, 14, rays(SMALL)
    n = 6 * side * side * deep
    seen, middle, total = torch.zeros(len(views), n, device="cuda"), torch.zeros(n, 3, device="cuda"), torch.zeros(n, device="cuda")
    for j, (_, place, view) in enumerate(views):
        a, d = sure(s, view, SMALL)
        gap = unsure(a)
        if not gap.any() or gap.float().mean() > 0.6:
            continue
        known = (~gap).float()
        fresh = gap & (imagined(ours, view, SMALL)[1] < 0.5)
        around = F.avg_pool2d((d * known)[None, None], 33, 1, 16)[0, 0] / F.avg_pool2d(known[None, None], 33, 1, 16)[0, 0].clamp_min(1e-4)
        around = torch.where(around > 0, around, d[~gap].median())
        points = place + (F.normalize(ray[gap], dim=-1) @ view[:3, :3]) * around[gap][:, None]
        r = points.norm(dim=-1).clamp_min(1e-3)
        group = direction_cell(points / r[:, None], side) * deep + ((r.log() / 0.4).floor() + deep // 2).long().clamp(0, deep - 1)
        weight = (1 + (a[gap] < 0.5).float()) * torch.where(fresh[gap], 1.0, AGAIN) / SMALL**2
        seen[j].index_add_(0, group, weight)
        middle.index_add_(0, group, points * weight[:, None])
        total.index_add_(0, group, weight)
    out = []
    best, layer = seen.max(0).values.view(-1, deep).max(-1)  # one place for each direction, so that they lie all over the scene
    for c in best.argsort(descending=True)[:most].tolist():
        g = c * deep + int(layer[c])
        if best[c] < 0.001:
            break
        target = middle[g] / total[g]
        for j in seen[:, g].topk(3).indices.tolist():
            if seen[j, g] > 0 and (target - views[j][1]).norm() > 1e-3:
                out.append((target, views[j][1], camera(views[j][1], target)))
    return out


def curves(means):
    """The gaussians sorted along a curve through space, twice: near ones end up side by side."""
    def spread_bits(x):
        for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
            x = (x | (x << shift)) & mask
        return x

    r = means.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    p = means / r * (r / r.median()).log1p()
    p = (p - p.amin(0)) / (p.amax(0) - p.amin(0)).max()
    out = []
    for offset in (0.0, 0.317):
        q = ((p + offset) * 1.5e6).long()
        order = (spread_bits(q[:, 0]) | (spread_bits(q[:, 1]) << 1) | (spread_bits(q[:, 2]) << 2)).argsort()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=order.device)
        out.append((order, rank))
    return out


def nearest(means, who, count, window):
    """The nearest gaussians of some of them, almost exactly: distances and numbers, part by part."""
    step = torch.cat([torch.arange(-window, 0), torch.arange(1, window + 1)]).to(means.device)
    sorted_twice = curves(means)
    for me in who.split(400_000):
        part = torch.cat([order[(rank[me][:, None] + step).clamp(0, len(order) - 1)] for order, rank in sorted_twice], 1).sort(1).values
        d = (means[part] - means[me][:, None]).norm(dim=-1)
        d = d.masked_fill(F.pad(part[:, 1:] == part[:, :-1], (1, 0)) | (part == me[:, None]), torch.inf)  # one found by both counts once
        d, k = d.topk(count, dim=1, largest=False)
        yield d, part.gather(1, k)


def neighbours(means, who, count, window=6):
    near, index = zip(*nearest(means, who, count, window))
    return torch.cat(near), torch.cat(index)


def stray(s, few=12, alone=6.0, stretch=4.0):
    """Gaussians to make black in a photo: mini clusters of up to `few`, far from anything else for their size; very stretched
    ones with little company; and those to redo. The scene keeps them, for the refit."""
    a, b = s["scales"].topk(2, dim=-1).values.exp().unbind(-1)
    size, everyone = (a * b).sqrt(), torch.arange(len(a), device=a.device)
    away = torch.cat([d[:, -1].clone() for d, _ in nearest(s["means"], everyone, few, 9)]) / size
    out = s["bad"] | (away > alone) | ((a > stretch * b) & (away > 0.5 * alone))
    # One among good neighbours belongs to a surface: only where most are odd is it a loose bit.
    who = (out & ~s["bad"]).nonzero()[:, 0]
    if len(who):
        most = torch.cat([out[index].float().mean(1) for _, index in nearest(s["means"], who, few, 9)])
        out[who[most < 0.6]] = False
    return out


def balance(s):
    """Give gaussians with an odd colour, unlike all of their neighbours, the middle colour of those. Only imagined ones: the panorama knows the colour of the others."""
    start, who = time.time(), s["made"].nonzero()[:, 0]
    s["sh0"] = s["sh0"].clamp(-0.5 / refit.SH_C0, 0.5 / refit.SH_C0)  # from black to white
    _, near = neighbours(s["means"], who, 8)
    colour, weird = s["sh0"][:, 0] * refit.SH_C0 + 0.5, []
    for me, them in zip(who.split(400_000), near.split(400_000)):
        others = colour[them]
        middle = others.median(1).values
        usual = (others - middle[:, None]).abs().mean((1, 2))
        off = (colour[me] - middle).abs().amax(-1)
        odd = (off > 0.1) & (off > 3 * usual)
        weird.append((me[odd], middle[odd]))
    index, middle = (torch.cat(x) for x in zip(*weird))
    s["sh0"][index, 0] = (middle - 0.5) / refit.SH_C0
    print(f"   colours: {len(index):,} odd gaussians balanced, {time.time() - start:.2f} s", flush=True)
    return s


def apart(target, aimed):
    """How far a place is from those of all earlier shots, by direction and by distance: 1 far, 0.1 the same one."""
    if not aimed:
        return 1.0
    old = torch.stack(aimed)
    angle = F.cosine_similarity(target[None], old).clamp(-1, 1).acos() / math.radians(75)
    depth = (target.norm() / old.norm(dim=-1)).log().abs() / 1.0
    return max(0.1, min(1.0, (angle.square() + depth.square()).sqrt().min().item()))


def few(ours):
    return None if ours is None else thin(ours)


def seen_before(view, shots, reach):
    """A camera almost where an earlier shot was taken: what is still missing there could not be filled."""
    place = lambda v: -v[:3, :3].T @ v[:3, 3]  # noqa: E731
    return any((view[2, :3] @ v[2, :3] > 0.95) and (place(view) - place(v)).norm() < 0.15 * reach for v, _, _ in shots)


def thin(s, step=4):
    """One in `step` gaussians, wider: enough to see where the gaps are, and quicker to draw."""
    out = {k: v[::step] for k, v in s.items()}
    out["scales"] = out["scales"] + math.log(step) / 2
    return out


def aim(s, view, reach, ours=None):
    """The same place, turned to where most of the gap fits in the picture."""
    place, tries = -view[:3, :3].T @ view[:3, 3], []
    front = view[2, :3]
    yaw, pitch = math.degrees(math.atan2(front[0], front[2])), math.degrees(math.asin(-front[1].clamp(-1, 1)))
    for a in (-30, -15, 0, 15, 30):
        for b in (-40, -20, 0, 20):
            v = refit.look(yaw + a, max(-80, min(70, pitch + b)))
            v[:3, 3] = -v[:3, :3] @ place
            tries.append((None, place, v))
    scores = best_shot(s, tries, reach, enough=3, ours=ours)
    k = int(scores.argmax())
    return tries[k][2], scores[k]


def reach_of(geometry):
    solid = geometry.distance[geometry.mask]
    return REACH * solid[:: max(1, len(solid) // 1_000_000)].quantile(0.02).item()



def aligned(measured, sky, drawn, coverage, gap, step=0.12, cell=16):
    """Measured distances of a painted photo, corrected with the known geometry around the gaps. The correction is carried only
    between points that lie at a similar measured distance: what is known of a chair does not move the floor behind it."""
    near_gap = F.max_pool2d(gap.float()[None, None], 9, 1, 4)[0, 0] > 0
    known, finite = (coverage > 0.9) & ~near_gap & (drawn > 0), measured.isfinite()
    solid = known & ~sky & finite
    logs, m = drawn.clamp_min(1e-6).log(), torch.where(finite, measured, 1.0).clamp_min(1e-6).log()
    offset = logs - m
    middle = offset[solid][::7].median()
    good = solid & ((offset - middle).abs() < 0.4)
    layer = ((m - m[finite].min()) / step).clamp(0, 63)
    n, side = int(layer.max()) + 2, len(m) // cell
    y, x = torch.meshgrid(*[torch.arange(len(m), device="cuda") // cell] * 2, indexing="ij")
    box = (layer.round().long() * side + y) * side + x
    total, count = torch.zeros(2, n * side * side, device="cuda")
    total.index_add_(0, box[good], (offset - middle)[good])
    count.index_add_(0, box[good], torch.ones_like(m)[good])
    fix, left = torch.zeros(n, side, side, device="cuda"), torch.ones(n, side, side, device="cuda")
    for k in (1, 3, 7, 15, 31, 63):  # the nearest evidence first, then from wider around
        a, b = (F.avg_pool2d(v.view(1, n, side, side), k, 1, k // 2, count_include_pad=False) for v in (total, count))
        a, b = (F.avg_pool3d(v[None], (3, 1, 1), 1, (1, 0, 0))[0, 0] for v in (a, b))
        weight = left * b / (b + 4 / k)
        fix, left = fix + weight * a / b.clamp_min(1e-6), left - weight
    c = (torch.arange(len(m), device="cuda") + 0.5) / len(m) * 2 - 1
    v, u = torch.meshgrid(c, c, indexing="ij")
    fix = F.grid_sample(fix[None, None], torch.stack([u, v, 2 * layer / (n - 1) - 1], -1)[None, None], mode="bilinear", padding_mode="border", align_corners=False)[0, 0, 0]
    out = m + fix + middle
    if (sky & gap).any() or (~finite & gap).any():
        far = known & sky
        above = spread(logs, far) if far.any() else torch.full_like(logs, logs[known].max() + 1)
        out = torch.where(sky | ~finite, above, out)
    return out.exp()


def guessed_depth(drawn, coverage, gap, view, geometry):
    """How near things are in each pixel, from 1 to 0. In the gaps: as far as what lies behind the things around, but not under the floor."""
    from mundus.fast.sky import _fill_holes

    known = ~gap & (coverage > 0.9) & (drawn > 0)
    if not known.any():
        return torch.zeros_like(drawn)
    logs = torch.where(known, drawn.clamp_min(1e-3).log(), 0.0)
    around = lambda x: F.max_pool2d(x[None, None], 41, 1, 20)[0, 0]  # noqa: E731
    back = known & ((around((~known).float()) == 0) | (logs > around(torch.where(known, logs, -9.0)) - 0.25))
    far = _fill_holes(torch.where(back, logs, 0.0), back)
    level, _ = floor_of(geometry)
    if level is not None:
        down = (F.normalize(rays(SIZE), dim=-1) @ view[:3, :3])[..., 1]
        floor = (level - (-view[:3, :3].T @ view[:3, 3])[1]) / down.clamp_min(0.05)
        far = torch.where((down > 0.05) & (floor > 1e-3), far.minimum(floor.clamp_min(1e-3).log()), far)
    far = torch.where(known, logs, far)
    low, high = far.flatten()[::97].quantile(torch.tensor([0.02, 0.98], device="cuda"))
    return 1 - ((far - low) / (high - low).clamp_min(1e-3)).clamp(0, 1)


def noisy(rgb, gap, there, drawn_there):
    """The picture given to the painter. In the gaps: 80 % noise and 20 % (KEEP) of what all gaussians draw there, strays too, in
    their own colours; only noise where nothing is. The noise has the colours around the gap: grey noise is taken for grey things."""
    from mundus.fast.sky import _fill_holes

    known = F.max_pool2d(gap.float()[None, None], 9, 1, 4)[0, 0] == 0
    colour = torch.stack([_fill_holes(torch.where(known, rgb[..., i], 0.0), known) for i in range(3)], -1)
    noise = 0.25 * torch.randn(SIZE, SIZE, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    noise = (0.125 + 0.75 * colour + noise).clamp(0, 1)
    keep = (KEEP * drawn_there)[..., None].clamp(0, 1)
    return torch.where(gap[..., None], keep * there + (1 - keep) * noise, rgb)


def captions(geometry, folder):
    """What floor, walls, ceiling and light look like in 8 directions, read from the clean panorama. Objects are left out:
    the painter would add them. CAPTION_COMMAND is set by run_fast_8gb.sh; without it, or if it fails, there are none."""
    if "CAPTION_COMMAND" not in os.environ:
        return {}
    start, yaws = time.time(), range(0, 360, 45)
    for yaw in yaws:
        view = refit.panorama_view(geometry, refit.look(yaw, -10)).clamp(0, 1)
        Image.fromarray((view.cpu().numpy() * 255).round().astype("u1")).resize((512, 512)).save(folder / f"look_{yaw}.png")
    torch.cuda.empty_cache()
    with open(folder / "captions.log", "w") as log:
        code = subprocess.run([os.environ["CAPTION_COMMAND"], str(folder / "captions.json"), *(str(folder / f"look_{y}.png") for y in yaws)], stdout=log, stderr=log).returncode
    texts = json.loads((folder / "captions.json").read_text()) if code == 0 else []
    out = {y: t for y, t in zip(yaws, texts) if t}
    print(f"   captions: {len(out)} of 8 directions, {time.time() - start:.1f} s" + (f" (failed, see {folder}/captions.log)" if code else ""), flush=True)
    # Directions with a floor of the same colour get the same words for it: those most alike to the words of the others.
    said = {y: re.split(r"\.?\s*(?=Walls:)", t, maxsplit=1) for y, t in out.items()}
    said = {y: x for y, x in said.items() if len(x) == 2}
    colour = {y: floor_of(geometry, y)[1] for y in said}
    words = {y: set(re.findall(r"[a-z]+", x[0].lower())) for y, x in said.items()}
    result = {}
    for y, (_, rest) in said.items():
        same = [z for z in said if colour[y] is not None and colour[z] is not None and (colour[y] - colour[z]).norm() < 0.12] or [y]
        best = max(same, key=lambda z: sum(len(words[z] & words[w]) / len(words[z] | words[w]) for w in same))
        result[y] = (said[best][0], rest, colour[y])
    return result


def tint(rgb):
    """Colour without its brightness."""
    return (rgb + 0.02) / (rgb + 0.02).sum(-1, keepdim=True)


def floor_of(geometry, yaw=None):
    """Height of the floor under the user (y points down) and, for a direction, its tint in the panorama."""
    h, w = geometry.distance.shape
    row = (torch.arange(h, device="cuda") + 0.5) / h * math.pi
    y = -row.cos()[:, None] * geometry.distance
    under = geometry.mask & (row > 0.8 * math.pi)[:, None]
    if not under.any():
        return None, None
    level = y[under].median()
    if yaw is None:
        return level, None
    lon = torch.rad2deg((torch.arange(w, device="cuda") + 0.5) / w * math.tau - math.pi)
    here = geometry.mask & (y > 0.88 * level) & (((lon - yaw + 180) % 360 - 180).abs() < 40)
    return level, tint(geometry.rgb.float()[here]).median(0).values if here.sum() > 500 else None


def match_floor(painted, rgb, gap, coverage, drawn, distance, view, geometry):
    """Give painted floor the colours and the contrast of the known floor of the same kind in the photo."""
    level, _ = floor_of(geometry)
    if level is None:
        return painted
    down = (F.normalize(rays(SIZE), dim=-1) @ view[:3, :3])[..., 1]
    is_floor = lambda d: (down > 0.1) & ((((-view[:3, :3].T @ view[:3, 3])[1] + down * d) / level - 1).abs() < 0.12)  # noqa: E731
    new, old = gap & is_floor(distance), ~gap & (coverage > 0.9) & is_floor(drawn)
    if new.sum() < 500 or old.sum() < 2000:
        return painted
    kind = tint(painted[new]).median(0).values
    new, old = (m & ((tint(x) - kind).norm(dim=-1) < 0.25) for m, x in ((new, painted), (old, rgb)))
    if new.sum() < 500 or old.sum() < 2000:
        return painted
    (a, spread_a), (b, spread_b) = ((x[m].mean(0), x[m].std(0)) for m, x in ((new, painted), (old, rgb)))
    fixed = (painted - a) * (spread_b / spread_a.clamp_min(1e-3)).clamp(0.5, 2) + b
    soft = F.avg_pool2d(new.float()[None, None], 15, 1, 7)[0, 0, ..., None] * gap[..., None]
    print(f"     painted floor matched to the known one: colour moved by {255 * (b - a).abs().mean().item():.0f} of 255", flush=True)
    return (painted * (1 - soft) + fixed * soft).clamp(0, 1)


def caption_at(texts, target, rgb, coverage, drawn, gap, view, geometry):
    """The caption of the direction in which the user sees a place. Its floor is left out if the floor that this photo shows looks different."""
    if not texts:
        return ""
    yaw = math.degrees(math.atan2(float(target[0]), float(target[2])))
    floor, _, colour = min(texts.items(), key=lambda x: abs((x[0] - yaw + 180) % 360 - 180))[1]
    level, _ = floor_of(geometry)
    if level is None or colour is None:
        return ""
    ray = F.normalize(rays(SIZE), dim=-1) @ view[:3, :3]
    height = (-view[:3, :3].T @ view[:3, 3])[1] + ray[..., 1] * drawn
    seen = ~gap & (coverage > 0.9) & ((height / level - 1).abs() < 0.12)
    other = ((tint(rgb[seen]) - colour).norm(dim=-1) > 0.15).float().mean().item() if seen.sum() > 2000 else 0.0
    return "" if other > 0.25 else f"{floor}."  # not the walls: one direction has several


def blend(rgb, new, gap):
    """Only the gaps are taken from the painted picture; its colours are bent to meet the old ones along the border."""
    near = F.max_pool2d(gap.float()[None, None], 25, 1, 12)[0, 0] > 0
    ring = near & ~gap
    off = F.avg_pool2d((torch.where(ring[..., None], rgb - new, 0.0)).permute(2, 0, 1)[None], 9, 1, 4)[0] / F.avg_pool2d(ring.float()[None, None], 9, 1, 4)[0].clamp_min(1e-3)
    off = torch.stack([spread(o.clamp(-0.15, 0.15), ring | ~near) * near for o in torch.where(ring, off, 0.0)], -1)
    soft = F.avg_pool2d(F.max_pool2d(gap.float()[None, None], 5, 1, 2), 7, 1, 3)[0, 0, ..., None]
    soft = torch.where(gap[..., None], 1.0, soft)  # the border itself fades out over the old picture
    return (rgb * (1 - soft) + (new + off) * soft).clamp(0, 1)


def familiar(new, rgb, gap):
    """Pull painted patches whose colours are nowhere in the rest of the picture back to the colours around them."""
    from mundus.fast.sky import _fill_holes

    soft = lambda x, n: F.avg_pool2d(x.permute(2, 0, 1)[None], n, 1, n // 2, count_include_pad=False)[0].permute(1, 2, 0)  # noqa: E731
    smooth = soft(new, 15)
    cell = lambda x: ((x.clamp(0, 0.999) * 12).long() * torch.tensor([144, 12, 1], device="cuda")).sum(-1)  # noqa: E731
    palette = torch.bincount(cell(soft(rgb, 15)[~gap]), minlength=1728).float().view(1, 1, 12, 12, 12)
    palette = F.max_pool3d(palette, 3, 1, 1).flatten() / palette.sum()  # a colour also counts for its neighbours
    strange = (palette[cell(smooth)] < 5e-4) & gap
    around = torch.stack([_fill_holes(torch.where(gap, 0.0, rgb[..., i]), ~gap) for i in range(3)], -1)
    count, patch = cv2.connectedComponents(gap.cpu().numpy().astype("u1"), connectivity=8)
    patch = torch.from_numpy(patch).cuda().long()
    size = torch.bincount(patch.flatten(), minlength=count).clamp_min(1)
    mean = lambda x: torch.stack([torch.bincount(patch.flatten(), x[..., i].flatten(), count) for i in range(3)], -1) / size[:, None]  # noqa: E731
    wrong = torch.bincount(patch.flatten(), strange.flatten().float(), count) / size > 0.3
    wrong[0] = False
    shift = torch.where(wrong[:, None], mean(around) - mean(new), 0.0).float()
    return (new + shift[patch]).clamp(0, 1), wrong[patch][gap].float().mean().item()


def fog(new, rgb, gap):
    """Share of the painted part that is smooth like fog: hardly any detail, compared with the rest of the picture."""
    grey = new.mean(-1)[None, None]
    detail = F.avg_pool2d((grey - F.avg_pool2d(grey, 9, 1, 4)).abs(), 65, 1, 32, count_include_pad=False)[0, 0]
    return (detail[gap] < 0.25 * detail[~gap].median()).float().mean().item()


def paint(rgb, gap, noise, near, folder, name, surfaces=""):
    """The picture with its gaps imagined. SHOT_COMMAND is the stable-diffusion.cpp call, set by run_fast_8gb.sh."""
    save = lambda x, f: Image.fromarray((x.cpu().numpy() * 255).round().astype("u1")).save(folder / f)  # noqa: E731
    save(rgb, f"{name}_before.png"), save(noise, f"{name}_in.png"), save(gap.float(), f"{name}_mask.png")
    out = folder / f"{name}_painted.png"
    save(0.05 + 0.9 * near, f"{name}_depth.png")
    best = None
    for seed in ("7", "8", "9"):  # another try, only if a good part has colours that do not belong there, or is fog
        with open(folder / f"{name}.log", "a") as log:
            for wait in (5, 20, 60, 0):  # another program may fill the card for a moment
                if subprocess.run([os.environ["SHOT_COMMAND"], *(str(folder / f"{name}_{x}.png") for x in ("in", "mask", "painted"))], stdout=log, stderr=log, env={**os.environ, "SHOT_SEED": seed, "SHOT_SURFACES": surfaces, "SHOT_DEPTH": str(folder / f"{name}_depth.png") if DEEP else ""}).returncode == 0:
                    break
                users = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory,name", "--format=csv,noheader"], capture_output=True, text=True).stdout
                print(f"     the painter failed, see {log.name}; on the card: {users.strip()!r}", flush=True)
                if not wait:
                    raise RuntimeError("the painter failed 4 times")
                time.sleep(wait)
        new = torch.from_numpy(np.asarray(Image.open(out).convert("RGB")).copy()).cuda().float() / 255
        misty = fog(new, rgb, gap)
        new, strange = familiar(new, rgb, gap)
        bad = strange + max(misty - 0.2, 0)
        best = (bad, new, strange, misty) if best is None or bad < best[0] else best
        if best[0] < 0.2:
            break
    _, new, strange, misty = best
    if seed != "7":
        print(f"     painted {int(seed) - 6} times, {100 * misty:.0f} % fog left", flush=True)
    if strange > 0.01:
        print(f"     strange colours corrected in {100 * strange:.0f} % of the painted part", flush=True)
    new = blend(rgb, new, gap)
    save(new, f"{name}_after.png")
    return new


def inside(s, gap, view):
    """Gaussians that a camera sees in the gaps."""
    x, y, z = (s["means"] @ view[:3, :3].T + view[:3, 3]).unbind(-1)
    ok = (z > 0.01) & (x.abs() < z) & (y.abs() < z)
    to_pixel = lambda v: ((v / z.clamp_min(0.01) + 1) * SIZE / 2).long().clamp(0, SIZE - 1)  # noqa: E731
    return ok & gap[to_pixel(y), to_pixel(x)]


def seen_at(view, means):
    """Where points are in a photo: row, column, distance from its camera, and whether they are in the picture."""
    p = means @ view[:3, :3].T + view[:3, 3]
    x, y, z = p.unbind(-1)
    to_pixel = lambda v: ((v / z.clamp_min(0.01) + 1) * SIZE / 2).long().clamp(0, SIZE - 1)  # noqa: E731
    return to_pixel(y), to_pixel(x), p.norm(dim=-1), (z > 0.01) & (x.abs() < z) & (y.abs() < z)


def in_front(s, view, distance, gap):
    """Gaussians that stand in front of what was painted in the gaps of a photo."""
    row, col, r, there = seen_at(view, s["means"])
    return there & gap[row, col] & (r < 0.95 * nearest_of(distance)[row, col])


def nearest_of(distance):
    """Nearest distance of the pixels around each: at the edge of a thing, a point beside it is not in front of what lies behind."""
    return -F.max_pool2d(-distance[None, None], 5, 1, 2)[0, 0]


def on_photo(s, shots, depths):
    """Imagined gaussians that lie on the surface that some photo shows: well placed, not to be painted again."""
    out = torch.zeros_like(s["made"])
    for (view, _, gap), distance in zip(shots, depths):
        row, col, r, there = seen_at(view, s["means"])
        d = distance.cuda()[row, col]
        out |= there & gap.cuda()[row, col] & ((r / d - 1).abs() < 0.03)
    return out & s["made"]


def new_gaussians(rgb, distance, sky, gap, view, geometry, first_distance, others=()):
    """Gaussians for the gaps of a shot, laid out like those of the panorama."""
    from mundus.fast import surfels as discs

    small = lambda x: F.interpolate(x[None], size=(DOTS, DOTS), mode="bilinear", align_corners=False)[0]  # noqa: E731
    at = ((torch.arange(DOTS, device="cuda") + 0.5) * SIZE / DOTS).long()
    pick = lambda x: x[at][:, at]  # noqa: E731
    place = -view[:3, :3].T @ view[:3, 3]
    ray = F.normalize(rays(DOTS), dim=-1) @ view[:3, :3]
    c = SimpleNamespace(rays=ray[None], radius=pick(distance)[None], rgb=small(rgb.permute(2, 0, 1)).permute(1, 2, 0)[None], sky=pick(sky)[None], texel=2 / DOTS, face=DOTS)
    d = discs.surfels(c)
    keep = pick(gap).flatten().nonzero()[:, 0]
    means, scales = d.means[keep], d.scales[keep]

    others = [(v, nearest_of(d.cuda())) for v, d in others]

    def hidden(push):  # not in front of what the panorama shows, when it is `push` times as far from the camera
        m = means * push + place
        r = m.norm(dim=-1)
        u = ((0.5 + torch.atan2(m[:, 0], m[:, 2]) / math.tau).remainder(1) * geometry.width).long().remainder(geometry.width)
        v = ((-m[:, 1] / r).clamp(-1, 1).acos() * geometry.height / math.pi).long().clamp_max(geometry.height - 1)
        fine = r > 0.98 * first_distance[v, u]
        for other, far in others:  # nor in front of what an earlier photo shows
            row, col, r, there = seen_at(other, m)
            fine &= ~there | (r > 0.95 * far[row, col])
        return fine

    one = torch.ones(len(keep), 1, device="cuda")
    behind, low, factor = torch.zeros(len(keep), dtype=torch.bool, device="cuda"), one.clone(), one.clone()
    for push in (1, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 2.5, 3, 4, 6):
        fits = hidden(push) & ~behind
        behind = behind | fits
        factor[fits] = push
        low[~behind] = push
    for _ in range(7):  # the exact way back, without steps: they would show as stripes from the side
        middle = (low + factor) / 2
        fits = hidden(middle)[:, None]
        factor, low = torch.where(fits, middle, factor), torch.where(fits, low, middle)
    factor = torch.where(factor < 1.002, one, factor)
    n = behind.nonzero()[:, 0]
    new = {"means": (means * factor)[n], "scales": (scales * factor)[n].log(), "quats": d.quats[keep][n],
           "opacities": d.opacity[keep][n].logit(eps=1e-6), "sh0": ((d.rgb[keep][n] - 0.5) / refit.SH_C0)[:, None]}
    if len(n):
        new = tidy(new, *to_redo(new))  # no streaks along the line of sight of the shot either
    new["means"] = new["means"] + place
    zero = torch.zeros(len(n), device="cuda")
    return {**new, "move": zero, "bad": zero > 0, "changed": zero > 0, "odd": zero > 0, "front": zero > 0, "made": zero == 0}


def split(s, geometry, shots):
    """Replace the gaussians that blur the picture most by two narrower ones: against the panorama from the centre, against the shots in their gaps."""
    from fornax.rendering import rasterization

    start, blur, area = time.time(), *torch.zeros(2, len(s["means"]), device="cuda")
    views = [(refit.look(y, 0), None, None) for y in (0, 90, 180, 270)] + [(refit.look(0, p), None, None) for p in (89.9, -89.9)] + shots
    shape = s["means"], F.normalize(s["quats"], dim=-1), s["scales"].exp(), s["opacities"].sigmoid()
    f = SIZE / 2
    k = torch.tensor([[[f, 0, f], [0, f, f], [0, 0, 1.0]]], device="cuda")
    for view, picture, gap in views:
        target = refit.panorama_view(geometry, view) if picture is None else picture.cuda()
        wrong = (refit.draw(s, view) - target).abs().mean(-1)
        if gap is not None:
            wrong = wrong * gap.cuda()
        with torch.enable_grad():  # as in prune(): the changes with its colour are the error and the area a gaussian draws, without what hides it
            colour = torch.ones(len(blur), 3, device="cuda", requires_grad=True)
            drawn = rasterization(*shape, colour, view[None], k, SIZE, SIZE, near_plane=0.01, far_plane=1e6)[0][0]
            ((drawn[..., 0] * wrong).sum() + drawn[..., 1].sum()).backward()
        better = colour.grad[:, 0] > blur
        blur, area = torch.where(better, colour.grad[:, 0], blur), torch.where(better, colour.grad[:, 1], area)
    fit = (area > 4) & (blur > 0.04 * area) & ~s["loose"]  # smaller than 4 pixels, there is nothing to gain; strays are not worth it
    most = blur.masked_fill(~fit, 0).topk(min(int(SPLIT * len(blur)), int(fit.sum()))).indices
    rest = torch.ones(len(blur), dtype=torch.bool, device="cuda")
    rest[most] = False
    two = {**{a: torch.cat([v[most]] * 2) for a, v in s.items()}, **refit.children(s, most)}
    two["free"] = torch.ones_like(two["free"])  # they take part in the refit
    print(f"   split: {len(most):,} blurred gaussians in two, {time.time() - start:.1f} s", flush=True)
    return {a: torch.cat([v[rest], two[a]]) for a, v in s.items()}


def settle(old, new, geometry, shots):
    """Fit gaussians to the panorama and, inside the gaps, to the shots. They move little; those that touch no other are pulled to them."""
    rng, start = __import__("random").Random(0), time.time()
    learn = {k: new[k].detach().clone().requires_grad_() for k in refit.KEYS if k != "means"}
    first = learn["scales"].detach().clone()
    solid, colour = learn["opacities"].detach().sigmoid(), learn["sh0"].detach().clone()
    count, size = len(first), first.exp().amax(-1, keepdim=True)
    t = time.time()
    everyone = torch.cat([new["means"], old["means"]])
    near, index = neighbours(everyone, torch.arange(count, device="cuda"), 3)
    touch = size + torch.cat([size, old["scales"].exp().amax(-1, keepdim=True)])[index].mean(1)
    lonely = (near.mean(1) > touch[:, 0]).nonzero()[:, 0]
    middle, touch, pull = everyone[index[lonely]].mean(1), touch[lonely], size[lonely]
    del everyone, near, index
    print(f"   lonely gaussians: {len(lonely):,}, {time.time() - t:.2f} s", flush=True)
    hold = torch.where(new["made"] | new["odd"], 0.05, HOLD)[:, None, None]  # what comes straight from the panorama may change more
    slide = torch.zeros_like(new["means"]).requires_grad_()  # in sizes of the gaussian
    adam = torch.optim.Adam([{"params": [slide], "lr": SLIDE}] + [{"params": [learn[k]], "lr": v} for k, v in {"sh0": 1e-2, "opacities": 8e-2, "scales": 1e-2, "quats": 1e-3}.items()], eps=1e-15)
    with torch.enable_grad():
        for i in range(STEPS):
            if i % 2:
                view, picture, gap = shots[i // 2 % len(shots)]
                target, weight = picture.cuda(), gap.cuda().float()[..., None]
            else:
                view = refit.look(rng.uniform(0, 360), math.degrees(math.asin(rng.uniform(-0.95, 0.95)))) if i % 4 else refit.look(90 * (i // 4 % 4), 0)
                target, weight = refit.panorama_view(geometry, view), 1
            wrong = (refit.draw({k: torch.cat([old[k], new["means"] + slide * size if k == "means" else learn[k]]) for k in refit.KEYS}, view) - target) * weight
            loss = wrong.abs().mean() + 0.5 * (wrong.diff(dim=0).abs().mean() + wrong.diff(dim=1).abs().mean())
            loss = loss + 0.02 * (learn["scales"] - first).clamp_min(0).mean()
            loss = loss + SHRINK * ((first - learn["scales"]).clamp_min(0) * ~new["loose"][:, None]).mean()
            loss = loss + SOLID * ((solid - learn["opacities"].sigmoid()).clamp_min(0) * ~new["loose"]).mean()  # surfaces stay solid from other sides too
            loss = loss + (hold * (learn["sh0"] - colour).abs()).mean() + 0.01 * slide.abs().mean()  # what no picture shows stays as it was
            away = (new["means"][lonely] + slide[lonely] * pull - middle).norm(dim=-1, keepdim=True) / touch
            loss = loss + JOIN * (away - 1).clamp_min(0).sum() / count
            adam.zero_grad()
            loss.backward()
            adam.step()
    keep = learn["opacities"].detach().sigmoid() > 0.02
    print(f"   refit: {int(keep.sum()):,} of {len(keep):,} kept, {time.time() - start:.1f} s", flush=True)
    done = {**new, **{k: v.detach() for k, v in learn.items()}, "means": new["means"] + (slide * size).detach()}
    return {k: v[keep] for k, v in done.items()}


def polish(s, geometry):
    """Last touch: only the colours of what the user sees from the centre, fitted to the panorama. Nothing moves and no hole can open."""
    rng, start, limit = __import__("random").Random(1), time.time(), 0.5 / refit.SH_C0
    colour = s["sh0"].clone().requires_grad_()
    adam = torch.optim.Adam([colour], lr=1e-2, eps=1e-15)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(adam, max(POLISH, 1), 1e-3)
    with torch.enable_grad():
        for _ in range(POLISH):
            view = refit.look(rng.uniform(0, 360), math.degrees(math.asin(rng.uniform(-0.95, 0.95))))
            wrong = refit.draw({**s, "sh0": colour}, view) - refit.panorama_view(geometry, view)
            adam.zero_grad()
            (wrong.abs().mean() + 0.5 * (wrong.diff(dim=0).abs().mean() + wrong.diff(dim=1).abs().mean())).backward()
            adam.step(), slower.step()
            colour.data.clamp_(-limit, limit)
    print(f"   colours polished from the centre, {time.time() - start:.1f} s", flush=True)
    return {**s, "sh0": colour.detach()}


def drawn_most(s, views):
    """The most each gaussian draws in any of the views, (camera, side of the picture), in pixels of a picture SIZE wide."""
    from fornax.rendering import rasterization

    most = torch.zeros(len(s["means"]), device="cuda")
    shape = s["means"], F.normalize(s["quats"], dim=-1), s["scales"].exp(), s["opacities"].sigmoid()
    for view, size in views:
        f = size / 2
        k = torch.tensor([[[f, 0, f], [0, f, f], [0, 0, 1.0]]], device="cuda")
        with torch.enable_grad():  # the change of the picture with the colour of a gaussian is the area it draws
            colour = torch.ones(len(most), 3, device="cuda", requires_grad=True)
            rasterization(*shape, colour, view[None], k, size, size, near_plane=0.01, far_plane=1e6)[0][..., 0].sum().backward()
        most = most.maximum(colour.grad[:, 0] * (SIZE / size) ** 2)
    return most


def prune(s, shots, geometry, reach, turn):
    """Delete the gaussians that nobody sees: from the centre, from the shots and from places all around."""
    start = time.time()
    faces = [refit.look(y, p) for y in range(0, 360, 45) for p in (0, 50, -50)] + [refit.look(0, 89.9), refit.look(0, -89.9)]
    views = [(v, SIZE) for v in faces] + [(v, SIZE) for v, _, _ in shots] + [(v, SIZE // 2) for _, _, v in scan(geometry, reach, turn + 0.5) + rise(geometry, reach, turn + 0.5, 6)]
    keep = drawn_most(s, views) > PRUNE
    print(f"   pruning: {int((~keep).sum()):,} unused gaussians deleted, {int(keep.sum()):,} left, {time.time() - start:.1f} s", flush=True)
    return {k: v[keep] for k, v in s.items()}


def keep_stage(name, **state):
    """Write a stage to SHOTS_SAVE, to test what comes after it without making it again. Written aside first: a stopped run leaves no half file."""
    if not SAVE:
        return
    start, path = time.time(), Path(SAVE) / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu = lambda x: {k: cpu(v) for k, v in x.items()} if isinstance(x, dict) else x.detach().cpu() if torch.is_tensor(x) else x  # noqa: E731
    torch.save(cpu(state), path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    print(f"   saved {name}, {time.time() - start:.1f} s", flush=True)


def imagine(splats, geometry, found, read, park, folder, resume=None):
    """read(picture) gives (distance, sky) of a shot; park() frees the card for the painter; resume is a stage of a round, written by keep_stage()."""
    from mundus.fast.sky import complete_distance

    s = {k: v.cuda() for k, v in resume["s"].items()} if resume else {k: splats[k].detach() for k in refit.KEYS}
    splats.clear()  # its only copy is s, which leaves the card while the painter works
    first_distance, shots, reach = complete_distance(geometry), [], reach_of(geometry)
    if resume:
        assert "depths" in resume, "this stage was saved by an older version: continue from start"
        shots, aimed, depths = resume["shots"], resume["aimed"], resume["depths"]
    else:
        s["bad"], s["move"] = to_redo(s)
        s["odd"] = s["bad"].clone()
        s["changed"] = s["made"] = s["front"] = torch.zeros(len(s["means"]), dtype=torch.bool, device="cuda")
        print(f"   to redo: {int(s['bad'].sum()):,} gaussians", flush=True)
        aimed, depths = [], []
    ours = None  # all that was painted, so that nothing is imagined twice
    for k, (view, picture, gap) in enumerate(shots):
        d = depths[k].cuda()
        ours = together(ours, new_gaussians(picture.cuda(), d, ~d.isfinite(), gap.cuda(), view, geometry, first_distance, list(zip([x[0] for x in shots[:k]], depths))), view)
    texts = resume.get("texts") if resume else None
    if texts is None:  # the caption model gets the card for itself, like the painter
        s, first_distance = {a: b.cpu() for a, b in s.items()}, first_distance.cpu()
        park()
        texts = captions(geometry, folder)
        s, first_distance = {a: b.cuda() for a, b in s.items()}, first_distance.cuda()
    for turn in range(resume["turn"] if resume else 0, ROUNDS):
        painted_before = resume is not None and resume["photos"] and turn == resume["turn"]  # only the fit of this round is left
        began, before = time.time(), resume["before"] if painted_before else len(shots)
        far, places, high = FIRST * FURTHER**turn, [], []  # near the user first, where most is known; then each round further
        if not painted_before:
            rough = thin(marked(s, shots, depths))
            places = black_places(rough, scan(geometry, reach, turn, far=far), ours=few(ours))
            high = black_places(rough, rise(geometry, reach, turn, far=far), most=30, ours=few(ours)) if RISE else []
            del rough
        tries = places + (candidates(regions(found), FIRST * reach) if turn == 0 and not painted_before else [])
        print(f"   round {turn + 1}: {len(places) // 3} black places found, {len(high) // 3} from high up, {time.time() - began:.1f} s", flush=True)
        refused = []
        for i in range(0 if painted_before else SHOTS + 3):  # up to 3 more for those thrown away
            if len(shots) - before == SHOTS:
                break
            start = time.time()
            seen = marked(s, shots, depths)
            loose = int(seen["loose"].sum())
            rough = thin(seen)
            up = len(shots) - before in {int((k + 0.5) * SHOTS / RISE) for k in range(RISE)}  # spread over the round
            for pool in ((high, tries) if up else (tries, high)):  # the other ones only if nothing is missing here
                spread_out = torch.tensor([apart(x[0], aimed) for x in pool], device="cuda")  # over the scene
                scores = best_shot(rough, pool, reach, spread_out, ours=few(ours)) if pool else torch.zeros(0)
                pool = [pool[k] for k in scores.argsort(descending=True).tolist()]
                best = []
                for x in [x for x in pool if not seen_before(x[2], shots + refused, reach)][:12]:  # turned to see most of it
                    turned, worth = aim(rough, x[2], reach, few(ours))
                    if worth >= LEAST and not seen_before(turned, shots + refused, reach):
                        best.append((turned, worth, x[0]))
                    if len(best) == 3:
                        break
                view, share, target = max(best, key=lambda x: x[1]) if best else (None, 0, None)
                if share >= LEAST:
                    break
            if share < LEAST:
                print(f"   nothing important left after {i} shots", flush=True)
                break
            aimed.append(target)
            height = -(-view[:3, :3].T @ view[:3, 3])[1].item() / reach
            del rough
            rgb, coverage, drawn = photo(seen, view, SIZE)
            gap = gaps(1 - unsure(coverage).float(), grow=4)
            rgb, dots = dotless(rgb, coverage, gap)
            there, drawn_there, _ = draw(seen, view, SIZE)  # with the strays
            copy, painted_there, far = imagined(ours, view, SIZE)  # what earlier photos painted is shown to the painter, not imagined again
            copied = clean_copy(gap, painted_there, far)
            whole, gap = gap, gap & ~copied
            rgb = torch.where(copied[..., None], (copy / painted_there[..., None].clamp_min(0.05)).clamp(0, 1), rgb)
            drawn_all, coverage_all = torch.where(copied, far, drawn), torch.where(copied, 1.0, coverage)
            noise = noisy(rgb, gap, (there / drawn_there[..., None].clamp_min(0.05)).clamp(0, 1), drawn_there)
            del seen, there, drawn_there, copy, painted_there, far
            black = 100 * (coverage < 0.5).float().mean().item()
            near = guessed_depth(drawn_all, coverage_all, gap, view, geometry)
            words = caption_at(texts, target, rgb, coverage, drawn, gap, view, geometry)
            choose = time.time() - start
            print(f"     camera {height:+.2f} reaches up; told: {words}", flush=True)
            s, first_distance = {a: b.cpu() for a, b in s.items()}, first_distance.cpu()
            ours = ours and {a: b.cpu() for a, b in ours.items()}
            park()
            torch.cuda.empty_cache()
            t = time.time()
            painted = paint(rgb, gap, noise, near, folder, f"round{turn + 1}_shot{i + 1}", words)
            gap, whole = gap | dots, whole | dots  # the dots are closed in 3D too
            t = time.time() - t
            measured, sky = read(painted)
            s, first_distance = {a: b.cuda() for a, b in s.items()}, first_distance.cuda()
            ours = ours and {a: b.cuda() for a, b in ours.items()}
            redone = s["bad"] & inside(s, whole, view)
            sure_of = ~whole & (coverage > 0.9) & (drawn > 0) & ~sky & measured.isfinite()
            doubt = (drawn[sure_of] / measured[sure_of].clamp_min(1e-6)).log()[::7]
            doubt = (doubt - doubt.median()).abs().median().item() if len(doubt) else 1.0
            if doubt > DOUBT:  # the painter or the camera made nonsense of it: the depth model sees another room
                print(f"   round {turn + 1} photo {i + 1} thrown away: its depth differs {100 * doubt:.0f} % from the known one, {time.time() - start:.1f} s", flush=True)
                refused.append((view, None, None))
                continue
            distance = aligned(measured, sky, drawn_all, coverage_all, gap)
            painted = match_floor(painted, rgb, gap, coverage, drawn, distance, view, geometry)
            Image.fromarray((painted.cpu().numpy() * 255).round().astype("u1")).save(folder / f"round{turn + 1}_shot{i + 1}_after.png")
            distance = torch.where(copied, drawn_all, distance)
            new = new_gaussians(painted, distance, sky & ~copied, whole, view, geometry, first_distance, [(x[0], d) for x, d in zip(shots, depths)])
            blocks = in_front(s, view, distance, gap)
            s["front"] = s["front"] | blocks
            s = tidy(s, redone, s["move"])
            s["changed"], s["bad"] = s["changed"] | redone, s["bad"] & ~redone
            s = {a: torch.cat([s[a], new[a]]) for a in s}
            mine = seen_at(view, new["means"])
            ours = together(ours, {a: x[gap[mine[0], mine[1]]] for a, x in new.items()}, view)
            shots.append((view, painted.cpu(), gap.cpu()))
            depths.append(torch.where(~whole & (coverage > 0.9) & (drawn > 0), drawn, distance).cpu())
            print(f"   round {turn + 1} shot {i + 1}: {100 * gap.float().mean().item():.1f} % of the picture imagined, {100 * copied.float().mean().item():.1f} % copied from earlier photos ({black:.1f} % was black), {loose:,} strays as noise, "
                  f"{len(new['means']):,} added, {int(blocks.sum()):,} old ones in front of them, {time.time() - start:.1f} s (choosing {choose:.1f}, painting {t:.1f})", flush=True)
        if len(shots) == before:
            break
        if not painted_before:
            keep_stage(f"round{turn + 1}_photos", s=s, shots=shots, aimed=aimed, depths=depths, turn=turn, before=before, texts=texts, photos=True)
        faces = [refit.look(y, 0) for y in (0, 90, 180, 270)] + [refit.look(0, 89.9), refit.look(0, -89.9)]
        worst = refit.error(s, faces, geometry).masked_fill(s["made"], -1)
        free = s["made"] | s["changed"]
        free[worst.topk(int(SHARE * int((~s["made"]).sum()))).indices] = True
        s["loose"] = stray(s) | s["front"]  # they take part in the refit, and may fade away there
        s["free"] = free | s["loose"]
        if SPLIT:
            s = split(s, geometry, shots)
        free = s.pop("free")
        old = {k: v[~free] for k, v in s.items()}
        new = settle(old, {k: v[free] for k, v in s.items()}, geometry, shots)
        s = {k: torch.cat([old[k], new[k]]) for k in s}
        del old, new, s["loose"]
        s["changed"], s["front"] = torch.zeros_like(s["changed"]), torch.zeros_like(s["front"])
        s = prune(balance(s), shots, geometry, reach, turn)
        print(f"   round {turn + 1}: {len(shots) - before} shots, {time.time() - began:.1f} s", flush=True)
        keep_stage(f"round{turn + 1}", s=s, shots=shots, aimed=aimed, depths=depths, turn=turn + 1, before=len(shots), texts=texts, photos=False)
    s = polish({k: s[k] for k in refit.KEYS}, geometry)
    s["shN"] = s["sh0"].new_empty((len(s["sh0"]), 0, 3))
    assert all(v.isfinite().all() for v in s.values())
    return nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in s.items()})


def reader(orb):
    """Distances of one normal photo, 90 degrees wide, from the depth model of the panorama step."""
    def read(rgb):
        orb.to("cuda")
        out = orb.depth._loaded().infer(rgb.permute(2, 0, 1)[None], fov_x=torch.tensor([90.0], device="cuda"), apply_mask=False, resolution_level=9, refine_steps=1)
        return out["points"][0].norm(dim=-1).float(), ~out["mask"][0].bool()

    return read


def install():
    """Call before refit_splats.install(): the clues are read before gaussians are split. Needs SHOT_COMMAND; pictures and logs go to SHOTS_FOLDER."""
    if not SHOTS or "SHOT_COMMAND" not in os.environ:
        return
    import mundus.model.fast as model
    from mundus.fast import splats as layout
    from mundus.types.world import World

    base, build, long, seen = model.FastSplats, model.FastModel._build, layout.LONG_FILLERS, {}

    def fillers(c, jump, budget):  # Mundus hides gaps with stretched gaussians: here they are only clues
        seen["fillers"] = long(c, jump, budget)
        return layout._Fillers(*(c.radius.new_empty((0, n)) for n in (3, 3, 4, 3)))

    class ClueSplats(base):
        def forward(self, x):
            s = super().forward(x)
            f = seen.pop("fillers")
            start = time.time()
            with torch.no_grad():
                seen["clues"] = c = clues({"means": torch.cat([s["means"], f.means]), "scales": torch.cat([s["scales"], f.scales.log()]), "quats": torch.cat([s["quats"], f.quats])})
            print(f"   clues: {c.stretched:,} gaussians stretched towards the user, {len(c.near):,} of them alone, {time.time() - start:.2f} s", flush=True)
            return s

    def imagined(self, source, target, prompt, iterations):
        world = build(self, source, target, prompt, iterations)
        orb = self.geometry.activate(self.device, self._read).orb
        folder = Path(os.environ["SHOTS_FOLDER"])
        folder.mkdir(parents=True, exist_ok=True)
        start = time.time()
        found = seen.pop("clues")
        keep_stage("start", splats={k: world.splats[k] for k in refit.KEYS}, geometry={k: getattr(world.geometry, k) for k in ("rgb", "distance", "normal", "mask", "sky_mask")}, clues=vars(found))
        with torch.no_grad():
            splats = imagine(world.splats, world.geometry, found, reader(orb), lambda: orb.to("cpu"), folder)
        print(f"   shots: {len(splats['means']):,} gaussians in total, {time.time() - start:.1f} s", flush=True)
        return World(world.panorama, world.geometry, splats)

    layout._fillers, model.FastSplats, model.FastModel._build = fillers, ClueSplats, imagined
