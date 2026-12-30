"""What custom-dev does with loose and unused gaussians between its rounds, for fast, which has none.

1. tidy(), before the refit: gaussians alone at their distance are squashed and moved to the nearest real surface. From the
   centre they look the same; from the side they no longer float. The stretched ones, which custom-dev moves too, stay: they
   bridge the steps in depth, and here nobody paints the black holes they would leave.
2. prune(), after the refit: gaussians that draw nothing from the centre or from places around it are deleted.
The refit in between pulls lone gaussians to their neighbours (refit_splats). The sky takes no part. CLEAN=0 turns all of it off.
"""
import math, os, time

import torch
from torch import nn

import refit_splats as refit
import shots_splats as shots

ON = os.environ.get("CLEAN", "1") == "1" and not shots.SHOTS
AROUND = (1.0, 2.5)  # how far from the centre one still looks before a gaussian counts as unused, in reaches: past the nearest things too


def is_sky(s, geometry):
    from sky_splats import dome

    if not geometry.sky_mask.any() or not geometry.valid.any():
        return torch.zeros(len(s["means"]), dtype=torch.bool, device=s["means"].device)
    return s["means"].norm(dim=-1) > 0.9 * dome(geometry)


def finished(s):
    s["shN"] = s["sh0"].new_empty((len(s["sh0"]), 0, 3))
    return nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in s.items()})


@torch.no_grad()
def tidy(splats, geometry):
    start, sky = time.time(), is_sky(splats, geometry)
    thing = {k: splats[k].detach()[~sky] for k in refit.KEYS}
    share, move = shots.layers(thing)
    along, across = shots.lengths(thing)
    loose = (share < 0.2) & (along < 1.5 * across)
    if loose.any():
        thing = shots.tidy(thing, loose, move)
    print(f"   loose: {int(loose.sum()):,} gaussians brought to the nearest surface, {time.time() - start:.1f} s", flush=True)
    return finished({k: torch.cat([thing[k], splats[k].detach()[sky]]) for k in refit.KEYS})


def places(reach):
    """Cameras at the centre, sharp, and all around it, at half the size."""
    views = [(refit.look(y, p), shots.SIZE) for y in range(0, 360, 45) for p in (0, 50, -50)] + [(refit.look(0, p), shots.SIZE) for p in (89.9, -89.9)]
    for far in AROUND:
        for side in range(0, 360, 60):
            place = torch.tensor([math.sin(math.radians(side)), 0.0, math.cos(math.radians(side))], device="cuda") * far * reach
            for yaw in range(0, 360, 90):
                view = refit.look(yaw + side, -10)
                view[:3, 3] = -view[:3, :3] @ place
                views.append((view, shots.SIZE // 2))
    return views


def prune(splats, geometry):
    start = time.time()
    s = {k: splats[k].detach() for k in refit.KEYS}
    keep = (shots.drawn_most(s, places(shots.reach_of(geometry))) > shots.PRUNE) | is_sky(s, geometry)
    print(f"   pruning: {int((~keep).sum()):,} unused gaussians deleted, {int(keep.sum()):,} left, {time.time() - start:.1f} s", flush=True)
    return finished({k: v[keep] for k, v in s.items()})


def _add(change):
    import mundus.model.fast as model

    base = model.FastSplats

    class CleanSplats(base):
        def forward(self, x):
            return change(super().forward(x), x)

    model.FastSplats = CleanSplats


def install():
    """In place of refit_splats.install(), which it calls."""
    if ON:
        _add(tidy)
    refit.install(join=shots.JOIN if ON else 0.0)
    if ON:
        _add(prune)
