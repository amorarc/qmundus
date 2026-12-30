"""Fill what the panorama could not see: move the camera, paint the gaps, add gaussians there only.

For each of MOVES (default 4: right, left, forward, back) camera positions, MOVE_SHARE (0.5) of the way to the nearest things:
1. draw the scene as a panorama from there and find the gaps;
2. paint them with the 4-bit panorama model (stable-diffusion.cpp), from the same prompt; the rest of the picture is kept;
3. measure the distances of the painted picture and line them up with the scene around each gap;
4. add gaussians in the gaps. One that would stand in front of what the first panorama shows is pushed behind it.
At the end the new gaussians, and the old ones they show through (SETTLE_SHARE, 20 %), are refitted (SETTLE_STEPS, 250) to the
first panorama and to the painted pictures.
"""
import math, os, subprocess, time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

import refit_splats as refit

MOVES, SHARE = int(os.environ.get("MOVES", "4")), float(os.environ.get("MOVE_SHARE", "0.5"))
SETTLE = int(os.environ.get("SETTLE_STEPS", "250"))
SETTLE_SHARE = float(os.environ.get("SETTLE_SHARE", "0.2"))
WIDTH, HEIGHT, FACE = 2048, 1024, 1024
PLACES = ((1, 0), (-1, 0), (0, 1), (0, -1), (0.7, 0.7), (-0.7, -0.7), (0.7, -0.7), (-0.7, 0.7))
CUBE = [refit.look(y, 0) for y in (0, 90, 180, 270)] + [refit.look(0, 89.9), refit.look(0, -89.9)]


def rays():
    lon = ((torch.arange(WIDTH, device="cuda") + 0.5) / WIDTH - 0.5) * math.tau
    lat = ((torch.arange(HEIGHT, device="cuda") + 0.5) / HEIGHT)[:, None] * math.pi
    return torch.stack([lat.sin() * lon.sin(), -lat.cos().expand(HEIGHT, WIDTH), lat.sin() * lon.cos()], -1)


def panorama(s, place):
    """Colours, coverage and distance of the scene seen from a place."""
    from fornax.rendering import rasterization

    f, ray = FACE / 2, rays()
    k = torch.tensor([[[f, 0, f], [0, f, f], [0, 0, 1.0]]], device="cuda")
    out, best = torch.zeros(HEIGHT, WIDTH, 5, device="cuda"), torch.full((HEIGHT, WIDTH), -1.0, device="cuda")
    for view in CUBE:
        view = view.clone()
        view[:3, 3] = -view[:3, :3] @ place
        c, a, _ = rasterization(s["means"], F.normalize(s["quats"], dim=-1), s["scales"].exp(), s["opacities"].sigmoid(),
                                (s["sh0"][:, 0] * refit.SH_C0 + 0.5).clamp(0, 1), view[None], k, FACE, FACE, near_plane=0.01, far_plane=1e6, render_mode="RGB+ED")
        q = ray @ view[:3, :3].T
        z = q[..., 2].clamp_min(1e-6)
        seen = F.grid_sample(torch.cat([c[0, ..., :3], a[0], c[0, ..., 3:]], -1).permute(2, 0, 1)[None], (q[..., :2] / z[..., None])[None],
                             mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
        seen[..., 4] /= z
        nearer = q[..., 2] > best
        out, best = torch.where(nearer[..., None], seen, out), torch.where(nearer, q[..., 2], best)
    return out[..., :3], out[..., 3], out[..., 4]


def gaps(coverage, grow=5, least=60):
    m = cv2.morphologyEx((coverage < 0.6).cpu().numpy().astype("u1"), cv2.MORPH_CLOSE, np.ones((5, 5), "u1"))
    _, label, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = stats[:, 4] >= least
    keep[0] = False
    return torch.from_numpy(cv2.dilate(keep[label].astype("u1"), np.ones((2 * grow + 1,) * 2, "u1")) > 0).cuda()


def paint(rgb, gap, folder, name):
    """The picture with its gaps painted. PAINT_COMMAND is the stable-diffusion.cpp call, set by run_fast_8gb.sh."""
    save = lambda x, f: Image.fromarray((x.cpu().numpy() * 255).round().astype("u1")).save(f)  # noqa: E731
    save(rgb, folder / f"{name}_in.png"), save(gap.float(), folder / f"{name}_mask.png")
    out = folder / f"{name}_painted.png"
    with open(folder / f"{name}.log", "w") as log:
        subprocess.run([os.environ["PAINT_COMMAND"], str(folder / f"{name}_in.png"), str(folder / f"{name}_mask.png"), str(out)], stdout=log, stderr=log, check=True)
    new = torch.from_numpy(np.asarray(Image.open(out).convert("RGB")).copy()).cuda().float() / 255
    soft = F.avg_pool2d(gap.float()[None, None], 5, 1, 2)[0, 0, ..., None]
    return rgb * (1 - soft) + new * soft


def spread(values, known):
    """Carry values smoothly from the known pixels into the others."""
    from mundus.fast.sky import _fill_holes

    return _fill_holes(torch.where(known, values, 0.0), known)


def aligned(measured, sky, drawn, coverage, gap):
    """Measured distances, bent smoothly to meet the drawn ones around the gaps; the sky gets the sky's distance."""
    near_gap = F.max_pool2d(gap.float()[None, None], 9, 1, 4)[0, 0] > 0
    known = (coverage > 0.9) & ~near_gap & (drawn > 0)
    solid = known & ~sky & measured.isfinite()
    logs = drawn.clamp_min(1e-6).log()
    offset = torch.where(solid, logs - measured.clamp_min(1e-6).log(), 0.0)
    middle = offset[solid][::7].median()
    offset = spread((offset - middle).clamp(-0.4, 0.4), solid & ((offset - middle).abs() < 0.4)) + middle
    out = torch.where(measured.isfinite(), measured, 1.0).clamp_min(1e-6).log() + offset
    if (sky & gap).any():
        far = known & sky
        above = spread(logs, far) if far.any() else torch.full_like(logs, logs[known].max() + 1)
        out = torch.where(sky | ~measured.isfinite(), above, out)
    return out.exp()


def new_gaussians(rgb, distance, sky, gap, place, geometry, first_distance):
    from mundus.fast import cube as cubes, surfels as discs

    ray = cubes.cube_rays(WIDTH // 4, "cuda")
    col = ((0.5 + torch.atan2(ray[..., 0], ray[..., 2]) / math.tau).remainder(1) * WIDTH)
    row = (-ray[..., 1]).clamp(-1, 1).acos() * HEIGHT / math.pi
    at = row.long().clamp_max(HEIGHT - 1), col.long().remainder(WIDTH)
    c = cubes.Cube(ray, distance[at], cubes._bilinear(rgb, row, col), sky[at])
    d = discs.surfels(c)
    keep = gap[at].flatten().nonzero()[:, 0]
    means, scales = d.means[keep], d.scales[keep]
    behind, factor = torch.zeros(len(keep), dtype=torch.bool, device="cuda"), torch.ones(len(keep), 1, device="cuda")
    for push in (1, 1.05, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 2.5, 3, 4, 6):
        m = means * push + place
        r = m.norm(dim=-1)
        u = ((0.5 + torch.atan2(m[:, 0], m[:, 2]) / math.tau).remainder(1) * geometry.width).long().remainder(geometry.width)
        v = ((-m[:, 1] / r).clamp(-1, 1).acos() * geometry.height / math.pi).long().clamp_max(geometry.height - 1)
        fits = (r > 0.98 * first_distance[v, u]) & ~behind
        factor[fits], behind = push, behind | fits
    n = behind.nonzero()[:, 0]
    return {"means": (means * factor + place)[n], "scales": (scales * factor)[n].log(), "quats": d.quats[keep][n],
            "opacities": d.opacity[keep][n].logit(eps=1e-6), "sh0": ((d.rgb[keep][n] - 0.5) / refit.SH_C0)[:, None]}


def settle(old, new, geometry, painted):
    """Fit gaussians to the first panorama and to the painted pictures, without moving them."""
    rng, start = __import__("random").Random(0), time.time()
    learn = {k: new[k].detach().clone().requires_grad_() for k in refit.KEYS if k != "means"}
    first = learn["scales"].detach().clone()
    rates = {"sh0": 1e-2, "opacities": 8e-2, "scales": 1e-2, "quats": 1e-3}
    adam = torch.optim.Adam([{"params": [learn[k]], "lr": v} for k, v in rates.items()], eps=1e-15)
    with torch.enable_grad():
        for i in range(SETTLE):
            view = refit.look(rng.uniform(0, 360), math.degrees(math.asin(rng.uniform(-0.95, 0.95)))) if i % 4 else refit.look(90 * (i // 4 % 4), 0)
            picture = geometry
            if i % 2:  # every other step looks from one of the places of the walk
                place, picture = painted[i // 2 % len(painted)]
                view[:3, 3] = -view[:3, :3] @ place
            wrong = refit.draw({k: torch.cat([old[k], new["means"] if k == "means" else learn[k]]) for k in refit.KEYS}, view) - refit.panorama_view(picture, view)
            if picture is not geometry:  # the painted pictures are softer: only what they add counts
                wrong = wrong * refit.panorama_view(picture.gap, view)
            loss = wrong.abs().mean() + 0.5 * (wrong.diff(dim=0).abs().mean() + wrong.diff(dim=1).abs().mean())
            loss = loss + 0.02 * (learn["scales"] - first).clamp_min(0).mean()
            adam.zero_grad()
            loss.backward()
            adam.step()
    keep = learn["opacities"].detach().sigmoid() > 0.02
    print(f"   final refit: {int(keep.sum()):,} of {len(keep):,} kept, {time.time() - start:.1f} s", flush=True)
    return {k: (new["means"] if k == "means" else learn[k].detach())[keep] for k in refit.KEYS}


def walk(splats, geometry, read, park, folder):
    """read(rgb) gives (distance, sky) of a panorama; park() frees the card for the painter."""
    from mundus.fast.sky import complete_distance

    s = {k: splats[k].detach() for k in refit.KEYS}
    splats.clear()  # its only copy is s, which leaves the card while the painter works
    first_distance = complete_distance(geometry)
    solid = geometry.distance[geometry.mask]
    step = SHARE * solid[:: max(1, len(solid) // 1_000_000)].quantile(0.02).item()
    count, painted_views = len(s["means"]), []
    for i, (x, z) in enumerate(PLACES[:MOVES]):
        start = time.time()
        place = torch.tensor([x * step, 0, z * step], device="cuda")
        rgb, coverage, drawn = panorama(s, place)
        gap = gaps(coverage)
        share = 100 * gap.float().mean().item()
        if share < 0.1:
            continue
        s = {k: v.cpu() for k, v in s.items()}
        first_distance = first_distance.cpu()
        park()
        torch.cuda.empty_cache()
        t = time.time()
        painted = paint(rgb, gap, folder, f"move{i + 1}")
        t = time.time() - t
        measured, sky = read(painted)
        s = {k: v.cuda() for k, v in s.items()}
        first_distance = first_distance.cuda()
        new = new_gaussians(painted, aligned(measured, sky, drawn, coverage, gap), sky, gap, place, geometry, first_distance)
        s = {k: torch.cat([s[k], new[k]]) for k in s}
        painted_views.append((place, painted.cpu(), gap.cpu()))
        print(f"   move {i + 1}: {step * math.hypot(x, z):.2f} m, gaps {share:.1f} %, {len(new['means']):,} gaussians added, {time.time() - start:.1f} s (painting {t:.1f} s)", flush=True)
    if painted_views and SETTLE:
        view_of = lambda x: SimpleNamespace(rgb=x, width=WIDTH, height=HEIGHT)  # noqa: E731
        painted_views = [(p, view_of(rgb.cuda())) for p, rgb, _ in painted_views], [gap.cuda() for _, _, gap in painted_views]
        for (_, picture), gap in zip(*painted_views):
            picture.gap = view_of(gap.float()[..., None].expand(-1, -1, 3))
        painted_views = painted_views[0]
        with torch.no_grad():
            worst = refit.error(s, CUBE, geometry)
        free = torch.ones(len(worst), dtype=torch.bool, device="cuda")
        free[:count] = False
        free[worst[:count].topk(int(SETTLE_SHARE * count)).indices] = True
        old = {k: v[~free] for k, v in s.items()}
        new = settle(old, {k: v[free] for k, v in s.items()}, geometry, painted_views)
        s = {k: torch.cat([old[k], new[k]]) for k in s}
    s["shN"] = s["sh0"].new_empty((len(s["sh0"]), 0, 3))
    assert all(v.isfinite().all() for v in s.values())
    return nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in s.items()})


def install():
    """Walk after the scene of the first panorama is made. Needs PAINT_COMMAND; the pictures and logs go to WALK_FOLDER."""
    if not MOVES or "PAINT_COMMAND" not in os.environ:
        return
    import mundus.model.fast as model
    from mundus.fast import splats as layout
    from mundus.types.world import World
    from orb import Panorama
    from orb.stages.split.rig import icosphere_rig

    # Fillers hide gaps with smears; here the gaps are painted instead.
    layout._fillers = lambda c, jump, budget: layout._Fillers(*(c.radius.new_empty((0, n)) for n in (3, 3, 4, 3)))
    build = model.FastModel._build

    def walked(self, source, target, prompt, iterations):
        world = build(self, source, target, prompt, iterations)
        orb = self.geometry.activate(self.device, self._read).orb
        orb.split.rig, orb.depth.refine_steps, orb.depth.batch_size = icosphere_rig(12), 1, None  # enough for gaps

        def read(rgb):
            orb.to(self.device)
            seen = orb(Panorama(rgb), max_size=WIDTH, fusion_size=WIDTH)
            return seen.distance.float(), seen.sky_mask

        def park():
            orb.to("cpu")

        folder = Path(os.environ["WALK_FOLDER"])
        folder.mkdir(parents=True, exist_ok=True)
        start = time.time()
        with torch.no_grad():
            splats = walk(world.splats, world.geometry, read, park, folder)
        print(f"   walk: {len(splats['means']):,} gaussians in total, {time.time() - start:.1f} s", flush=True)
        return World(world.panorama, world.geometry, splats)

    model.FastModel._build = walked
