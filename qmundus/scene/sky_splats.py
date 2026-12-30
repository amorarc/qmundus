"""A better sky, and smoother plain surfaces. Changes Mundus and Orb in memory only, not their files.

1. sort_out(): between nets, masts and branches the depth model is unsure what is sky. There, a pixel with the colour of the
   sky around it is sky, and any other belongs to the nearest thing.
2. dome(): all of the sky is one distance away, behind everything. Mundus bends it down to whatever stands in front of it,
   so it slides and tears when the camera moves.
3. sky_gaussians(): the sky goes on a little behind things, in the colours beside them, so that a move shows sky there and
   no black. Where it is plain, one wide gaussian takes the place of 4, 16, 64 or 256 small ones, whose grid can be seen.
4. plain(): where a surface has no texture, its gaussians are wider and not sharpened, for the same reason (better_splats).
SKY=0 turns all of this off.
"""
import math, os, time
from dataclasses import replace

import cv2
import torch
import torch.nn.functional as F
from torch import nn

ON = os.environ.get("SKY", "1") == "1"
UNSURE = (0.02, 0.98)  # probabilities of a surface between which the depth model is not believed
ALIKE = 0.10  # a colour this near to that of the sky, in every channel, is sky
RIM = 4  # pixels
SPECK = 3e-5  # share of the panorama below which a thing alone in the sky is part of it
BEHIND = 12.0  # degrees the sky goes on behind things
PLAIN = 2.5 / 255  # colours of a block may differ this much from its mean to become one gaussian
WIDTH = 0.85  # width of a sky gaussian, in blocks
LEVELS = 5  # blocks of 1, 2, 4, 8 and 16 samples
FACE = 800  # samples along a side of the cube
SH_C0 = 0.28209479177387814
seen = {}


def dome(geometry):
    """How far away the sky is: behind everything, and never near."""
    d = geometry.distance[geometry.valid & geometry.distance.isfinite()]
    return max(150.0, 1.3 * torch.quantile(d[:: max(1, len(d) // 1_000_000)], 0.9995).item())


def pad(x, r):
    """Wrap around the sides, repeat at the poles."""
    return F.pad(F.pad(x, (r, r, 0, 0), mode="circular"), (0, 0, r, r), mode="replicate")


def grow(mask, r):
    x = mask[None, None].float()
    while r > 0:
        k = min(r, 15)
        x, r = F.max_pool2d(pad(x, k), 2 * k + 1, 1), r - k
    return x[0, 0] > 0


def sky_colours(rgb, sky):
    """The colours of the sky, continued smoothly where something stands in front of it."""
    from mundus.fast.sky import _fill_holes, _resize

    clean = ~grow(~sky, 3)  # the last pixels before a thing have some of its colour
    size, out = (400, 800), []
    cover = F.adaptive_avg_pool2d(clean[None].float(), size)[0]
    for c in rgb.float().unbind(-1):
        low = F.adaptive_avg_pool2d(torch.where(clean, c, 0.0)[None], size)[0] / cover.clamp_min(1e-6)
        out.append(_resize(_fill_holes(low, cover > 0.5), tuple(sky.shape)))
    return torch.stack(out, -1), clean


def nearest_known(values, known, steps=64):
    """Give each unknown pixel the value of the nearest known one, up to `steps` pixels away: nothing in between."""
    values, known = torch.where(known, values, 0.0), known.clone()
    for _ in range(steps):
        if known.all():
            break
        far = torch.where(known, values, torch.inf)[None, None]
        low = -F.max_pool2d(-pad(far, 1), 3, 1)[0, 0]
        new = ~known & low.isfinite()
        if not new.any():
            break
        values, known = torch.where(new, low, values), known | new
    return values, known


def specks(thing):
    """Tiny things that hang alone in the sky: they would float in the air as soon as the camera moves."""
    count, label, stats, _ = cv2.connectedComponentsWithStats(thing.cpu().numpy().astype("uint8"), connectivity=8)
    small = stats[:, cv2.CC_STAT_AREA] < SPECK * thing.numel()
    small[0] = False
    return torch.from_numpy(small[label]).to(thing.device)


def sort_out(geometry, probability):
    sky, valid = geometry.sky_mask, geometry.valid & geometry.distance.isfinite() & (geometry.distance > 0)
    if sky.float().mean() < 0.005 or not valid.any():
        return geometry
    p = probability.float()
    if p.shape != sky.shape:
        p = F.interpolate(p[None, None], sky.shape, mode="bilinear", align_corners=False)[0, 0]
    unsure = ((p > UNSURE[0]) & (p < UNSURE[1])) | ~(sky | valid)
    unsure |= grow(sky, RIM)  # the last pixels of a thing often have the colour of the sky, and would float beside it
    near = grow(sky & (p < UNSURE[0]), 160)  # far from any sure sky it is a surface, whatever its colour
    colours, _ = sky_colours(geometry.rgb, sky & (p < 0.1))
    alike = (geometry.rgb.float() - colours).abs().amax(-1) < ALIKE
    to_sky = unsure & near & alike
    new_sky = (sky & ~unsure) | to_sky | (sky & unsure & alike)
    new_sky = new_sky | specks(~new_sky)
    thing = ~new_sky
    distance, known = nearest_known(torch.where(valid, geometry.distance, 0.0), valid & thing)
    new_sky = new_sky | (thing & ~known)
    thing = ~new_sky
    print(f"   sky: {(new_sky & ~sky).float().mean() * 100:.2f} % of the panorama was a surface or a hole and is sky, {(sky & thing).float().mean() * 100:.2f} % the other way", flush=True)
    return replace(geometry, distance=torch.where(thing, distance, torch.inf), mask=thing, sky_mask=new_sky)


def complete_distance(geometry):
    """In place of Mundus's: the sky is a dome, and holes in things take the distance beside them."""
    valid = geometry.valid & geometry.distance.isfinite() & (geometry.distance > 0)
    if not (geometry.sky_mask.any() and valid.any()):
        return seen["complete"](geometry)
    far = dome(geometry)
    distance, known = nearest_known(torch.where(valid, geometry.distance.float(), 0.0), valid | geometry.sky_mask)
    if not known.all():
        distance = torch.where(known, distance, seen["complete"](geometry))
    return torch.where(geometry.sky_mask, far, distance.clamp_max(0.8 * far))


def sample(image, rays, mode="bilinear"):
    """Read a (C, H, W) panorama along rays."""
    height, width = image.shape[1:]
    col = (0.5 + torch.atan2(rays[..., 0], rays[..., 2]) / math.tau) * width + 1
    row = (-rays[..., 1]).clamp(-1, 1).acos() / math.pi * height
    grid = torch.stack([col / (width + 2) * 2 - 1, row / height * 2 - 1], -1)
    x = F.pad(image[None], (1, 1, 0, 0), mode="circular")
    return F.grid_sample(x, grid.view(1, -1, grid.shape[-2], 2), mode=mode, padding_mode="border", align_corners=False)[0].view(len(image), *rays.shape[:-1])


def sky_gaussians(geometry):
    from mundus.fast.surfels import quaternion

    far, sky = dome(geometry), geometry.sky_mask
    height, width = sky.shape
    colours, clean = sky_colours(geometry.rgb, sky)
    picture = torch.where(sky[..., None], geometry.rgb.float(), colours).permute(2, 0, 1)
    behind = grow(sky, round(BEHIND / 180 * height))
    behind[int(height * 0.52):] &= grow(sky, 3)[int(height * 0.52):]  # below the horizon there is ground behind things
    centres = ((torch.arange(FACE, device="cuda") + 0.5) / FACE * 2 - 1) * math.pi / 4
    y, x = torch.meshgrid(centres, centres, indexing="ij")  # equal angles: every sample is as large as the others
    a, b, one = x.tan(), y.tan(), torch.ones_like(x)
    rays = F.normalize(torch.stack([torch.stack(f, -1) for f in ((a, b, one), (one, b, -a), (-a, b, -one), (-one, b, a), (a, -one, b), (a, one, -b))]), dim=-1)
    rgb = sample(picture, rays)  # 3, 6, FACE, FACE
    use = sample(behind[None].float(), rays, "nearest")[0] > 0.5
    left, parts = use.clone(), []
    for level in reversed(range(LEVELS)):
        n = 2**level
        if level:
            c = F.avg_pool2d(rgb.transpose(0, 1), n).transpose(0, 1)
            whole = lambda v: F.interpolate(v, scale_factor=n, mode="nearest")  # noqa: E731
            off = F.max_pool2d((rgb.transpose(0, 1) - whole(c.transpose(0, 1))).abs(), n).amax(1)
            good = (-F.max_pool2d(-left[:, None].float(), n)[:, 0] > 0.5) & (off < PLAIN)
            left &= ~(whole(good[:, None].float())[:, 0] > 0.5)
            r = F.normalize(F.avg_pool2d(rays.permute(0, 3, 1, 2), n).permute(0, 2, 3, 1), dim=-1)
        else:
            c, good, r = rgb, left, rays
        parts.append((r[good], c[:, good].T, torch.full((int(good.sum()),), float(level), device="cuda")))
    ray, colour, level = (torch.cat(v) for v in zip(*parts))
    distance = far * (1 + 0.04 * level)  # the wide ones behind: they never cover the detail beside them
    up = F.one_hot(ray.abs().argmin(-1), 3).float()
    side = F.normalize(torch.linalg.cross(ray, up), dim=-1)
    flat = WIDTH * 2**level * (math.pi / 2 / FACE) * distance
    means = ray * distance[:, None]
    print(f"   sky: {len(ray):,} gaussians {far:.0f} m away, " + ", ".join(f"{(level == v).sum():,} of {2**v}" for v in range(LEVELS)), flush=True)
    return {
        "means": means, "scales": torch.stack([flat, flat, 1e-3 * flat], -1).log(),
        "quats": quaternion(torch.stack([side, torch.linalg.cross(ray, side), ray], -1)),
        "opacities": torch.full_like(flat, 0.97).logit(), "sh0": ((colour - 0.5) / SH_C0)[:, None],
    }


def plain(cube):
    """Between 0 and 1: how free of texture the picture is around each sample of a cube."""
    x = cube.rgb.permute(0, 3, 1, 2)
    p = lambda v: F.pad(v, (2, 2, 2, 2), mode="replicate")  # noqa: E731
    spread = (F.max_pool2d(p(x), 5, 1) + F.max_pool2d(p(-x), 5, 1)).amax(1)
    return ((10 / 255 - spread) / (6 / 255)).clamp(0, 1)


def install():
    """Call after better_splats.install() and before those that work on finished gaussians."""
    if not ON:
        return
    import mundus.fast.cube as cube
    import mundus.fast.sky as sky
    import mundus.geometry as reading
    import mundus.model.fast as model
    from orb.stages.sky.sky import Sky

    find, read, base = Sky.forward, reading.OrbGeometry.forward, model.FastSplats

    def forward(self, *args, **more):
        out = find(self, *args, **more)
        seen["probability"] = out.probability
        return out

    def geometry(self, x):
        with torch.inference_mode(False), torch.no_grad():
            out = read(self, x)
            copy = lambda v: v.clone()  # noqa: E731
            out = replace(out, **{k: copy(getattr(out, k)) for k in ("rgb", "distance", "normal", "mask", "sky_mask")})
            return sort_out(out, seen.pop("probability").clone())

    class SkySplats(base):
        def forward(self, x):
            s = super().forward(x)
            if not x.sky_mask.any() or not x.valid.any():
                return s
            start = time.time()
            with torch.no_grad():
                thing = s["means"].norm(dim=-1) < 0.9 * dome(x)
                new = sky_gaussians(x)
                out = {k: torch.cat([s[k][thing], v]) for k, v in new.items()}
            out["shN"] = out["sh0"].new_empty((len(out["sh0"]), 0, 3))
            print(f"   sky: {(~thing).sum():,} gaussians replaced, {len(out['means']):,} in total, {time.time() - start:.1f} s", flush=True)
            return nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in out.items()})

    seen["complete"] = sky.complete_distance
    sky.complete_distance = cube.complete_distance = complete_distance
    Sky.forward, reading.OrbGeometry.forward, model.FastSplats = forward, geometry, SkySplats
