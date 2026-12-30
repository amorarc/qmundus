"""Split the gaussians where the scene is blurred and refit only their children to the panorama.

1. Draw the scene from the centre and compare it with the panorama: the REFIT_SHARE (15 %) with the largest error are picked.
2. Each is replaced by two narrower children, side by side.
3. Only the children are optimised (REFIT_STEPS, 150); all others stay as they are. Children may slide sideways but keep
   their measured distance, so the scene also holds when the camera moves.
REFIT_STEPS=0 turns it off. Needs fornax's CUDA renderer.
"""
import math, os, random, time
import torch
import torch.nn.functional as F
from torch import nn

SHARE, STEPS = float(os.environ.get("REFIT_SHARE", "0.15")), int(os.environ.get("REFIT_STEPS", "150"))
SIZE = 1024  # side of the pictures compared, 90 degrees wide: as sharp as the panorama
SH_C0 = 0.28209479177387814
KEYS = ("means", "scales", "quats", "opacities", "sh0")


def look(yaw, pitch):
    """World-to-camera matrix; the world has y down and z forward."""
    y, p = math.radians(yaw), math.radians(pitch)
    front = torch.tensor([math.sin(y) * math.cos(p), -math.sin(p), math.cos(y) * math.cos(p)])
    right = F.normalize(torch.linalg.cross(front, torch.tensor([0.0, -1.0, 0.0])), dim=0)
    view = torch.eye(4)
    view[:3, :3] = torch.stack([right, torch.linalg.cross(front, right), front])
    return view.cuda()


def draw(s, view):
    from fornax.rendering import rasterization

    f = SIZE / 2
    k = torch.tensor([[[f, 0, f], [0, f, f], [0, 0, 1.0]]], device="cuda")
    return rasterization(s["means"], F.normalize(s["quats"], dim=-1), s["scales"].exp(), s["opacities"].sigmoid(),
                         s["sh0"][:, 0] * SH_C0 + 0.5, view[None], k, SIZE, SIZE, near_plane=0.01, far_plane=1e6)[0][0]


def panorama_view(geometry, view):
    from mundus.fast.cube import _bilinear

    c = (torch.arange(SIZE, device="cuda") + 0.5) / (SIZE / 2) - 1
    y, x = torch.meshgrid(c, c, indexing="ij")
    ray = F.normalize(torch.stack([x, y, torch.ones_like(x)], -1), dim=-1) @ view[:3, :3]
    col = (0.5 + torch.atan2(ray[..., 0], ray[..., 2]) / math.tau).remainder(1) * geometry.width
    row = (-ray[..., 1]).clamp(-1, 1).acos() * geometry.height / math.pi
    return _bilinear(geometry.rgb.float(), row, col)


def error(s, faces, geometry):
    """For each gaussian, the difference with the panorama where it lies."""
    worst = torch.zeros(len(s["means"]), device="cuda")
    for view in faces:
        wrong = (draw(s, view) - panorama_view(geometry, view)).abs().mean(-1)
        wrong = F.avg_pool2d(wrong[None, None], 3, 1, 1)[0, 0]
        x, y, z = (s["means"] @ view[:3, :3].T).unbind(-1)
        inside = ((z > 0) & (x.abs() < z) & (y.abs() < z)).nonzero()[:, 0]
        to_pixel = lambda v: ((v[inside] / z[inside] + 1) * SIZE / 2).long().clamp(0, SIZE - 1)  # noqa: E731
        worst[inside] = worst[inside].maximum(wrong[to_pixel(y), to_pixel(x)])
    return worst


def children(s, chosen):
    """Two children side by side along the widest axis of each parent, narrower along it."""
    w, x, y, z = F.normalize(s["quats"][chosen], dim=-1).unbind(-1)
    turn = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z),
                        2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)
    scales = s["scales"][chosen].exp()
    widest = scales.argmax(-1, keepdim=True)
    side = turn.gather(2, widest[:, None].expand(-1, 3, 1))[..., 0] * scales.gather(1, widest)
    out = {k: torch.cat([s[k][chosen]] * 2) for k in KEYS}
    out["means"] = torch.cat([s["means"][chosen] - 0.6 * side, s["means"][chosen] + 0.6 * side])
    out["scales"] = torch.cat([scales.scatter(1, widest, scales.gather(1, widest) / 1.6).log()] * 2)
    return out


def refit(splats, geometry, join=0.0):
    start, rng = time.time(), random.Random(0)
    faces = [look(y, 0) for y in (0, 90, 180, 270)] + [look(0, 89.9), look(0, -89.9)]
    s = {k: splats[k].detach().clone() for k in KEYS}
    with torch.no_grad():
        chosen = error(s, faces, geometry).topk(int(SHARE * len(s["means"]))).indices
        keep = torch.ones(len(s["means"]), dtype=torch.bool, device="cuda")
        keep[chosen] = False
        new, fixed = children(s, chosen), {k: v[keep] for k, v in s.items()}
    del s
    first, first_scales = new["means"], new["scales"].clone()
    if join:  # children that touch no other are pulled a little to their neighbours, as custom-dev does
        import shots_splats as shots

        with torch.no_grad():
            everyone, size = torch.cat([first, fixed["means"]]), torch.cat([first_scales, fixed["scales"]]).exp().amax(-1, keepdim=True)
            near, index = shots.neighbours(everyone, torch.arange(len(first), device="cuda"), 3)
            touch = size[: len(first)] + size[index].mean(1)
            lonely = (near.mean(1) > touch[:, 0]).nonzero()[:, 0]
            middle, touch = everyone[index[lonely]].mean(1), touch[lonely]
            del everyone, size, near, index
        print(f"   lonely gaussians: {len(lonely):,}", flush=True)
    distance = first.norm(dim=-1, keepdim=True)
    ray, slide = first / distance, torch.zeros_like(first).requires_grad_()
    learn = {k: new[k].requires_grad_() for k in KEYS if k != "means"}
    rates = {"sh0": 2e-2, "opacities": 3e-2, "scales": 1e-2, "quats": 2e-3}
    adam = torch.optim.Adam([{"params": [slide], "lr": 2e-4}] + [{"params": [learn[k]], "lr": r} for k, r in rates.items()], eps=1e-15)
    decay = torch.optim.lr_scheduler.LambdaLR(adam, lambda i: 0.1 ** (i / STEPS))
    place = lambda: first + (slide - (slide * ray).sum(-1, keepdim=True) * ray) * distance  # noqa: E731  same distance

    with torch.enable_grad():
        for i in range(STEPS):
            pitch = math.degrees(math.asin(rng.uniform(-0.999, 0.999)))
            view = faces[i % 6] if i % 2 else look(rng.uniform(0, 360), pitch)
            wrong = draw({k: torch.cat([fixed[k], v]) for k, v in {**learn, "means": place()}.items()}, view) - panorama_view(geometry, view)
            loss = wrong.abs().mean() + 0.5 * (wrong.diff(dim=0).abs().mean() + wrong.diff(dim=1).abs().mean())
            loss = loss + 0.01 * (learn["scales"] - first_scales).clamp_min(0).mean()
            if join:
                loss = loss + join * ((place()[lonely] - middle).norm(dim=-1, keepdim=True) / touch - 1).clamp_min(0).sum() / len(first)
            adam.zero_grad()
            loss.backward()
            adam.step()
            decay.step()
    with torch.no_grad():
        out = {k: torch.cat([fixed[k], v.detach()]) for k, v in {**learn, "means": place()}.items()}
        assert all(v.isfinite().all() for v in out.values()), "refit gave numbers that are not finite"
    out["shN"] = out["sh0"].new_empty((len(out["sh0"]), 0, 3))
    print(f"   refit: {len(chosen):,} blurred gaussians split in two, {len(out['means']):,} in total, {time.time() - start:.1f} s", flush=True)
    return nn.ParameterDict({k: nn.Parameter(v, requires_grad=False) for k, v in out.items()})


def install(join=0.0):
    if not STEPS:
        return
    import mundus.model.fast as model

    base = model.FastSplats

    class RefitSplats(base):
        def forward(self, x):
            return refit(super().forward(x), x, join)

    model.FastSplats = RefitSplats
