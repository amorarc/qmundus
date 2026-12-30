"""Run mundus.sample inside a fixed amount of GPU memory, so the 3D step fits a small card.

GPU_LIMIT_MIB (default 7100) is the most the whole process may use. PyTorch is hard-capped below it, and Orb, which sizes
its batches by the free memory it sees, is shown only what is left of the limit. Prints time and memory of each stage.
"""
import os, sys, time
import torch

MIB = 2**20
LIMIT = int(os.environ.get("GPU_LIMIT_MIB", "7100")) * MIB
CONTEXT = 450 * MIB  # what CUDA itself takes, outside PyTorch
torch.cuda.memory._set_allocator_settings("expandable_segments:True")
real = torch.cuda.mem_get_info
free, total = real()
torch.cuda.set_per_process_memory_fraction(min(1.0, (LIMIT - CONTEXT) / total))


def mem_get_info(device=None):
    free, total = real(device)
    return max(0, min(free, LIMIT - CONTEXT - torch.cuda.memory_reserved(device))), min(total, LIMIT)


torch.cuda.mem_get_info = mem_get_info
import orb.model as orb_model
from orb.stages.fuse import Fusion

tick, fuse = orb_model.Clock.tick, Fusion.forward


def report(self, name):
    tick(self, name)
    print(f"   stage {name:8s} {self.timings[name]:7.2f} s  peak {torch.cuda.max_memory_allocated() // MIB} MiB", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


orb_model.Clock.tick = report

# Speed, without visible change: the depth refiner in half precision (distances differ by 0.01 %, median) ...
from orb.stages.depth import moge3

load = moge3.load_moge3


def load_moge3(*args):
    model = load(*args)
    refine = model.refiner.forward

    def forward(*a, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return refine(*a, **k)

    model.refiner.forward = forward
    return model


moge3.load_moge3 = load_moge3
# ... and less effort spent on squeezing the lossless pictures of world.sog (same pixels, 1 % larger).
import imageio.v2 as imageio
from fornax.training.save.compression.sog import _utils

_utils._write_webp = lambda path, img: imageio.imwrite(path, img.astype("uint8"), lossless=True, quality=75)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("ORIGINAL_SPLATS") != "1":
    import better_splats

    better_splats.install()
    import sky_splats

    sky_splats.install()
    import shots_splats

    shots_splats.install()
    import clean_splats

    clean_splats.install()  # with the refit
    import walk_splats

    walk_splats.install()
from mundus.sample import main

if __name__ == "__main__":
    sys.exit(main())
