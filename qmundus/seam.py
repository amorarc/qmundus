"""Blend the 32 px the image extends past the 360-degree seam, as iris-360 does. Usage: seam.py RAW OUT"""
import sys
import numpy as np
from PIL import Image
a = np.asarray(Image.open(sys.argv[1]).convert("RGB")).astype("f4")
assert a.shape == (1600, 3232, 3), a.shape
k = (np.arange(32) / 32).reshape(1, -1, 1)
a[:, :32] = a[:, -32:] * (1 - k) + a[:, :32] * k
Image.fromarray(a[:, :3200].round().clip(0, 255).astype("u1")).save(sys.argv[2])
