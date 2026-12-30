# qmundus

**Unofficial quantized version of [Mundus Dev](https://github.com/speridlabs/mundus-dev): a prompt in, a 3D scene out, on a card
with 8 GB.** The name is short for "quantized Mundus".

> This is an independent community fork. It is not a product of Sperid Labs or Black Forest Labs, and neither has endorsed,
> approved or validated it. Mundus and iris-360 are models by Sperid Labs, FLUX is by Black Forest Labs; their names are used here
> only to say what this is made from.

It has two variants:

| | `fast` | `custom-dev` |
| --- | --- | --- |
| What it does | One panorama and its gaussians, sharpened; loose ones are brought to a surface and unused ones deleted | The same, then rounds of camera shots: what the panorama could not see is found, repainted, turned into gaussians and refitted |
| What is hidden from the centre | Stays empty | Is imagined |

Requirements: Linux (x86-64), an NVIDIA GPU with 8 GB of memory and driver 580 or newer,
[uv](https://docs.astral.sh/uv/), and to build the two C++ programs once: `git`, `cmake`, `g++` and the
[CUDA toolkit](https://developer.nvidia.com/cuda-downloads) 12 or newer (`nvcc` in the `PATH`). The first run downloads
about 13 GB of models for `fast`, and 9 GB more for `custom-dev`.

`custom-dev` is not the `dev` of Mundus: it uses other models and another way to choose the cameras.

## Compared with the original

Measured on the same NVIDIA A10:

| | Mundus Dev `fast` (original) | qmundus `fast` | qmundus `custom-dev` |
| --- | --- | --- | --- |
| Time, loading included | 178.5 s | **89.6 s** | 510 s |
| Highest GPU memory | 19,777 MiB | **7,125 MiB** | **7,125 MiB** |
| Gaussians | 2.0 million | 2.8 million | 5.8 million |
| `world.sog` | 14.0 MB | 20.5 MB | 51.8 MB |
| Prompt | harbour | harbour | snowy village |

One run each, not a benchmark. The original and qmundus rewrote the harbour prompt in their own way, so their scenes are not the
same. The `dev` variant of Mundus Dev was not measured.

## Examples

All made by qmundus with seed 7. The views are drawn from the finished 3D scenes.

<p align="center"><img src="assets/qmundus/harbour-panorama.webp" width="100%" alt="360-degree panorama of a fishing harbour at sunset"><br>
<sub>“a small fishing harbour at sunset, painted wooden boats, stacked crates and nets on a stone quay”, the panorama</sub></p>

<p align="center"><img src="assets/qmundus/harbour-views.webp" width="100%" alt="Two views of the harbour scene from a camera moved to the right"><br>
<sub>The same scene in 3D, <code>fast</code>, from a camera moved to the right. Loose specks show around the cabin.</sub></p>

<p align="center"><img src="assets/qmundus/snow-panorama.webp" width="100%" alt="360-degree panorama of a snowy village at night"><br>
<sub>“a snowy village square at night, timber houses with lit windows, a stone well and string lights”, the panorama</sub></p>

<p align="center"><img src="assets/qmundus/snow-well.webp" width="100%" alt="The well and a house from a moved camera, fast on the left and custom-dev on the right"><br>
<img src="assets/qmundus/snow-gate.webp" width="100%" alt="The gate and the moon from a moved camera, fast on the left and custom-dev on the right"><br>
<sub>From a moved camera: <code>fast</code> on the left, <code>custom-dev</code> on the right. It fills gaps, and can also leave ragged edges
against the sky, or invent a blurred tree.</sub></p>

## Install and run

```bash
git clone -b qmundus https://github.com/amorarc/qmundus && cd qmundus
uv sync
tools/build_tools.sh   # stable-diffusion.cpp and llama.cpp: only once, about 15 minutes with 24 cores
uv run python -m qmundus --variant fast --out lake/ --prompt "a quiet alpine lake at dawn, a wooden pier"
uv run python -m qmundus --variant custom-dev --out library/ --prompt "an old library with wooden shelves"
```

Each run writes `panorama.png`, `world.sog` and `logs/summary.txt`, with the time and GPU memory of every step. `--help`
lists the options, such as `--rounds` and `--shots`. `QMUNDUS_MODELS` and `QMUNDUS_BIN` name folders with models and
programs you already have. The models are downloaded on the first run: the 4-bit iris-360 from
[amorarc/mundus-dev-GGUF](https://huggingface.co/amorarc/mundus-dev-GGUF), the others from their own repositories.

The package of Mundus Dev itself is here too, unchanged: [its original README](README-MUNDUS-DEV.md) describes it.

## What was changed

- New: `qmundus/`, `tools/build_tools.sh` and `tests/test_qmundus*.py`. `mundus/` is as Sperid Labs released it (`f6d984f`);
  qmundus replaces some of its functions in memory while it runs.
- The panorama is made by iris-360 `fast` quantized to 4 bits, the shots of `custom-dev` by FLUX.2 [klein] 4B.

## License

- The code, the original and the changes, is under the [Mundus Dev Open Weights License Agreement](LICENSE.md) of Sperid Labs.
- The 4-bit iris-360 is a modified FLUX.2 [klein] 9B model, **for noncommercial use only**: the
  [Iris 360 DEV licence](https://huggingface.co/speridlabs/iris-360/blob/main/LICENSE.md) and the
  [FLUX Non-Commercial License](https://huggingface.co/speridlabs/iris-360/blob/main/LICENSE-FLUX.md) apply.
- FLUX.2 [klein] 4B and the Qwen models are Apache 2.0.

Review what you generate before you share it, and say that it was made with AI where the law requires it.
