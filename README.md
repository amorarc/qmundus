# qmundus

**Unofficial quantized version of [Mundus Dev](https://github.com/speridlabs/mundus-dev): a prompt, photos or a panorama in, a 3D scene
out, on a card with 8 GB.** The name is short for "quantized Mundus".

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

## Inputs and outputs

| | Mundus Dev | qmundus |
|---|---|---|
| Text | Yes | Yes |
| 1 to 4 photos, with or without text | Yes | Yes |
| Your own 360° panorama | Yes | Yes |
| `world.sog` | Yes | Yes |
| `world.ply` | Yes | Yes |

## Models

| Model | What it does | Weights | Size | Variant | Licence |
|---|---|---|---|---|---|
| [iris-360](https://huggingface.co/speridlabs/iris-360) `fast` | Paints the panorama | Q4_K_M, quantized for qmundus | 5.91 GB | both | Iris 360 DEV and FLUX, noncommercial |
| [Qwen3-8B](https://huggingface.co/unsloth/Qwen3-8B-GGUF) | Rewrites the prompt, and encodes it for iris-360 | 4-bit GGUF by Unsloth | 5.14 GB | both | Apache 2.0 |
| [iris-360 VAE](https://huggingface.co/speridlabs/iris-360) | Turns what the painters make into pixels | As released | 0.17 GB | both | As iris-360 |
| [MoGe-3](https://huggingface.co/speridlabs/mundus-dev/tree/main/moge-3-vitl) | Measures the depth of the panorama | As released with Mundus Dev | 1.48 GB | both | [MIT and Apache 2.0](https://huggingface.co/speridlabs/mundus-dev/blob/main/moge-3-vitl/LICENSE.txt) |
| [FLUX.2 [klein] 4B](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF) | Repaints what the panorama could not see | 8-bit GGUF by Unsloth | 4.30 GB | `custom-dev` | Apache 2.0 |
| [Qwen3-4B](https://huggingface.co/unsloth/Qwen3-4B-GGUF) | Encodes the text for FLUX.2 [klein] 4B | 4-bit GGUF by Unsloth | 2.55 GB | `custom-dev` | Apache 2.0 |
| [Qwen3.5-2B](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF) | Describes the surfaces for the repainting | 4-bit GGUF by Unsloth, its image part in 16 bits | 2.01 GB | `custom-dev` | Apache 2.0 |

About 13 GB for `fast` and 9 GB more for `custom-dev`, downloaded on the first run from the pages linked above; the 4-bit iris-360
is in [amorarc/mundus-dev-GGUF](https://huggingface.co/amorarc/mundus-dev-GGUF). The models that the `dev` variant of Mundus Dev fills hidden
areas with are not used.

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

By what the scene starts from, on the same card, one run each:

| Start | Variant | Time, loading included | Highest GPU memory |
|---|---|---|---|
| A prompt | `fast` | 87 s | 7,125 MiB |
| 1 photo | `fast` | 118 s | 7,211 MiB |
| 2 photos and a prompt | `fast` | 134 s | 7,201 MiB |
| 4 photos | `fast` | 169 s | 7,255 MiB |
| 4 photos, the original Mundus Dev | `fast` | 234 s | 17,955 MiB |
| A panorama of 8192 x 4096 | `fast` | 32 s | 4,839 MiB |
| A panorama of 8192 x 4096 | `custom-dev` | 339 s | 7,300 MiB |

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

### Gallery

Test scenes as they came out, flaws included: the panorama on top, and three views of the 3D scene from a camera moved from its centre.

<p align="center"><img src="assets/qmundus/gallery-lake.webp" width="100%" alt="Panorama and views of an alpine lake at dawn"><br>
<sub>From a prompt, <code>fast</code>: “a quiet alpine lake at dawn, a wooden pier”</sub></p>

<p align="center"><img src="assets/qmundus/gallery-desert.webp" width="100%" alt="Panorama and views of a red sandstone canyon"><br>
<sub>From a prompt, <code>fast</code>: a red sandstone canyon in the desert at midday</sub></p>

<p align="center"><img src="assets/qmundus/gallery-room.webp" width="100%" alt="Panorama and views of a guest room"><br>
<sub>From a real panorama, <code>fast</code>: Lythwood Room, by Poly Haven (CC0)</sub></p>

<p align="center"><img src="assets/qmundus/gallery-room-custom.webp" width="100%" alt="The same guest room made with custom-dev"><br>
<sub>The same panorama, <code>custom-dev</code></sub></p>

<p align="center"><img src="assets/qmundus/gallery-photos.webp" width="100%" alt="Four photos, the real room, and the rooms made from photos"><br>
<sub>From photos cut from that panorama, <code>fast</code>: the four photos, the real room, and what qmundus made of four, one, and two with a prompt. Four photos were tried with two seeds and this is the better one: the other put the beds in the wrong place</sub></p>

<p align="center"><img src="assets/qmundus/gallery-photos-scene.webp" width="100%" alt="Panorama and views of the room made from four photos"><br>
<sub>The scene made from the four photos, in 3D</sub></p>

## Install and run

```bash
git clone -b qmundus https://github.com/amorarc/qmundus && cd qmundus
uv sync
tools/build_tools.sh   # stable-diffusion.cpp and llama.cpp: only once, about 15 minutes with 24 cores
uv run python -m qmundus --variant fast --out lake/ --prompt "a quiet alpine lake at dawn, a wooden pier"
uv run python -m qmundus --variant custom-dev --out library/ --prompt "an old library with wooden shelves"
```

From photos of a place, up to four, with a prompt or without one. The first photo is put straight ahead, and the prompt says what
the photos do not show. The room is imagined from the photos, not measured: it resembles the real one, it is not a copy of it.
The result changes a lot with `--seed`, so try another one when things are in the wrong place:

```bash
uv run python -m qmundus --variant fast --out room/ --image window.jpg --image door.jpg --prompt "a cosy guest room"
```

To start from a 360° panorama of your own (equirectangular, 2:1, at least 2048 pixels wide), give it alone. This
downloads neither iris-360 nor Qwen3-8B. `--format ply` writes `world.ply`, uncompressed, and `--format both` writes the two files:

```bash
uv run python -m qmundus --variant fast --out home/ --panorama living-room.jpg --format both
```

Each run writes `panorama.png`, `world.sog` and `logs/summary.txt`, with the time and GPU memory of every step. `--help`
lists the options, such as `--rounds` and `--shots`. `QMUNDUS_MODELS` and `QMUNDUS_BIN` name folders with models and
programs you already have. The models are downloaded on the first run: the 4-bit iris-360 from
[amorarc/mundus-dev-GGUF](https://huggingface.co/amorarc/mundus-dev-GGUF), the others from their own repositories.

The package of Mundus Dev itself is here too, unchanged: [its original README](README-MUNDUS-DEV.md) describes it.

## What was changed

- New: `qmundus/`, `tools/` and `tests/test_qmundus*.py`. `mundus/` is as Sperid Labs released it (`f6d984f`);
  qmundus replaces some of its functions in memory while it runs.
- The panorama is made by iris-360 `fast` quantized to 4 bits, the shots of `custom-dev` by FLUX.2 [klein] 4B.
- `tools/sd-photos.patch` changes stable-diffusion.cpp so that photos fit 8 GB: it works in slices, and the picture is the same. If you
  built the programs before photos were supported, run `tools/build_tools.sh` again.

## License

- The code, the original and the changes, is under the [Mundus Dev Open Weights License Agreement](LICENSE.md) of Sperid Labs.
- The 4-bit iris-360 is a modified FLUX.2 [klein] 9B model, **for noncommercial use only**: the
  [Iris 360 DEV licence](https://huggingface.co/speridlabs/iris-360/blob/main/LICENSE.md) and the
  [FLUX Non-Commercial License](https://huggingface.co/speridlabs/iris-360/blob/main/LICENSE-FLUX.md) apply.
- FLUX.2 [klein] 4B and the Qwen models are Apache 2.0, and MoGe-3 is MIT and Apache 2.0.

Review what you generate before you share it, and say that it was made with AI where the law requires it.
