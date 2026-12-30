<p align="center"><a href="https://speridlabs.com"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/speridlabs-dark.webp"><img src="assets/speridlabs.webp" width="160" alt="speridlabs"></picture></a></p>

# Mundus Dev

**An open-source 3D world model**

Explorable 3D scenes from text, photos or both, generated locally on a consumer GPU. Mundus Dev is the open version of
Mundus.

> [Mundus Pro](https://app.speridlabs.com/) is a more capable model with a completely different architecture, available on
> the Speridlabs platform.

<div align="center">

[![Try it free](https://img.shields.io/badge/Try%20it%20free-Speridlabs%20platform-111111)](https://app.speridlabs.com/)
[![Project page](https://img.shields.io/badge/%F0%9F%8C%90%20Project-Page-1f6feb)](https://speridlabs.com/research/mundus)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/speridlabs/mundus-dev)
[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-yellow)](https://huggingface.co/spaces/speridlabs/mundus-dev)
[![License](https://img.shields.io/badge/License-Mundus%20Dev-lightgrey.svg)](LICENSE.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

</div>

https://github.com/user-attachments/assets/c3f9129c-d379-4c79-99e1-051cdb3e15bc

<table>
<tr>
<td width="50%" valign="top"><img src="assets/gallery/cloud.webp" width="100%" alt="Animated view of a generated scene: Spaceship cabin filled with clouds"><br><sub>Spaceship cabin filled with clouds</sub></td>
<td width="50%" valign="top"><img src="assets/gallery/cozy.webp" width="100%" alt="Animated view of a generated scene: Wooden cottage bedroom in a cartoon style"><br><sub>Wooden cottage bedroom in a cartoon style</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assets/gallery/lantern-street.webp" width="100%" alt="Animated view of a generated scene: “an old Japanese street at dusk, wooden houses close on both sides, paper lanterns and a pagoda at the end”"><br><sub>“an old Japanese street at dusk, wooden houses close on both sides, paper lanterns and a pagoda at the end”</sub></td>
<td width="50%" valign="top"><img src="assets/gallery/fantasy.webp" width="100%" alt="Animated view of a generated scene: Rocky valley with pink trees and a lake"><br><sub>Rocky valley with pink trees and a lake</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="assets/gallery/rainforest.webp" width="100%" alt="Animated view of a generated scene: “a path through a mossy rainforest after the rain, tall ferns, mushrooms on a fallen trunk”"><br><sub>“a path through a mossy rainforest after the rain, tall ferns, mushrooms on a fallen trunk”</sub></td>
<td width="50%" valign="top"><img src="assets/gallery/from-photos-night-street.webp" width="100%" alt="Animated view of a generated scene: Street at night, from one photo"><br><sub>Street at night, from one photo</sub></td>
</tr>
</table>
<p align="center"><sub>Captions in quotes are the exact prompts. The other scenes were generated from a 360° panorama, or from photos where noted.</sub></p>

## Inputs

| Input | Output |
|---|---|
| Text | A scene generated from the prompt. |
| Photos (1 to 4) | The place in the photos, completed in every direction. Photos can be taken from different positions. |
| Photos and text | The same, with the prompt describing what the photos do not show. |
| Panorama | The place in a 360° panorama, reconstructed in 3D. |

https://github.com/user-attachments/assets/bcabfc82-fb5d-47a9-a705-135a2f044e6e

<p align="center"><sub>Four phone photos of a kitchen, taken from different positions, reconstructed as a 3D scene.</sub></p>

https://github.com/user-attachments/assets/804c6e13-1dc4-4abd-9101-3ce05c6f9b59

<p align="center"><sub>One Blender blockout, turned into five worlds with five prompts. Made with <a href="https://app.speridlabs.com/">Mundus Pro</a> and Mundus Dev.</sub></p>

## Quick start

Mundus Dev comes in two variants. `fast` generates a scene in about a minute on a 24 GB RTX 4090, to be viewed from its starting point. `dev` also generates what is hidden from there, so you can walk through the scene; it takes 11 to 15 minutes on the same GPU.

Requirements: Linux (x86-64), an NVIDIA GPU with 24 GB of memory and driver 580 or newer,
[uv](https://docs.astral.sh/uv/), and a C compiler (`gcc`). For `dev` we recommend 64 GB of system memory; 32 GB also
works, about 1.5 times slower.

You can also try `fast` [in the browser](https://huggingface.co/spaces/speridlabs/mundus-dev).

```bash
git clone https://github.com/speridlabs/mundus-dev.git
cd mundus-dev
uv sync
uv run python -m mundus.sample --variant fast --out lake/ \
  --prompt "a quiet alpine lake at dawn, a wooden pier" --seed 7
```

Open `lake/world.sog` in the [SuperSplat editor](https://superspl.at/editor) to view it. To start from your own photos
(repeat `--image`, up to four) or from a panorama:

```bash
uv run python -m mundus.sample --variant fast --out street/ --image street.jpg
uv run python -m mundus.sample --variant fast --out home/ --panorama living-room.jpg
```

## Variants

| | `fast` | `dev` |
|---|---|---|
| Generated area | What is visible from the starting point | The same, plus the areas hidden from it |
| GPU memory | 24 GB | 24 GB, with no other process using the GPU |
| Download on the first run | 20 GB | 64 GB |
| Time on an RTX 4090 (24 GB) | about a minute | 11 to 15 minutes |
| Time on an RTX 5090 (32 GB) | under a minute | 6 to 14 minutes |
| Time on an H100 (80 GB) | 25 to 45 seconds | 4 to 7 minutes |

Times are measured from the prompt to the finished scene, with the weights already loaded, on 2 to 5 scenes each.

**Two steps, two repositories.** The panorama is made by [iris-360](https://huggingface.co/speridlabs/iris-360), our panorama model; its `dev` and `fast` variants pair with Mundus Dev's. The world is made with the weights in [speridlabs/mundus-dev](https://huggingface.co/speridlabs/mundus-dev). The first run downloads both; bring your own panorama and iris-360 is never downloaded.

The scenes shown above were generated with `dev`. To extend a `fast` result with `dev`, pass its panorama and the same prompt:

```bash
uv run python -m mundus.sample --variant dev --out lake-dev/ --panorama lake/panorama.png \
  --prompt "a quiet alpine lake at dawn, a wooden pier"
```

## Limitations

- Most `dev` scenes hold up within 0.5 to 1.5 m of the starting point. Beyond that, gaps and stretched surfaces appear.
- Hidden areas are generated, not measured. Do not use a scene to take measurements of a real place.
- Scenes are static: water, smoke and people do not move.

## Mundus Dev and Mundus Pro

[Mundus Pro](https://app.speridlabs.com/) generates scenes at higher resolution and can edit them from a text description.
It is available on the [Speridlabs platform](https://app.speridlabs.com/), where you can try it for free.

## Python API

Save the following as `lake.py` and run it with `uv run python lake.py`:

```python
from mundus import MundusPipeline

pipeline = MundusPipeline.from_pretrained("speridlabs/mundus-dev", variant="fast")
pipeline("a quiet alpine lake at dawn, a wooden pier", seed=7).save("lake/")  # panorama.png and world.sog
```

To start from photos or from a panorama:

```python
result = pipeline(images=["front.jpg", "left.jpg"])
result = pipeline(panorama="living-room.jpg")

result.world.save("home.sog")  # or home.ply
```

- A prompt without photos is first expanded into a more detailed one, locally on your GPU. Pass `enhance=False` to use it
  as written.
- The first photo sets the direction in which the scene opens.
- A panorama must be equirectangular, with a 2:1 aspect ratio and a width of at least 2048 pixels.
- With `dev`, also pass a prompt that describes the place when you start from photos or a panorama. It is used to generate
  the hidden areas, and it is required with a panorama.
- Change `seed` to get a different result from the same prompt.
- Reuse the pipeline object between calls. It processes one request at a time.

## Using the output

`world.sog` is a compressed file intended for the web (8 to 27 MB for the scenes shown above). To write an uncompressed
`world.ply` instead (50 to 190 MB), pass `--format ply` on the command line or call `result.save("lake/", formats="ply")`.

- To embed a scene in a web page, use the [SuperSplat viewer](https://github.com/playcanvas/supersplat-viewer), which reads
  both formats.
- Unreal Engine, Unity and Blender import the PLY file. Unreal Engine 5.9 reads it with its
  [Gaussian Splat plugin](https://dev.epicgames.com/documentation/unreal-engine/gaussian-splats-in-unreal-engine)
  (experimental, disabled by default), Unity with
  [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting), and
  [Blender 5.3](https://developer.blender.org/docs/release_notes/5.3/rendering/) without an add-on. Scenes have no
  collision geometry, so add simple shapes for the floor and the walls if a character has to stand on them.
- In three.js, load the file with [Spark](https://sparkjs.dev) and rotate the mesh 180° around the X axis.
- In a custom viewer, disable automatic framing and place the camera at the origin, looking along +Z with -Y up and a
  vertical field of view of 90°. In the file, +X is right, +Y is down and +Z is forward, and one unit is approximately one
  meter.

## qmundus: Mundus with quantized models

This fork makes a scene from a prompt with quantized models, made for a card with 8 GB. It is not made or
endorsed by Sperid Labs or Black Forest Labs. It has two variants:

| | `fast` | `custom-dev` |
| --- | --- | --- |
| What it does | One panorama and its gaussians, sharpened | The same, then rounds of camera shots: what the panorama could not see is found, repainted, turned into gaussians and refitted |
| What is hidden from the centre | Stays empty | Is imagined |
| Time on an NVIDIA A10 | about 1.5 minutes | being measured |
| Highest GPU memory | 7.1 GB | being measured |

`custom-dev` is not the `dev` of Mundus: it uses other models and another way to choose the cameras.

```bash
git clone -b qmundus https://github.com/amorarc/qmundus && cd qmundus
uv sync
tools/build_tools.sh   # stable-diffusion.cpp and llama.cpp; needs cmake and the CUDA toolkit
uv run python -m qmundus --variant fast --out lake/ --prompt "a quiet alpine lake at dawn, a wooden pier"
uv run python -m qmundus --variant custom-dev --out library/ --prompt "an old library with wooden shelves"
```

Each run writes `panorama.png`, `world.sog` and `logs/summary.txt`, with the time and GPU memory of every step. `--help`
lists the options, such as `--rounds` and `--shots`. The models are downloaded on the first run: the 4-bit iris-360 from
[amorarc/qmundus](https://huggingface.co/amorarc/qmundus), the others from their own repositories.

The 4-bit iris-360 is a modified FLUX.2 [klein] 9B model, for noncommercial use only: the licences of
[iris-360](https://huggingface.co/speridlabs/iris-360) apply. FLUX.2 [klein] 4B and the Qwen models are Apache 2.0.

## License

The model and its code are released under the [Mundus Dev Open Weights License Agreement](LICENSE.md). This is a summary
and does not replace the agreement.

- **Permitted:** running, studying and modifying the model for internal use, evaluation or research, and sharing it or its
  derivatives noncommercially with a copy of the agreement.
- **Commercial use of outputs:** allowed if you and your affiliates had less than $5 million of revenue in your last fiscal
  year, have not reached that amount in the current one, and run the model on systems you control.
- **Requires a commercial license** (contact@speridlabs.com): any commercial use above that revenue and, regardless of
  revenue, hosting the model as a service or API, embedding it in a product or service you give to others, or distributing
  it commercially.
- **Ownership of outputs:** we claim no ownership of the scenes you generate, and we ask for no fee and no credit. Before
  you show or distribute them commercially, review or filter them for unlawful or infringing content, and disclose that
  they are AI-generated where the law requires it.
- **Third-party components:** some components have their own licenses. For any commercial use, you are responsible for
  checking them and contacting their providers.
- **Prohibited uses:** military use, surveillance or biometric identification, unlawful content, and training a model that
  replaces this one or any other of ours.
