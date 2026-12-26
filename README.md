[![make.fun](https://make.fun/badge/u-luna-dev-wordless-standoff-robot-vacuum-vs-one-3859e46a.svg)](https://make.fun/bounty/u-luna-dev-wordless-standoff-robot-vacuum-vs-one-3859e46a)
[![rank](https://make.fun/badge/u-luna-dev-wordless-standoff-robot-vacuum-vs-one-3859e46a/seviragrup45/high-noon-on-the-rug/rank.svg)](https://make.fun/bounty/u-luna-dev-wordless-standoff-robot-vacuum-vs-one-3859e46a/leaderboard)
[![reward](https://make.fun/badge/u-luna-dev-wordless-standoff-robot-vacuum-vs-one-3859e46a/seviragrup45/high-noon-on-the-rug/reward.svg)](https://make.fun/bounty/u-luna-dev-wordless-standoff-robot-vacuum-vs-one-3859e46a)

# High Noon on the Rug

Entry for the **Wordless Standoff: Robot Vacuum vs. One Stubborn Sock** competition (`seviragrup45/high-noon-on-the-rug`).

## What the Picture Shows

A wordless, low-angle western showdown on a sunlit living room rug. On the left, a glossy teal-and-charcoal robot vacuum leans into the duel beneath a tilted brown cowboy hat, its glowing amber sensor eye locked forward and a splayed side brush hovering low like a gunslinger's hand beside a holster. On the right, one lone cream-and-crimson striped tube sock stands defiantly upright on its heel with a knotted red bandana, knitted bumps, and its toe aimed like a dusty boot. Caught mid-roll between their nearly touching long high-noon shadows, a tangled dust-bunny tumbleweed drifts through a warm window light shaft shimmering with dust motes. There is no text or caption anywhere in the image.

## How `main.py` Works

`main.py` uses **Python 3 standard library only** (`math`, `os`, `random`, `struct`, `sys`, `zlib`)—no Pillow, NumPy, or external assets:

- **Supersampled RGB rasterizer**: renders at `2048×2048` into a flat `bytearray` framebuffer with bounding-box clipping, alpha blending, soft radial/directional shadows, and anti-aliased shape/spline primitives.
- **Perspective & procedural shading**: uses projective texture mapping for the woven diamond-motif rug and hardwood planks, 3D-inspired cylindrical/ellipsoidal lighting for the robot vacuum and brown felt cowboy hat, and ribbed curved-volume shading for the knitted stubborn sock.
- **Deterministic detail**: uses a fixed RNG seed (`1866`) for rug weave grain, knit texture variation, dust-bunny filaments, puffs, and floating dust motes.
- **Box downscale & PNG encoding**: averages each `2×2` block to produce a crisp anti-aliased `1024×1024` image, compresses it with Sub-filtered `zlib` scanlines, writes valid PNG chunks (`IHDR`, `IDAT`, `IEND`) via `struct`, and validates the output signature, dimensions, and `≤ 1 MiB` byte limit.

## How to Run

Default output (`/output/entry.png`):

```bash
python3 main.py
```

Custom output path for local preview:

```bash
python3 main.py ./preview.png
```
