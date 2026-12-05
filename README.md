<div align="center">

# Geometry-Aware Token Reduction for Zero-Shot Monocular Depth Estimation

**Jakub Gregorek** · **Paraskevas Pegios** · **Balázs Dárius Szakter** ·
**Fabio Montello** · **Theodora Kontogianni** · **Lazaros Nalpantidis**

DTU – Technical University of Denmark &nbsp;·&nbsp; Pioneer Centre for AI

[![Model on HF](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-yellow)](https://huggingface.co/dtu-pcas/dynamic-mde)

<p>
  <img src="assets/teaser1.png" width="27%" alt="Indoor example: input, dropping pattern and predicted depth">
  <img src="assets/teaser2.png" width="43.8%" alt="Example: input, dropping pattern and predicted depth">
  <img src="assets/teaser3.png" width="27%" alt="Example: input, dropping pattern and predicted depth">
</p>

<em><b>Skipping tokens where geometry is simple.</b> Each example is split diagonally into the input image,
the dropping pattern (orange = dropped tokens), and the depth predicted by MoGe-2 with our approach.</em>

</div>

---

## Overview

Transformer-based monocular depth estimators are accurate but costly, spending the same
amount of computation on every scene regardless of its geometric complexity. Existing token
reduction methods could help, but they ignore scene geometry: they reduce a fixed number of
tokens per image, often merge tokens across depth discontinuities, and leave large redundant
regions untouched.

We propose a **geometry-aware token reduction** approach tailored to zero-shot monocular
depth estimation. It builds on two observations about regions that are cheap to estimate:

- **Planar surfaces** such as floors, walls and roads contain no depth discontinuities.
- **Sky** has no meaningful finite geometry.

A lightweight binary classifier, attached after an early block of a **frozen** depth
transformer, splits the image into *keep* and *skip* regions. Keep regions retain all tokens;
skip regions drop tokens in a checkerboard pattern. The dropped tokens are restored by
interpolation from their neighbors before the depth head, so the computation adapts to each
image with little effect on the predicted depth.

### Highlights

- 🧊 **No fine-tuning** of the depth model and **no ground-truth depth** — only the small
  classifier is trained, on pseudo-labels from RGB images.
- 🎯 **Adaptive compute** — the number of dropped tokens depends on the scene.
- 🏆 **Best accuracy–speed trade-off** among compared token reduction methods at a matched
  compute budget, across five indoor and outdoor zero-shot benchmarks.

## Installation

```bash
pip install git+https://github.com/DTU-PAS/dynamic-mde.git
```

Or from a local clone:

```bash
git clone https://github.com/DTU-PAS/dynamic-mde.git
cd dynamic-mde
pip install -e .
```

## Usage

```python
from PIL import Image
from dynamic_mde import DynamicMDE

model = DynamicMDE.from_pretrained() # MoGe-2 ViT-L + token classifier
output = model(Image.open("image.jpg").convert("RGB"))

depth = output["depth"] # (H, W) depth map
```

`DynamicMDE` accepts a `PIL.Image`, a NumPy array (`H×W×3`) or a `torch.Tensor` (`3×H×W`),
and returns the same dictionary as MoGe-2's `infer()` (e.g. `depth`, `points`, `mask`,
`intrinsics`). Pass `device="cpu"` / `"cuda"` to `from_pretrained` to choose the device.
