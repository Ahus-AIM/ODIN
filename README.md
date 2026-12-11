<h1 align="center">
  <img src="assets/odin.webp" width="72" height="72" alt="">
  <img src="assets/odin-wordmark.svg" width="84" height="72" alt="ODIN">
</h1>

<p align="center">
  <strong>LeJEPA-Based Continued Pretraining for Computational Pathology</strong>
</p>

<p align="center">
  <strong>🏆 Winner of the <a href="https://deeplearningpathology.org/">SLC-PFM competition at NeurIPS 2025</a></strong><br>
  <a href="https://asci.artificialintelligencepathology.org/">ASCI workshop at NeurIPS 2026</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ODIN_paper-TBA-lightgrey" alt="ODIN paper TBA">
  <a href="#installation"><img src="assets/python-3.13.svg" alt="Requires Python 3.13"></a>
  <a href="https://github.com/Ahus-AIM/ODIN/actions/workflows/ci.yml"><img src="https://github.com/Ahus-AIM/ODIN/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
</p>

<p align="center">
  <img src="assets/odin-pretraining.svg" alt="Two global crops and four local crops of an illustrated tissue tile pass through UNI2-h. The projector and, after four epochs, the final transformer block are trained with the SIGReg and prediction losses." width="100%">
</p>

ODIN uses [LeJEPA](https://arxiv.org/abs/2511.08544) to learn a pathology tile’s representation from different views of the same tissue. Use your own unlabeled tiles and local weights to continue pretraining UNI2-h, or load a trained encoder to extract tile and patch embeddings.

## Installation

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Ahus-AIM/ODIN.git
cd ODIN
uv sync --locked
```

The SLC-PFM organizers will release the pretrained ODIN weights alongside the post-competition journal paper. See the [Phase 2 publication plan](https://deeplearningpathology.org/phase2/#post-competition-publication).

## Quick start

### Training

Supply a directory of RGB tiles and a local UNI2-h checkpoint. ODIN scans subdirectories for JPEG, PNG, WebP and TIFF images.

```bash
uv run odin train --tiles /path/to/tiles --weights /path/to/uni2-h/pytorch_model.bin
```

The trainer saves the encoder to `checkpoints/odin.pt` after each epoch. Choose another destination with `--output`. To use another backbone, pass its timm name, such as `--backbone vit_tiny_patch16_224`, and matching weights. Convolutional encoders such as `resnet18` use pooled features and tune the last feature stage.

For two GPUs on one machine, run the same trainer with `torchrun`. The batch of 64 tiles is split across GPUs.

```bash
uv run torchrun --standalone --nproc-per-node=2 -m odin.train train \
    --tiles /path/to/tiles --weights /path/to/uni2-h/pytorch_model.bin
```

### Inference

Save this as `quickstart.py`, set the path to your tile, and run `uv run python quickstart.py`.

```python
import torch
from PIL import Image

import odin

encoder = odin.load_model("checkpoints/odin.pt")
with Image.open("tile.png") as image, torch.inference_mode():
    tile = odin.preprocess(image).unsqueeze(0)
    embedding, patches = encoder(tile, return_patches=True)

print(embedding.shape)  # torch.Size([1, 1536]) for UNI2-h
print(patches.shape)    # torch.Size([1, 256, 1536])
```

Use `encoder(tile)` for the tile embedding alone. For UNI2-h, the loader reads tokens before the final LayerNorm and omits register tokens from the spatial patches, matching the competition export.

The loader also accepts local SLC-PFM backbone exports (`.bin`), student checkpoints (`.pth`), and timm state dictionaries in PyTorch or safetensors format. For external weights from another architecture, pass its timm name as `backbone` to `load_model`.

## Documentation

The default recipe uses two 224-pixel crops and four 98-pixel crops per tile. The projector and per-view SIGReg loss use the full batch. The encoder stays frozen for four epochs, then its last block is tuned. AdamW warms up to `1e-4` over ten epochs and follows a cosine schedule for the remainder of the 40 epochs. Each epoch comprises 2,500 steps. The sampler reshuffles the tiles whenever it exhausts the directory.

Run `uv run odin train --help` for batch size, schedule and output options.

## Development

```bash
uv run ruff check .
uv run pytest
```

## License

Code license TBA.

## Citation

Citation TBA.
