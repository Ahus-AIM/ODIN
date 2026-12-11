import math
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision import transforms as T

_NORMALIZE = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_BICUBIC = T.InterpolationMode.BICUBIC


def preprocess(image: Image.Image) -> Tensor:
    """Prepare one tile for inference, returning a (3, 224, 224) tensor."""
    tile = image.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)
    return _NORMALIZE(T.functional.to_tensor(tile))


# Rows give the RGB optical densities of hematoxylin, eosin and DAB.
_RGB_FROM_HED = torch.tensor(
    [[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]]
)
_HED_FROM_RGB = torch.linalg.inv(_RGB_FROM_HED)


def _stain_jitter(rgb: Tensor) -> Tensor:
    log_floor = math.log(1e-6)
    stains = (rgb.permute(1, 2, 0).clamp_min(1e-6).log() / log_floor) @ _HED_FROM_RGB
    stains = stains.clamp_min(0) * torch.empty(3).uniform_(0.95, 1.05)
    stains += torch.empty(3).uniform_(-0.05, 0.05)
    return ((stains @ _RGB_FROM_HED) * log_floor).exp().clamp_(0, 1).permute(2, 0, 1)


def _crop(size: int, scale: tuple[float, float], blur: float) -> T.Compose:
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=scale, interpolation=_BICUBIC),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.ColorJitter(0.1, 0.1, 0.05, 0.025)], p=0.2),
            T.RandomGrayscale(p=0.05),
            T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=blur),
            T.ToTensor(),
            T.RandomApply([_stain_jitter], p=0.8),
            _NORMALIZE,
        ]
    )


class Tiles(Dataset):
    def __init__(self, root: Path):
        extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
        self.paths = sorted(
            p for p in root.rglob("*") if p.suffix.lower() in extensions and p.is_file()
        )
        if not self.paths:
            raise ValueError(f"No image tiles found under {root}")
        self.global_views = [_crop(224, (0.32, 1.0), p) for p in (1.0, 0.1)]
        self.local_view = _crop(98, (0.05, 0.32), 0.5)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index: int):
        with Image.open(self.paths[index]) as image:
            tile = image.convert("RGB")
        return tuple(view(tile) for view in self.global_views) + tuple(
            self.local_view(tile) for _ in range(4)
        )
