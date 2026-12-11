from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from timm.layers import Format, SwiGLUPacked
from timm.models.vision_transformer import VisionTransformer
from torch import Tensor, nn


def _backbone(name: str) -> nn.Module:
    if name == "uni2-h":
        return timm.create_model(
            "vit_large_patch16_224",
            pretrained=False,
            num_classes=0,
            img_size=224,
            patch_size=14,
            depth=24,
            num_heads=24,
            embed_dim=1536,
            mlp_ratio=5.33334,
            init_values=1e-5,
            no_embed_class=True,
            mlp_layer=SwiGLUPacked,
            act_layer=nn.SiLU,
            reg_tokens=8,
            dynamic_img_size=True,
        )
    if not timm.is_model(name):
        raise ValueError(f"Unknown timm backbone: {name}")
    net = timm.create_model(name, pretrained=False, num_classes=0)
    if isinstance(net, VisionTransformer):
        # Interpolate positions for both crop sizes and pad partial border patches.
        net.dynamic_img_size = True
        net.patch_embed.strict_img_size = False
        net.patch_embed.dynamic_img_pad = True
        net.patch_embed.flatten = False
        net.patch_embed.output_fmt = Format.NHWC
    return net


class Encoder(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.net = _backbone(name)

    def forward(self, images: Tensor, *, return_patches: bool = False):
        features = self.net.forward_features(images)
        if isinstance(self.net, VisionTransformer) and self.net.cls_token is not None:
            tile = features[:, 0]
            if return_patches:
                return tile, features[:, self.net.num_prefix_tokens :]
            return tile
        if return_patches:
            raise ValueError(
                "Patch embeddings require a Vision Transformer with a CLS token"
            )
        return self.net.forward_head(features, pre_logits=True)


def _read_encoder(path: str | Path, backbone: str | None) -> Encoder:
    path = Path(path)
    if path.suffix == ".safetensors":
        checkpoint = load_file(str(path))
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved_name = checkpoint.get("backbone_name")
    if saved_name and backbone and saved_name != backbone:
        raise ValueError(f"Checkpoint contains {saved_name}, requested {backbone}")
    encoder = Encoder(backbone or saved_name or "uni2-h")
    raw = checkpoint.get("backbone", checkpoint.get("state_dict", checkpoint))
    # SLC-PFM's student and exported backbone wrap timm keys differently.
    state = {}
    classifier = encoder.net.pretrained_cfg.get("classifier", "head")
    heads = (classifier,) if isinstance(classifier, str) else tuple(classifier)
    for key, value in raw.items():
        key = (
            key.removeprefix("_orig_mod.")
            .removeprefix("backbone.")
            .removeprefix("_orig_mod.")
        )
        if key == "mask_token" or any(
            key == f"{head}.{p}" for head in heads for p in ("weight", "bias")
        ):
            continue
        state[key] = value
    encoder.net.load_state_dict(state, strict=True)
    return encoder


def load_model(path: str | Path, *, backbone: str | None = None) -> Encoder:
    """Load a local checkpoint for inference on ImageNet-normalized RGB tiles."""
    encoder = _read_encoder(path, backbone)
    if encoder.name == "uni2-h":
        # The competition export reads both CLS and patch tokens before final norm.
        encoder.net.norm = nn.Identity()
    return encoder.eval()
