import sys

import pytest
import timm
import torch
from PIL import Image

import odin
from odin.train import main


def test_train_and_reload_local_vit(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    name = "vit_tiny_patch16_224"
    base = timm.create_model(name, pretrained=False, num_classes=0)
    weights = tmp_path / "base.pth"
    torch.save({"state_dict": base.state_dict()}, weights)
    tiles = tmp_path / "tiles"
    tiles.mkdir()
    for i in range(2):
        Image.new("RGB", (128, 192), (120, 50 + 40 * i, 90)).save(tiles / f"{i}.png")

    output = tmp_path / "trained.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "odin",
            "train",
            "--tiles",
            str(tiles),
            "--weights",
            str(weights),
            "--backbone",
            name,
            "--output",
            str(output),
            "--device",
            "cpu",
            "--workers",
            "0",
            "--batch-size",
            "2",
            "--epochs",
            "2",
            "--steps-per-epoch",
            "1",
            "--freeze-epochs",
            "1",
            "--warmup-epochs",
            "0",
        ],
    )
    main()

    model = odin.load_model(output)
    torch.testing.assert_close(
        model.net.blocks[0].attn.qkv.weight, base.blocks[0].attn.qkv.weight
    )
    assert not torch.equal(
        model.net.blocks[-1].attn.qkv.weight, base.blocks[-1].attn.qkv.weight
    )
    with Image.open(tiles / "0.png") as image, torch.inference_mode():
        x = odin.preprocess(image).unsqueeze(0)
        cls, patches = model(x, return_patches=True)
        torch.testing.assert_close(cls, model(x))
        assert cls.shape == (1, 192)
        assert patches.shape == (1, 196, 192)
    with pytest.raises(ValueError, match="Checkpoint contains"):
        odin.load_model(output, backbone="resnet18")
