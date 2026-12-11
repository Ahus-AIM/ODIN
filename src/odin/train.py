import argparse
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torchvision.ops import MLP

from .model import Encoder, _read_encoder
from .tiles import Tiles


class Student(nn.Module):
    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder
        self.projector = MLP(
            encoder.net.num_features, [2048, 2048, 128], norm_layer=nn.BatchNorm1d
        )
        encoder.requires_grad_(False)
        self.last_block.requires_grad_(True)

    @property
    def last_block(self) -> nn.Module:
        net = self.encoder.net
        if hasattr(net, "blocks"):
            return net.blocks[-1]
        # Convolutional timm backbones expose named feature stages.
        return net.get_submodule(net.feature_info[-1]["module"])

    def forward(self, views: list[Tensor], tune: bool) -> Tensor:
        with torch.set_grad_enabled(tune):
            groups = []
            for crops in (views[:2], views[2:]):
                tiles = self.encoder(torch.cat(crops))
                groups.append(tiles.reshape(len(crops), len(crops[0]), -1))
            features = torch.cat(groups)
        if dist.is_initialized():
            # The projector's BatchNorm and SIGReg both use the full global batch.
            features = torch.cat(all_gather(features.contiguous()), dim=1)
        outputs = []
        for group in (features[:2], features[2:]):
            projected = self.projector(group.flatten(0, 1))
            outputs.append(projected.reshape(*group.shape[:2], -1))
        return torch.cat(outputs)


def lejepa(z: Tensor, seed: int) -> Tensor:
    """Projected views have shape (views, global batch, embedding dimension)."""
    z = z.float()
    prediction = (z - z.mean(0)).square().mean()
    rng = torch.Generator(device=z.device).manual_seed(seed)
    directions = torch.randn(z.size(-1), 1024, generator=rng, device=z.device)
    slices = z @ F.normalize(directions, dim=0)
    # The squared characteristic-function error is even. Integrate its positive half.
    t = torch.linspace(0, 5, 17, device=z.device)
    target = (-t.square() / 2).exp()
    angle = slices.unsqueeze(-1) * t
    error = (angle.cos().mean(1) - target).square() + angle.sin().mean(1).square()
    # SLC-PFM uses a reference batch of 128 to keep the SIGReg scale fixed.
    sigreg = 128 * 2 * torch.trapezoid(error * target, t).mean()
    return 0.95 * prediction + 0.05 * sigreg


def _batches(loader: DataLoader, sampler: DistributedSampler):
    sweep = 0
    while True:
        sampler.set_epoch(sweep)
        yield from loader
        sweep += 1


def _cosine(start: float, end: float, fraction: float) -> float:
    return end + (start - end) * (1 + math.cos(math.pi * min(1, max(0, fraction)))) / 2


def train(args: argparse.Namespace, device: torch.device):
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if args.batch_size < 2 or args.batch_size % world:
        raise ValueError(
            "Global batch size must be at least 2 and divisible by the number of workers"
        )
    if args.weights.resolve() == args.output.resolve():
        raise ValueError("Choose a separate output path for the trained encoder")
    torch.manual_seed(args.seed + rank)
    tiles = Tiles(args.tiles)
    if len(tiles) < args.batch_size:
        raise ValueError(
            "Supply at least one global batch of tiles or reduce --batch-size"
        )
    sampler = DistributedSampler(
        tiles, world, rank, shuffle=True, seed=args.seed, drop_last=True
    )
    loader = DataLoader(
        tiles,
        batch_size=args.batch_size // world,
        sampler=sampler,
        num_workers=args.workers,
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    batches = _batches(loader, sampler)
    encoder = _read_encoder(args.weights, args.backbone)
    student = Student(encoder).to(device)
    encoder.eval()
    model = student
    if world > 1:
        ids = [device.index] if device.type == "cuda" else None
        model = DistributedDataParallel(
            student, device_ids=ids, find_unused_parameters=True
        )
    optimizer = torch.optim.AdamW(p for p in student.parameters() if p.requires_grad)
    warmup = args.warmup_epochs * args.steps_per_epoch
    duration = args.schedule_epochs * args.steps_per_epoch
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(args.epochs):
        tune = epoch >= args.freeze_epochs
        student.last_block.train(tune)
        for offset in range(args.steps_per_epoch):
            step = epoch * args.steps_per_epoch + offset
            lr = (
                args.lr * (step + 1) / warmup
                if step < warmup
                else _cosine(
                    args.lr, 1e-6, (step - warmup) / max(1, duration - warmup - 1)
                )
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
                group["weight_decay"] = _cosine(0.04, 0.2, step / max(1, duration - 1))
            views = [view.to(device, non_blocking=True) for view in next(batches)]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                z = model(views, tune)
            loss = lejepa(z, args.seed + step)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step + 1}")
            loss.backward()
            optimizer.step()
        if rank == 0:
            print(
                f"epoch {epoch + 1}/{args.epochs}  step {step + 1}  loss {loss.item():.5f}",
                flush=True,
            )
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.output.parent) as staging:
                checkpoint = Path(staging) / "encoder.pt"
                torch.save(
                    {
                        "backbone_name": encoder.name,
                        "backbone": encoder.net.state_dict(),
                    },
                    checkpoint,
                )
                checkpoint.replace(args.output)


def main():
    parser = argparse.ArgumentParser(prog="odin")
    cmd = parser.add_subparsers(dest="command", required=True).add_parser("train")
    cmd.add_argument("--tiles", type=Path, required=True)
    cmd.add_argument(
        "--weights", type=Path, required=True, help="Local pretrained backbone weights"
    )
    cmd.add_argument("--backbone", help="UNI2-h (default: uni2-h) or a timm model name")
    cmd.add_argument("--output", type=Path, default=Path("checkpoints/odin.pt"))
    cmd.add_argument(
        "--batch-size", type=int, default=64, help="Total across all ranks"
    )
    cmd.add_argument("--epochs", type=int, default=40)
    cmd.add_argument("--steps-per-epoch", type=int, default=2500)
    cmd.add_argument("--lr", type=float, default=1e-4)
    cmd.add_argument(
        "--schedule-epochs",
        type=int,
        help="Cosine schedule length (defaults to --epochs)",
    )
    cmd.add_argument("--warmup-epochs", type=int, default=10)
    cmd.add_argument("--freeze-epochs", type=int, default=4)
    cmd.add_argument("--workers", type=int, default=4)
    cmd.add_argument("--seed", type=int, default=0)
    cmd.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.schedule_epochs is None:
        args.schedule_epochs = args.epochs
    if min(args.epochs, args.steps_per_epoch, args.schedule_epochs, args.lr) <= 0:
        parser.error(
            "Epochs, steps per epoch, schedule length and learning rate must be positive"
        )
    if min(args.workers, args.warmup_epochs, args.freeze_epochs) < 0:
        parser.error("Workers, warmup epochs and freeze epochs must be nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        train(args, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
