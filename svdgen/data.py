"""MNIST and Fashion-MNIST, exact SVD targets and a separate pixel classifier."""

import argparse
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

DATA = Path("data")
RUNS = Path("runs")
D, K = 28, 12
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def setup(seed):
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))


def canonical(u, v):
    sign = torch.where(u.gather(-1, u.abs().argmax(-1, keepdim=True)) < 0, -1.0, 1.0)
    return u * sign, v * sign


def decompose(x):
    u, s, v = torch.linalg.svd(x, full_matrices=False)
    u, v = canonical(u.mT, v)
    return torch.cat((s.unsqueeze(-1), u, v), -1)


def components(z):
    s, u, v = z.split((1, D, D), -1)
    return (s * u).unsqueeze(-1) * v.unsqueeze(-2)


def frames(z):
    return components(z).cumsum(-3)


def valid(z):
    # Same tolerance as matrix_rank on the full float32 image.
    return z[..., 0] > z[..., :1, 0] * D * torch.finfo(torch.float32).eps


DATASETS = ("mnist", "fashion")
FASHION_NAMES = (
    "T-shirt",
    "Trousers",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
)


def run_dir(dataset):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset}")
    return RUNS / dataset


def add_dataset(parser):
    parser.add_argument("--dataset", choices=DATASETS, default="fashion")


def load(train, device=DEVICE, *, dataset="mnist"):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset}")
    filename = "train.pt" if train else "test.pt"
    path = DATA / (filename if dataset == "mnist" else f"{dataset}_{filename}")
    if not path.exists():
        from torchvision import datasets

        if dataset == "fashion":

            class FashionMNIST(datasets.FashionMNIST):
                # Use the project mirror and torchvision's published checksums.
                mirrors = (
                    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
                    *datasets.FashionMNIST.mirrors,
                )

            ds = FashionMNIST(DATA, train=train, download=True)
        else:
            ds = datasets.MNIST(DATA, train=train, download=True)
        x = ds.data.float() / 255
        print(f"Computing SVD for {len(x)} images ...", flush=True)
        # CPU in double precision for accurate prefixes, including near ties.
        z = torch.cat(
            [decompose(b.double())[:, :K].float().contiguous() for b in x.split(1024)]
        )
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save((x, ds.targets, z), tmp)
        tmp.replace(path)
    return torch.load(path, map_location=device, weights_only=True)


class Judge(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Unflatten(1, (1, D, D)),
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return super().forward(x.flatten(1))


def judge(device=DEVICE, *, dataset="mnist"):
    path = run_dir(dataset) / "judge.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Train the classifier with python -m svdgen.data --dataset {dataset}"
        )
    model = Judge()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().to(device)


def train_judge(epochs=6, *, dataset="mnist"):
    setup(74)
    run_dir(dataset).mkdir(exist_ok=True, parents=True)
    x, y, z = load(True, dataset=dataset)
    xt, yt, _ = load(False, dataset=dataset)
    print("SVD stats:", valid(z).sum(0), z[:, :, 0].mean(0))
    net = Judge().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    steps = epochs * math.ceil(len(x) / 512)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 0.002, steps, pct_start=0.1)
    for epoch in range(epochs):
        for i in torch.randperm(len(x), device=DEVICE).split(512):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(x[i]), y[i])
            loss.backward()
            opt.step()
            schedule.step()
        print(f"Judge {epoch + 1}/{epochs}: {loss.item():.4f}", flush=True)
    torch.save(net.state_dict(), run_dir(dataset) / "judge.pt")
    with torch.no_grad():
        pred = torch.cat([net.eval()(b).argmax(-1) for b in xt.split(512)])
        print(f"Accuracy on test: {(pred == yt).float().mean().item():.4%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the separate CNN used for evaluation."
    )
    add_dataset(parser)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    train_judge(args.epochs, dataset=args.dataset)
