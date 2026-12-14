"""Generate paired samples on held-out prefixes and measure geometry before clipping."""

import argparse
import json

import numpy as np
import torch

from .data import (
    FASHION_NAMES,
    D,
    K,
    add_dataset,
    decompose,
    frames,
    judge,
    load,
    run_dir,
    setup,
    valid,
)
from .models import FAMILIES, restore

PREFIXES = (0, 1, 2, 4, 8)
N = 16
MODELS = ("strict", "free")


@torch.no_grad()
def closest(samples, train):
    """Exact search over all training images, chunked to bound temporary memory."""
    y = train.flatten(1)
    norm = y.square().sum(-1)
    distances, indices = [], []
    for x in samples.flatten(1).split(512):
        d, i = torch.addmm(norm[None], x, y.T, alpha=-2).min(1)
        distances.append((x.square().sum(1) + d).clamp_min(0).sqrt() / D)
        indices.append(i)
    return torch.cat(distances), torch.cat(indices)


def per_class(x):
    return x.reshape(10, -1).float().mean(1).tolist()


def confusion(labels, predictions):
    """Counts with the requested (or true) class on rows and prediction on columns."""
    return (
        torch.bincount(labels * 10 + predictions, minlength=100).view(10, 10).tolist()
    )


def pairwise(x, count=N):
    groups = x.reshape(-1, count, D * D)
    dist = torch.cdist(groups, groups) / D
    return dist.sum((1, 2)) / (count * (count - 1))


def recognize(net, images):
    flat = images.reshape(-1, D, D)
    logits = torch.cat([net(x.clamp(0, 1)) for x in flat.split(512)])
    return logits.view(*images.shape[:-2], 10)


def history(z):
    """Relative Frobenius errors of every prefix recovered by re-SVD of final image."""
    x = frames(z.double())
    back = frames(decompose(x[:, -1])[:, :K])
    err = (x - back).flatten(2).norm(dim=2) / x.flatten(2).norm(dim=2)
    return err, back


@torch.no_grad()
def evaluate(groups, seed, family="flow", *, dataset="mnist"):
    setup(seed)
    vae = family != "flow"
    dest = run_dir(dataset)
    net = judge(dataset=dataset)
    train, _, _ = load(True, dataset=dataset)
    test, yt, zt = load(False, dataset=dataset)
    # Deterministic, same held-out originals at k=1,2,4,8. First eligible = display example.
    ids = torch.stack(
        [
            torch.where((yt == digit) & (valid(zt).sum(1) >= max(PREFIXES)))[0][:groups]
            for digit in range(10)
        ]
    )
    if ids.shape != (10, groups):
        raise ValueError("Too many groups for test set")
    y = yt[ids].flatten().repeat_interleave(N)
    base = zt[ids].flatten(0, 1).repeat_interleave(N, 0)
    meta = {
        "groups": groups,
        "variants": N,
        "seed": seed,
        "prefixes": PREFIXES,
        "ids": ids.tolist(),
        "train": len(train),
        "test": len(test),
        "models": {},
    }
    if dataset == "fashion":
        meta.update(dataset=dataset, class_names=FASHION_NAMES)
    if vae:
        meta.update(
            family=family,
            latent=FAMILIES[family].latent_dim,
            noise_scale=1.0,
        )
        sampling = {}
    else:
        sampling = {"steps": 24, "guidance": 1.5}
        meta.update(sampling)
    predicted = recognize(net, test).argmax(1)
    meta["judge"] = (predicted == yt).float().mean().item()
    meta["test_confusion"] = confusion(yt, predicted)
    meta["test_energy"] = (
        (zt[..., 0].square().cumsum(1) / test.square().sum((1, 2))[:, None])
        .mean(0)
        .tolist()
    )
    real = frames(zt[ids.flatten()])
    meta["real"] = {
        "accuracy": (recognize(net, real).argmax(-1) == yt[ids.flatten(), None])
        .float()
        .reshape(10, groups, K)
        .mean(1)
        .tolist(),
        "energy": (
            zt[ids, :, 0].square().cumsum(-1)
            / test[ids].flatten(2).square().sum(2, keepdim=True)
        )
        .mean(1)
        .tolist(),
        "nearest": per_class(closest(test[ids.flatten()], train)[0]),
        "diversity": per_class(pairwise(test[ids.flatten()], groups)),
    }
    for name in MODELS:
        model = restore(dataset, family, name)
        stats = meta["models"][name] = {}
        for k in PREFIXES:
            print(f"{name} k={k}: {len(y)} samples", flush=True)
            out = []
            for j in range(0, len(y), 1024):
                sl = slice(j, j + 1024)
                out.append(
                    model.generate(
                        y[sl],
                        base[sl, :k],
                        seed=seed + j,
                        **sampling,
                    )
                )
            z = torch.cat(out)
            if not torch.isfinite(z).all():
                raise FloatingPointError(f"Nonfinite samples from {family} {name}")
            x = frames(z)
            final = x[:, -1].clamp(0, 1)
            dist, _ = closest(final, train)
            logits = recognize(net, x)
            correct = (logits.argmax(-1) == y[:, None]).float()
            entry = stats[k] = {
                "accuracy": per_class(correct[:, -1]),
                "diversity": per_class(pairwise(final)),
                "nearest": per_class(dist),
                "rmse_original": per_class(
                    (final - test[ids.flatten()].repeat_interleave(N, 0))
                    .flatten(1)
                    .norm(dim=1)
                    / D
                )
                if k
                else None,
            }
            if k == 0:
                err, _ = history(z.cpu())
                entry.update(
                    confusion=confusion(y, logits[:, -1].argmax(1)),
                    curve=correct.view(10, -1, K).mean(1).tolist(),
                    weights=z[..., 0].view(10, -1, K).mean(1).tolist(),
                    history=err.view(10, -1, K).mean(1).tolist(),
                    max_error=err.max().item(),
                    violations=(z[:, 1:, 0] > z[:, :-1, 0])
                    .any(1)
                    .float()
                    .mean()
                    .item(),
                )
            print(
                "match {:.2f}% | diversity {:.4f} | nearest {:.4f}".format(
                    100 * correct[:, -1].mean(),
                    np.mean(entry["diversity"]),
                    dist.mean(),
                ),
                flush=True,
            )
    path = dest / f"{family}_metrics.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset(p)
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--family", choices=list(FAMILIES), default="flow")
    args = p.parse_args()
    if args.groups < 2:
        p.error("Choose at least two groups")
    evaluate(
        args.groups,
        args.seed,
        args.family,
        dataset=args.dataset,
    )
