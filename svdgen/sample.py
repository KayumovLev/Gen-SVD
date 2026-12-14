"""Generate new MNIST or Fashion-MNIST continuations. All arithmetic precedes display clipping."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data import (
    DEVICE,
    FASHION_NAMES,
    D,
    K,
    add_dataset,
    frames,
    judge,
    load,
    setup,
    valid,
)
from .flow import FAST_STEPS, step_counts
from .models import FAMILIES, restore


def grid(x, cols=8, scale=4):
    x = x.detach().cpu().clamp(0, 1)
    n = len(x)
    rows = (n + cols - 1) // cols
    sheet = np.zeros((rows * (D + 1) - 1, cols * (D + 1) - 1), dtype=np.uint8)
    for i, tile in enumerate((255 * x).round().byte().numpy()):
        row, col = divmod(i, cols)
        r, c = row * (D + 1), col * (D + 1)
        sheet[r : r + D, c : c + D] = tile
    return Image.fromarray(sheet).resize(
        (scale * sheet.shape[1], scale * sheet.shape[0]), 0
    )


@torch.no_grad()
def main(args):
    setup(args.seed)
    model = restore(args.dataset, args.family, args.model)
    if args.family != "flow":
        settings = {}
        calls = args.terms - args.prefix
        method = "VAE decoder"
    else:
        counts = (
            FAST_STEPS[: args.terms]
            if args.fast
            else step_counts(args.steps, args.terms)
        )
        solver = "ab2" if args.fast else (args.solver or "euler")
        settings = {"steps": counts, "solver": solver, "guidance": args.guidance}
        calls = sum(counts[args.prefix :])
        method = f"{solver} velocity"
    labels = (
        torch.arange(10, device=DEVICE)
        if args.class_id is None
        else torch.tensor([args.class_id], device=DEVICE)
    )
    y = labels.repeat_interleave(args.count)
    prefix = None
    if args.prefix:
        _, yt, zt = load(False, dataset=args.dataset)
        prefix = []
        for digit in labels:
            indices = torch.where((yt == digit) & (valid(zt).sum(1) >= args.prefix))[0]
            if not 0 <= args.example < len(indices):
                raise ValueError(
                    f"Choose an example between 0 and {len(indices) - 1} for class {digit.item()}"
                )
            prefix.append(zt[indices[args.example], : args.prefix])
        prefix = torch.stack(prefix).repeat_interleave(args.count, 0)
    z = model.generate(
        y,
        prefix,
        seed=args.seed,
        terms=args.terms,
        noise_scale=args.noise,
        **settings,
    )
    pics = frames(z)
    dest = args.out
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest / "samples.npz",
        tokens=z.cpu().numpy(),
        labels=y.cpu().numpy(),
        family=args.family,
        dataset=args.dataset,
        prefix=args.prefix,
        seed=args.seed,
        model=args.model,
        noise=args.noise,
        example=args.example,
        **settings,
    )
    final = pics[:, -1]
    cols = args.count if args.class_id is None else min(8, args.count)
    grid(final, cols).save(dest / "samples.png")
    if args.terms > 1:
        steps = [grid(x, cols) for x in pics.unbind(1)]
        times = [max(230, 650 - 80 * i) for i in range(len(steps))]
        times[-1] = 1800
        steps[0].save(
            dest / "samples.gif",
            save_all=True,
            append_images=steps[1:],
            loop=0,
            duration=times,
        )
    grid(pics[:: args.count].flatten(0, 1), args.terms, 3).save(dest / "trajectory.png")
    if args.score:
        pred = judge(dataset=args.dataset)(final.clamp(0, 1)).argmax(-1)
        rate = (pred == y).float().mean().item()
        print(f"Class match rate: {rate:.2%}")
    if args.dataset == "fashion":
        print("Classes:", [FASHION_NAMES[i] for i in labels.tolist()])
    print(
        "Mean weights:",
        " ".join(f"{weight:.3f}" for weight in z[:, :, 0].mean(0).tolist()),
    )
    print(f"{method}: {calls} calls, {args.terms} terms including {args.prefix} fixed")
    print(dest.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset(p)
    p.add_argument(
        "--class-id",
        type=int,
        choices=range(10),
        help="default: all classes",
    )
    p.add_argument("--prefix", type=int, choices=range(K + 1), default=0)
    p.add_argument(
        "--example", type=int, default=0, help="index among eligible test examples"
    )
    p.add_argument("--count", type=int, default=8)
    p.add_argument("--model", choices=["strict", "free"], default="strict")
    p.add_argument("--family", choices=list(FAMILIES), default="flow")
    p.add_argument(
        "--terms",
        type=int,
        choices=range(1, K + 1),
        default=K,
        help="Total terms including the prefix (default: 12)",
    )
    p.add_argument(
        "--solver", choices=["euler", "ab2"], help="ODE solver (default: euler)"
    )
    sampling = p.add_mutually_exclusive_group()
    sampling.add_argument(
        "--steps", type=int, help="Flow ODE steps per token (default: 24)"
    )
    sampling.add_argument(
        "--fast",
        action="store_true",
        help="AB2 with more steps for early terms, 48 evaluations for 12 terms",
    )
    p.add_argument("--guidance", type=float, help="Flow class guidance (default: 1.5)")
    p.add_argument(
        "--noise",
        type=float,
        default=1.0,
        help="Standard deviation of Flow noise or VAE latent",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--score", action="store_true", help="Run the separately trained classifier"
    )
    args = p.parse_args()
    if args.family != "flow":
        if (
            args.fast
            or args.steps is not None
            or args.solver
            or args.guidance is not None
        ):
            p.error("--steps, --fast, --solver and --guidance are Flow-only options")
    else:
        args.steps = 24 if args.steps is None else args.steps
        args.guidance = 1.5 if args.guidance is None else args.guidance
    if args.out is None:
        args.out = Path("samples") / args.dataset / args.family / args.model
    if (args.steps is not None and args.steps < 1) or args.count < 1:
        p.error("steps and count must be positive")
    if not np.isfinite(args.noise) or args.noise < 0:
        p.error("noise must be finite and nonnegative")
    if args.guidance is not None and not np.isfinite(args.guidance):
        p.error("guidance must be finite")
    if args.fast and args.solver:
        p.error("--fast already selects its solver and step counts")
    if args.prefix > args.terms:
        p.error("--prefix cannot exceed --terms")
    main(args)
