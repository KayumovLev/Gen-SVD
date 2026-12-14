"""Move one input coordinate and compare a local edit with a full replay."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import DEVICE, K, add_dataset, components, load, setup, valid
from .flow import TOKEN, Flow
from .models import FAMILIES, checkpoint, restore
from .sample import grid
from .split import encode_sequence


@torch.no_grad()
def sweep(model, label, codes, term, axis, shifts):
    """Preserve every noise vector outside the edited term, including later terms."""
    dim = TOKEN if isinstance(model, Flow) else model.latent_dim
    if codes.shape != (K, dim) or not 1 <= term <= K or not 1 <= axis <= dim:
        raise ValueError(f"Expected {K} terms and {dim} input coordinates per term")
    k = term - 1
    batch = codes[:, None].repeat(1, len(shifts) + 1, 1)
    batch[k, 1:, axis - 1] += shifts
    labels = torch.full((batch.size(1),), label, device=codes.device)
    inputs = {"noise": batch} if isinstance(model, Flow) else {"latents": batch}
    tokens = model.generate(labels, **inputs)
    terms = components(tokens)
    original = terms[0].sum(0)
    local = original + (terms[1:, k] - terms[0, k])
    return {
        "terms": tokens[1:],
        "original": original,
        "local": local,
        "replay": terms[1:].sum(1),
    }


def main(args):
    setup(args.seed)
    model = restore(args.dataset, args.family, args.model)
    if args.real:
        _, labels, triples = load(False, dataset=args.dataset)
        choices = torch.where((labels == args.class_id) & valid(triples).all(1))[0]
        index = choices[:1]
        means, _ = encode_sequence(model, triples[index], labels[index])
        codes = means[:, 0]
    else:
        dim = TOKEN if args.family == "flow" else model.latent_dim
        rng = torch.Generator(device=DEVICE).manual_seed(args.seed)
        codes = torch.randn((K, dim), device=DEVICE, generator=rng)
    shifts = torch.linspace(-2, 2, 9, device=DEVICE)
    result = sweep(model, args.class_id, codes, args.term, args.axis, shifts)
    args.out.mkdir(exist_ok=True, parents=True)
    images = torch.cat((result["local"], result["replay"]))
    grid(images, len(shifts), 5).save(args.out / "edit.png")
    np.savez_compressed(
        args.out / "edit.npz",
        shifts=shifts.cpu().numpy(),
        codes=codes.cpu().numpy(),
        **{name: value.cpu().numpy() for name, value in result.items()},
    )
    print(
        f"{args.out}/edit.png  |  top: one term  |  bottom: replay  |  offsets: -2 to +2"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset(p)
    p.add_argument("--family", choices=list(FAMILIES), default="vae")
    p.add_argument("--model", choices=["strict", "free"], default="strict")
    p.add_argument("--class-id", type=int, choices=range(10), default=8)
    p.add_argument("--term", type=int, choices=range(1, K + 1), default=1)
    p.add_argument("--axis", type=int, default=1, help="One-based input coordinate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--real",
        action="store_true",
        help="Encode a test image with a locally trained VAE",
    )
    p.add_argument("--out", type=Path, default=Path("samples/edit"))
    args = p.parse_args()
    if args.real and (
        args.family == "flow"
        or not checkpoint(args.dataset, args.family, args.model).is_file()
    ):
        p.error("--real requires a local VAE checkpoint including its encoder")
    main(args)
