"""Train conditional flow or VAE models on valid next-token examples."""

import argparse
import copy
import csv
import math
import time

import torch

from .data import (
    DEVICE,
    D,
    K,
    add_dataset,
    frames,
    load,
    run_dir,
    setup,
    valid,
)
from .flow import encode, previous
from .models import FAMILIES, checkpoint
from .vae import BETA


def train(name, steps, batch, seed, family="flow", beta_max=BETA, *, dataset="mnist"):
    setup(seed)
    dest = run_dir(dataset)
    dest.mkdir(exist_ok=True, parents=True)
    _, labels, z = load(True, dataset=dataset)
    vae = family != "flow"
    net = FAMILIES[family](name == "strict").to(DEVICE)
    name = checkpoint(dataset, family, name).stem
    if vae:
        mask = valid(z)
        net.energy.copy_((z[:, :, 0].square() * mask).sum(0) / mask.sum(0))
    target, stats = encode(z, net.strict)
    net.stats.copy_(stats)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005, fused=DEVICE == "cuda")
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt, 0.0005, steps, pct_start=0.06, cycle_momentum=False, final_div_factor=4
    )
    start = time.monotonic()
    # Store prefixes once, with no target leakage. Sample earlier steps more frequently.
    images = z.new_zeros(len(z), K, D, D)
    for chunk, tokens in zip(images.split(2048), z.split(2048)):
        chunk[:, 1:] = frames(tokens[:, :-1])
    prev = previous(z[..., 0])
    pairs = valid(z).nonzero()
    pairs = torch.cat([pairs, pairs[pairs[:, 1] < 4], pairs[pairs[:, 1] < 2]])
    loss_sum = z.new_zeros(())
    extra_sum = z.new_zeros(3)
    beta_tensor = z.new_zeros(())
    graph = None
    capture_stream = torch.cuda.Stream() if vae and DEVICE == "cuda" else None

    def backward_batch():
        idx = torch.randint(len(pairs), (batch,), device=DEVICE)
        j, k = pairs[idx].unbind(1)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(
            DEVICE,
            dtype=torch.bfloat16,
            enabled=DEVICE == "cuda" and torch.cuda.is_bf16_supported(),
        ):
            inputs = (target[j, k], images[j, k], k, labels[j], prev[j, k])
            if vae:
                loss, extra = net.loss(*inputs, z[j], beta_tensor)
                extra_sum.add_(extra)
            else:
                loss = net.loss(*inputs)
        loss.backward()
        if vae:
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        return loss

    log_every = min(500, steps)
    print(
        f"{name} | {sum(p.numel() for p in net.parameters()):,} parameters | {DEVICE}"
    )
    with open(dest / f"{name}.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["step", "loss", "seconds"]
            + (["recon", "aux", "kl", "beta_end"] if vae else [])
        )
        for i in range(1, steps + 1):
            beta = beta_max * min(1.0, 0.05 + 0.95 * i / 1600)
            if vae:
                beta_tensor.fill_(beta)
            if vae and DEVICE == "cuda" and i == 21:
                # Replay the fixed-size training batch with fresh CUDA RNG draws.
                # AdamW, the learning-rate schedule and EMA stay outside the graph.
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    captured_loss = backward_batch()
            if graph is None and capture_stream is not None:
                capture_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(capture_stream):
                    loss = backward_batch()
                torch.cuda.current_stream().wait_stream(capture_stream)
            elif graph is None:
                loss = backward_batch()
            else:
                graph.replay()
                loss = captured_loss
            opt.step()
            lr.step()
            with torch.no_grad():
                if i % 5 == 0 or i == steps:
                    torch._foreach_lerp_(
                        list(ema.parameters()),
                        list(net.parameters()),
                        max(0.025, 5 / i) if i >= 5 else 1.0,
                    )
                loss_sum.add_(loss.detach())
            if i % log_every == 0 or i == steps:
                avg = loss_sum.item() / ((i - 1) % log_every + 1)
                elapsed = time.monotonic() - start
                print(
                    f"{name} {i}/{steps}   loss={avg:.5f}   {elapsed:.1f}s", flush=True
                )
                fields = []
                if vae:
                    fields = (extra_sum / ((i - 1) % log_every + 1)).tolist() + [beta]
                    print(
                        "  recon {:.5f}  aux {:.5f}  kl {:.3f}  beta {:.5f}".format(
                            *fields
                        ),
                        flush=True,
                    )
                    extra_sum.zero_()
                writer.writerow([i, avg, elapsed] + fields)
                f.flush()
                loss_sum.zero_()
                tmp = dest / f"{name}.pt.tmp"
                torch.save(ema.state_dict(), tmp)
                tmp.replace(dest / f"{name}.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_dataset(p)
    p.add_argument("--model", choices=["strict", "free", "both"], default="both")
    p.add_argument("--family", choices=list(FAMILIES), default="flow")
    p.add_argument(
        "--beta", type=float, help=f"Peak VAE KL coefficient (default: {BETA})"
    )
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=314)
    args = p.parse_args()
    if args.steps < 1 or args.batch < 1:
        p.error("steps and batch must be positive")
    if args.beta is None:
        args.beta = BETA
    elif args.family == "flow":
        p.error("--beta requires --family vae or split")
    elif not math.isfinite(args.beta) or args.beta < 0:
        p.error("--beta must be finite and nonnegative")
    modes = ("strict", "free") if args.model == "both" else (args.model,)
    for model in modes:
        train(
            model,
            args.steps,
            args.batch,
            args.seed,
            args.family,
            args.beta,
            dataset=args.dataset,
        )
