"""Conditional Flow Matching with Euler and two-step Adams–Bashforth sampling."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import D, K, canonical, components, valid

WIDTH = 384
TOKEN = 1 + 2 * D
# Spend more evaluations on the large, early terms. One entry per SVD position.
FAST_STEPS = (8, 8, 6, 5, 4, 3, 3, 3, 2, 2, 2, 2)


def step_counts(steps, terms):
    """Euler steps for each absolute token position, including any frozen prefix."""
    if not 1 <= terms <= K:
        raise ValueError(f"Expected between 1 and {K} terms")
    counts = (steps,) * terms if isinstance(steps, int) else tuple(steps)
    if len(counts) != terms or any(not isinstance(n, int) or n < 1 for n in counts):
        raise ValueError(f"Expected one positive step count or {terms} positive counts")
    return counts


def previous(s):
    return F.pad(s[:, :-1], (1, 0), value=1.0)


def encode(z, strict):
    """Normalise the scalar separately at each step. Exclude null singular values."""
    s = z[..., 0]
    scalar = s.clamp_min(1e-6).log()
    if strict:
        scalar[:, 1:] = torch.logit(s[:, 1:] / s[:, :-1].clamp_min(1e-7), eps=1e-5)
    mask = valid(z).float()
    mean = (scalar * mask).sum(0) / mask.sum(0)
    std = (
        (((scalar - mean).square() * mask).sum(0) / mask.sum(0)).sqrt().clamp_min(0.01)
    )
    target = torch.cat(
        (((scalar - mean) / std)[..., None], z[..., 1:] * math.sqrt(D)), -1
    )
    return target, torch.stack((mean, std))


def constrain(token, hist, strict, rng=None, *, canonicalize=True):
    """Convert physical σ (or fraction of previous σ) and proposal vectors into an update."""
    s, a, b = token.split((1, D, D), -1)
    u = v = None
    if strict and hist.size(1):
        p, u, v = hist.split((1, D, D), -1)
        s = s.clamp(1e-6, 1 - 1e-6) * p[:, -1]
        a, b = project(a, u), project(b, v)
    # A null proposal has no direction. Redraw it in the remaining subspace.
    bad_a, bad_b = (vec.norm(dim=-1) < 1e-6 for vec in (a, b))
    if (bad_a | bad_b).any():
        a = replace_null(a, u, bad_a, rng)
        b = replace_null(b, v, bad_b, rng)
    u, v = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    if canonicalize:
        u, v = canonical(u, v)
    return torch.cat((s, u, v), -1)


def replace_null(x, basis, mask, rng):
    out = x.clone()
    draw = torch.randn(x[mask].shape, device=x.device, dtype=x.dtype, generator=rng)
    out[mask] = project(draw, basis[mask]) if basis is not None else draw
    return out


def project(x, basis):
    # Re-orthogonalize to reduce drift when a proposal nearly lies in the span.
    for _ in range(2):
        x = x - torch.bmm(torch.bmm(x[:, None], basis.mT), basis).squeeze(1)
    return x


class Block(nn.Module):
    def __init__(self, width=WIDTH):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.SiLU(),
            nn.Linear(width * 2, width),
        )

    def forward(self, x):
        return x + self.layers(x)


class Flow(nn.Module):
    def __init__(self, strict=True):
        super().__init__()
        self.strict = strict
        self.register_buffer("stats", torch.zeros(2, K))
        self.register_buffer("freqs", torch.arange(1, 9) * math.pi)
        self.image = nn.Sequential(
            nn.Linear(D * D, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH)
        )
        self.label = nn.Embedding(11, 64)  # label 10 is the dropped condition
        self.step = nn.Embedding(K, 32)
        self.embed = nn.Linear(TOKEN + 16 + 64 + 32 + 1, WIDTH)
        self.blocks = nn.Sequential(
            *[Block() for _ in range(5)], nn.LayerNorm(WIDTH), nn.Linear(WIDTH, TOKEN)
        )

    def context(self, image, k, y, prev):
        cond = torch.cat((self.step(k), self.label(y), prev.reshape(-1, 1)), -1)
        return self.image(image.flatten(1) * 3.0), cond

    def velocity(self, x, t, image, cond):
        phase = t * self.freqs
        features = torch.cat((x, phase.sin(), phase.cos(), cond), -1)
        return self.blocks(self.embed(features) + image)

    def loss(self, target, image, k, y, prev):
        # Linear Gaussian -> data path. Regress the velocity, not the next pixel image.
        eps = torch.randn_like(target)
        t = torch.rand_like(target[:, :1])
        y = torch.where(torch.rand_like(t[:, 0]) < 0.12, 10, y)
        velocity = self.velocity(
            torch.lerp(eps, target, t), t, *self.context(image, k, y, prev)
        )
        return F.mse_loss(velocity.float(), target - eps)

    @torch.no_grad()
    def generate(
        self,
        y,
        prefix=None,
        *,
        seed=42,
        steps=24,
        terms=K,
        solver="euler",
        guidance=1.5,
        noise_scale=1.0,
        noise=None,
        trace=None,
    ):
        """Return unrounded triples. 'terms' includes the supplied prefix."""
        counts = step_counts(steps, terms)
        if solver not in ("euler", "ab2"):
            raise ValueError("solver must be 'euler' or 'ab2'")
        if noise_scale < 0:
            raise ValueError("Need nonnegative noise")
        n = len(y)
        rng = torch.Generator(device=y.device).manual_seed(seed)
        # Keep the original RNG shape so shorter runs use exactly the same noise.
        if noise is None:
            noise = torch.randn((K, n, TOKEN), generator=rng, device=y.device)
        if noise.shape != (K, n, TOKEN):
            raise ValueError(f"Expected noise [{K}, batch, {TOKEN}]")
        noise = noise * noise_scale
        z = noise.new_empty(n, 0, TOKEN) if prefix is None else prefix
        if z.ndim != 3 or z.size(0) != n or z.size(1) > terms or z.size(2) != TOKEN:
            raise ValueError(f"Expected prefix [batch, k <= {terms}, {TOKEN}]")
        if not valid(z).all():
            raise ValueError("The prefix contains zero singular values")
        image = components(z).sum(1)
        label = torch.cat((y, torch.full_like(y, 10)))
        for k in range(z.size(1), terms):
            prev = z[:, -1, 0] if k else image.new_ones(n)
            ctx = self.context(
                image.repeat(2, 1, 1), torch.full_like(label, k), label, prev.repeat(2)
            )
            x = noise[k]
            if trace is not None:
                trace.append([x])
            # Traverse the entire interval [0,1] even when taking fewer steps.
            count = counts[k]
            last_velocity = None
            for i in range(count):
                t = x.new_full((2 * n, 1), i / count)
                v, uncond = self.velocity(x.repeat(2, 1), t, *ctx).chunk(2)
                v = torch.lerp(uncond, v, guidance)
                # Adams–Bashforth 2 uses one fresh evaluation. Restart with
                # Euler for every new token because noise and context change.
                slope = v
                if solver == "ab2" and last_velocity is not None:
                    slope = v + 0.5 * (v - last_velocity)
                last_velocity = v
                x = x + slope / count
                if trace is not None:
                    trace[-1].append(x)
            value = x[:, :1] * self.stats[1, k] + self.stats[0, k]
            sigma = (
                value.sigmoid() if self.strict and k else value.clamp(-12.0, 3.0).exp()
            )
            new = constrain(torch.cat((sigma, x[:, 1:]), -1), z, self.strict, rng)
            z = torch.cat((z, new[:, None]), 1)
            image = image + components(new)
        return z
