"""A single conditional VAE shared across the twelve SVD positions."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import D, K, components, valid
from .flow import TOKEN, WIDTH, Block, constrain, project

LATENT = 16
BETA = 0.023


class ConditionalVAE(nn.Module):
    latent_dim = LATENT
    canonicalize = True

    def __init__(self, strict=True):
        super().__init__()
        self.strict = strict
        self.register_buffer("stats", torch.zeros(2, K))
        self.register_buffer("energy", torch.ones(K))
        self.label = nn.Embedding(10, 64)
        self.step = nn.Embedding(K, 32)
        self.image = nn.Sequential(
            nn.Linear(D * D, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH)
        )
        self.condition = nn.Linear(64 + 32 + 1, WIDTH)
        self.shared = nn.Sequential(Block(), nn.LayerNorm(WIDTH))
        self.init_heads()

    def init_heads(self):
        self.encoder = nn.Sequential(
            nn.Linear(WIDTH + TOKEN, WIDTH),
            Block(),
            Block(),
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * LATENT),
        )
        self.decoder = nn.Sequential(
            nn.Linear(WIDTH + LATENT, WIDTH),
            Block(),
            Block(),
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, TOKEN),
        )

    def context(self, image, k, y, prev):
        cond = torch.cat((self.step(k), self.label(y), prev.reshape(-1, 1)), -1)
        return self.shared(self.image(image.flatten(1) * 3.0) + self.condition(cond))

    def posterior(self, h, target):
        mu, logvar = self.encoder(torch.cat((h, target), -1)).float().chunk(2, -1)
        return mu, logvar.clamp(-12.0, 6.0)

    def decode(self, h, latent):
        return self.decoder(torch.cat((h, latent), -1)).float()

    def scale(self, s, k):
        value = s * self.stats[1, k] + self.stats[0, k]
        raw = value.clamp(-12.0, 3.0).exp()
        if self.strict:
            raw = torch.where(k > 0, value.sigmoid().clamp(1e-6, 1 - 1e-6), raw)
        return raw

    def loss(self, target, image, k, y, prev, triples, beta):
        """Teacher forcing. Only q sees the true next token, p sees the past and a latent."""
        h = self.context(image, k, y, prev)
        mu, logvar = self.posterior(h, target)
        latent = mu + (logvar * 0.5).exp() * torch.randn_like(mu)
        decoded = self.decode(h, latent)
        # Keep the projection, matrix error and KL in float32 even with AMP.
        with torch.autocast(device_type=image.device.type, enabled=False):
            a, b = decoded[:, 1:].chunk(2, -1)
            sigma = self.scale(decoded[:, 0], k)
            if self.strict:
                # The rows past the prefix are zero, including the target position.
                mask = torch.arange(K, device=k.device)[None, :] < k[:, None]
                U, V = (triples[:, :, 1:] * mask[:, :, None]).chunk(2, -1)
                a, b = project(a, U), project(b, V)
                sigma = sigma * prev
            pred = torch.cat(
                (sigma[:, None], F.normalize(a, dim=-1), F.normalize(b, dim=-1)), -1
            )
            actual = triples[torch.arange(len(k), device=k.device), k]
            error = (components(pred) - components(actual)).square().sum((1, 2))
            recon = (error / self.energy[k]).mean()
            # Canonical signs fix the ambiguity in the two auxiliary target losses.
            aux = 0.20 * F.mse_loss(decoded[:, 1:], target[:, 1:]) + 0.10 * F.mse_loss(
                decoded[:, 0], target[:, 0]
            )
            kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum(-1).mean()
            loss = recon + aux + beta * kl
        return loss, torch.stack((recon.detach(), aux.detach(), kl.detach()))

    @torch.no_grad()
    def generate(
        self, y, prefix=None, *, seed=42, terms=K, noise_scale=1.0, latents=None
    ):
        """An independent standard-normal draw for each new term, no encoder or ODE."""
        if not 1 <= terms <= K or noise_scale < 0:
            raise ValueError("Invalid terms or noise scale")
        n = len(y)
        rng = torch.Generator(device=y.device).manual_seed(seed)
        if latents is None:
            latents = torch.randn(
                (K, n, self.latent_dim), device=y.device, generator=rng
            )
        if latents.shape != (K, n, self.latent_dim):
            raise ValueError(f"Expected latents [{K}, batch, {self.latent_dim}]")
        z = latents.new_empty(n, 0, TOKEN) if prefix is None else prefix
        if z.ndim != 3 or z.size(0) != n or z.size(1) > terms or z.size(2) != TOKEN:
            raise ValueError(f"Expected prefix [batch, k <= {terms}, {TOKEN}]")
        if not valid(z).all():
            raise ValueError("The prefix contains zero singular values")
        image = components(z).sum(1)
        for k in range(z.size(1), terms):
            prev = z[:, -1, 0] if k else image.new_ones(n)
            step = torch.full_like(y, k)
            h = self.context(image, step, y, prev)
            x = self.decode(h, latents[k] * noise_scale)
            weight = self.scale(x[:, 0], step)
            new = constrain(
                torch.cat((weight[:, None], x[:, 1:]), -1),
                z,
                self.strict,
                rng,
                canonicalize=self.canonicalize,
            )
            z = torch.cat((z, new[:, None]), 1)
            image = image + components(new)
        return z
