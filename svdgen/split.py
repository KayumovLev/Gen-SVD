"""Three independent conditional posterior/decoder paths for each SVD term."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import D
from .flow import WIDTH, Block
from .vae import ConditionalVAE

SIZES = (1, 8, 8)
FACTORS = ("sigma", "u", "v")


def head(extra, out, width):
    return nn.Sequential(
        nn.Linear(WIDTH + extra, width),
        Block(width),
        Block(width),
        nn.LayerNorm(width),
        nn.Linear(width, out),
    )


class SplitVAE(ConditionalVAE):
    """Only the incoming context is shared. No sign coupling at inference."""

    latent_dim = sum(SIZES)
    canonicalize = False

    def init_heads(self):
        self.encoders = nn.ModuleDict(
            {
                "sigma": head(1, 2, 96),
                "u": head(D, 2 * SIZES[1], 256),
                "v": head(D, 2 * SIZES[2], 256),
            }
        )
        self.decoders = nn.ModuleDict(
            {
                "sigma": head(0, 2, 96),
                "u": head(SIZES[1], D, 256),
                "v": head(SIZES[2], D, 256),
            }
        )

    def posterior(self, h, target):
        parts = target.split((1, D, D), -1)
        pairs = [
            self.encoders[name](torch.cat((h, part), -1)).float().chunk(2, -1)
            for name, part in zip(FACTORS, parts)
        ]
        mu, logvar = (torch.cat(group, -1) for group in zip(*pairs))
        return mu, logvar.clamp(-12.0, 6.0)

    def decode(self, h, latent):
        zs, zu, zv = latent.split(SIZES, -1)
        # Monotone in z_sigma for fixed context, prior to numerical clipping.
        center, width = self.decoders["sigma"](h).float().chunk(2, -1)
        scalar = center + F.softplus(width) * zs
        a = self.decoders["u"](torch.cat((h, zu), -1)).float()
        b = self.decoders["v"](torch.cat((h, zv), -1)).float()
        return torch.cat((scalar, a, b), -1)


@torch.no_grad()
def encode_sequence(model, tokens, labels):
    """Encode all terms using their supplied histories, before autoregressive replay."""
    from math import sqrt

    from .data import K, frames
    from .flow import previous

    if tokens.shape != (len(labels), K, 1 + 2 * D) or not (tokens[..., 0] > 0).all():
        raise ValueError("Expected 12 nonzero terms per image")
    sigma = tokens[..., 0]
    prev = previous(sigma)
    scalar = sigma.log()
    if model.strict:
        scalar[:, 1:] = torch.logit(sigma[:, 1:] / prev[:, 1:], eps=1e-5)
    scalar = (scalar - model.stats[0]) / model.stats[1]
    target = torch.cat([scalar[..., None], tokens[..., 1:] * sqrt(D)], -1)
    images = F.pad(frames(tokens[:, :-1]), (0, 0, 0, 0, 1, 0))
    indices = torch.arange(K, device=labels.device).expand_as(sigma)
    h = model.context(
        images.flatten(0, 1),
        indices.flatten(),
        labels.repeat_interleave(K),
        prev.flatten(),
    )
    mu, logvar = model.posterior(h, target.flatten(0, 1))
    return tuple(
        x.view(len(labels), K, -1).transpose(0, 1).contiguous() for x in (mu, logvar)
    )
