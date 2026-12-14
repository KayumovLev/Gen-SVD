"""Numerical checks that run without training data or downloaded weights."""

import unittest
from unittest.mock import patch

import torch

from svdgen.data import D, K, decompose, frames, valid
from svdgen.edit import sweep
from svdgen.flow import FAST_STEPS, TOKEN, Flow, constrain, encode, previous
from svdgen.models import FAMILIES
from svdgen.split import SplitVAE, encode_sequence
from svdgen.vae import BETA, ConditionalVAE


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(2026)
        self.images = torch.rand(3, D, D)
        self.tokens = decompose(self.images)[:, :K]
        self.labels = torch.tensor([2, 7, 8])

    def test_svd_round_trip(self):
        x = self.images.double()
        reconstruction = frames(decompose(x))[:, -1]
        if not torch.allclose(x, reconstruction, rtol=1e-10, atol=1e-12):
            self.fail("Full SVD failed to recover the input pixels")

    def test_zero_rank(self):
        x = torch.zeros_like(self.images)
        x[0, :4, :4] = torch.eye(4)
        x[1, 0, :] = 1
        if valid(decompose(x)).sum(1).tolist() != [4, 1, 0]:
            self.fail("A null singular value became a training target")

    def test_strict_prefix_recovery(self):
        history = torch.empty(3, 0, TOKEN, dtype=torch.double)
        for _ in range(K):
            proposal = torch.randn(3, TOKEN, dtype=torch.double)
            proposal[:, 0] = 0.83
            term = constrain(proposal, history, True)
            history = torch.cat((history, term[:, None]), 1)
        path = frames(history)
        recovered = frames(decompose(path[:, -1])[:, :K])
        if not torch.allclose(path, recovered, rtol=1e-8, atol=1e-10):
            self.fail("Reapplying SVD changed an intermediate image")

    def test_parallel_proposal(self):
        history = self.tokens[:, :2]
        same = history[:, -1].clone()
        same[:, 0] = 0.7
        strict = constrain(same, history, True)
        free = constrain(same, history, False)
        if not torch.allclose(free, same, atol=1e-6):
            self.fail("Free mode changed a repeated unit direction")
        for sl in (slice(1, D + 1), slice(D + 1, None)):
            basis = torch.cat((history[:, :, sl], strict[:, None, sl]), 1)
            if not torch.allclose(basis @ basis.mT, torch.eye(3), atol=1e-5):
                self.fail("Strict mode lost orthonormality")

    def test_replay_preserves_prefix_and_noise(self):
        for family, model_type in FAMILIES.items():
            for strict in (True, False):
                with self.subTest(family=family, strict=strict):
                    model = model_type(strict)
                    model.stats.copy_(encode(self.tokens, strict)[1])
                    inputs = (
                        {"steps": FAST_STEPS, "solver": "ab2"}
                        if family == "flow"
                        else {}
                    )
                    z = model.generate(self.labels, seed=8, **inputs)
                    replay = model.generate(self.labels, z[:, :3], seed=8, **inputs)
                    if not torch.equal(z, replay):
                        self.fail("Continuing the same random draws changed the output")
                    if strict and not (z[:, 1:, 0] < z[:, :-1, 0]).all():
                        self.fail("Strict weights must decrease")

    def test_solver_times(self):
        model = Flow(False)
        times = []

        def velocity(x, t, *args):
            times.append(t[0, 0].item())
            return torch.zeros_like(x) + t

        with patch.object(model, "velocity", velocity):
            model.generate(self.labels, terms=2, steps=(2, 4), solver="ab2")
        if times != [0, 0.5, 0, 0.25, 0.5, 0.75] or sum(FAST_STEPS) != 48:
            self.fail("The solver failed to restart for each new term")

    def test_vae_loss_and_gradients(self):
        for model_type in (ConditionalVAE, SplitVAE):
            model = model_type()
            target, stats = encode(self.tokens, True)
            model.stats.copy_(stats)
            k = torch.tensor([0, 2, 5])
            j = torch.arange(3)
            images = frames(self.tokens)[j, k - 1]
            images[0].zero_()
            loss, parts = model.loss(
                target[j, k],
                images,
                k,
                self.labels,
                previous(self.tokens[..., 0])[j, k],
                self.tokens,
                BETA,
            )
            if not torch.allclose(loss, parts[0] + parts[1] + BETA * parts[2]):
                self.fail("Inconsistent reconstruction and KL losses")
            loss.backward()
            for name, p in model.named_parameters():
                if p.grad is None or not p.grad.isfinite().all():
                    self.fail(f"Invalid gradient for {name}")

    def test_split_axes(self):
        model = SplitVAE()
        model.stats.copy_(encode(self.tokens, True)[1])
        codes, _ = encode_sequence(model, self.tokens, self.labels)
        for index, axis in enumerate((1, 2, 10)):
            result = sweep(
                model, 2, codes[:, 0], 3, axis, torch.tensor([-1.0, 0.0, 1.0])
            )
            terms = result["terms"][:, 2].split((1, D, D), -1)
            for i, part in enumerate(terms):
                equal = torch.allclose(part[0], part[2], atol=1e-6)
                if equal == (i == index):
                    self.fail(f"Unexpected change in factor {i} on axis {axis}")

    def test_last_term_edit(self):
        model = ConditionalVAE()
        model.stats.copy_(encode(self.tokens, True)[1])
        z = torch.randn(K, model.latent_dim)
        edit = sweep(model, 8, z, K, 1, torch.tensor([-1.0, 0.0, 1.0]))
        if not torch.allclose(edit["local"], edit["replay"], atol=1e-6):
            self.fail("The last term has no later terms to regenerate")
