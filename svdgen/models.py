"""Use local training checkpoints first. Published Fashion weights are inference only."""

import numpy as np
import torch

from .data import DEVICE, run_dir
from .flow import Flow
from .pretrained import fetch
from .split import SplitVAE
from .vae import ConditionalVAE

FAMILIES = {"flow": Flow, "vae": ConditionalVAE, "split": SplitVAE}


def checkpoint(dataset, family, mode):
    return run_dir(dataset) / f"{family}_{mode}.pt"


def inference_model(family, mode):
    """Match the tensor layout of the published inference weights."""
    model = FAMILIES[family](mode == "strict")
    if family == "vae":
        del model.encoder, model.energy
    return model


def restore(dataset, family, mode, device=DEVICE):
    path = checkpoint(dataset, family, mode)
    if path.is_file():
        model = FAMILIES[family](mode == "strict")
        state = torch.load(path, map_location="cpu", weights_only=True)
    elif dataset == "fashion" and family in ("flow", "vae"):
        model = inference_model(family, mode)
        raw = np.fromfile(fetch(f"{family}_{mode}"), dtype="<f4")
        state = model.state_dict()
        start = 0
        for key, tensor in state.items():
            stop = start + tensor.numel()
            state[key] = torch.from_numpy(raw[start:stop]).view_as(tensor)
            start = stop
        if start != len(raw):
            raise ValueError("Unexpected length for the published model")
    else:
        raise FileNotFoundError(
            f"Train this model with python -m svdgen.train --dataset {dataset} "
            f"--family {family} --model {mode}"
        )
    model.load_state_dict(state)
    return model.eval().to(device)
