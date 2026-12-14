"""Shared helpers: device, seeding, loading a trained run, prediction."""
import json
import os
import random

import numpy as np
import torch

from models import build_model
from pooling import method_label


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:            # very old torch without weights_only
        return torch.load(path, map_location="cpu")


def load_config(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "config.json")) as f:
        return json.load(f)


def load_run(run_dir: str, ckpt: str = "last", device=None):
    """Rebuild the model from config.json and load weights (ckpt = 'last' or 'best')."""
    cfg = load_config(run_dir)
    model = build_model(cfg["arch"], cfg["pool"], cfg["num_classes"], num_down=cfg["num_down"],
                        lpf=cfg["lpf"], padding_mode=cfg["padding_mode"])
    path = os.path.join(run_dir, f"{ckpt}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found (did training finish?)")
    state = torch_load(path)
    model.load_state_dict(state["model"])
    model.to(device or get_device()).eval()
    return model, cfg


def run_label(cfg: dict) -> str:
    return cfg.get("label") or method_label(cfg["pool"], cfg["lpf"])


@torch.no_grad()
def predict(model, x):
    return model(x).argmax(dim=1)


@torch.no_grad()
def probs(model, x):
    return torch.softmax(model(x).float(), dim=1)


def df_to_markdown(df, floatfmt="{:.2f}") -> str:
    """Markdown table without needing the optional 'tabulate' package."""
    def fmt(v):
        if v is None or (isinstance(v, float) and v != v):
            return "-"
        return floatfmt.format(v) if isinstance(v, float) else str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def denormalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    """(C,H,W) normalised tensor -> (H,W,C) numpy image in [0,1] for plotting."""
    m = torch.tensor(mean).view(-1, 1, 1)
    s = torch.tensor(std).view(-1, 1, 1)
    return (x.cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
