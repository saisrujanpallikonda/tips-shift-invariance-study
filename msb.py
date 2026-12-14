"""
Maximum-Sampling Bias (MSB) - the paper's explanation of WHY TIPS helps.

Paper definition: MSB = fraction of pooling-window locations for which the
maximum signal value is sampled. MaxPool has MSB = 1 by construction; the
paper finds lower MSB correlates with higher shift invariance, and TIPS has
the lowest MSB.

For every down-sampling layer we compare its output with the 2x2 window
it covers in the layer's input:
  msb           = mean over windows of 1[ output == max(window) ]  (hard, paper's definition)
  rel_magnitude = mean of (output - min(window)) / (max(window) - min(window))
                  (soft version: 1 = always passes the max, 0 = always the min)
For "LPF" variants the windows are taken on the input *before* the blur.

  python msb.py runs/cifar10_resnet18_*
Writes <run>/msb.json and results/msb.csv
"""
import argparse
import json
import os

import pandas as pd
import torch
import torch.nn.functional as F

from common import df_to_markdown, get_device, load_run, run_label
from data import get_test_loader
from pooling import PoolLayer, pad_to_even


class MSBMeter:
    def __init__(self):
        self.hits = self.windows = 0
        self.rel_sum = 0.0
        self.rel_n = 0

    def hook(self, module, inputs, output):
        x = pad_to_even(inputs[0].float())
        y = output.float()
        wmax = F.max_pool2d(x, 2)
        wmin = -F.max_pool2d(-x, 2)
        h, w = min(y.shape[-2], wmax.shape[-2]), min(y.shape[-1], wmax.shape[-1])
        y, wmax, wmin = y[..., :h, :w], wmax[..., :h, :w], wmin[..., :h, :w]
        hit = torch.isclose(y, wmax, rtol=1e-3, atol=1e-5)
        self.hits += hit.sum().item()
        self.windows += hit.numel()
        rng = wmax - wmin
        valid = rng > 1e-6
        if valid.any():
            rel = ((y - wmin) / rng.clamp_min(1e-6))[valid].clamp(0, 1)
            self.rel_sum += rel.sum().item()
            self.rel_n += rel.numel()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--num_batches", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default="./results")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    rows = []
    for run in args.runs:
        if not os.path.exists(os.path.join(run, "config.json")):
            continue
        model, cfg = load_run(run, args.ckpt, device)
        meter = MSBMeter()
        handles = [m.register_forward_hook(meter.hook) for m in model.modules() if isinstance(m, PoolLayer)]
        loader, _ = get_test_loader(cfg["dataset"], cfg["data_dir"], args.batch_size, args.workers)
        for b, (x, _) in enumerate(loader):
            if b >= args.num_batches:
                break
            model(x.to(device))
        for h in handles:
            h.remove()
        r = dict(run=os.path.basename(os.path.normpath(run)), method=run_label(cfg),
                 msb=100 * meter.hits / max(1, meter.windows),
                 rel_magnitude=meter.rel_sum / max(1, meter.rel_n))
        with open(os.path.join(run, "msb.json"), "w") as f:
            json.dump(r, f, indent=2)
        rows.append(r)
        print(r)

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out_dir, "msb.csv"), index=False)
        print("\n" + df_to_markdown(df, "{:.3f}"))


if __name__ == "__main__":
    main()
