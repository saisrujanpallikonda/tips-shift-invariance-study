"""
Ablation: accuracy vs. shift magnitude.

Every test image is shifted by exactly d pixels vertically AND horizontally
(random direction per image, identical for every model so the comparison is fair),
for d = 0, 1, ..., max_d, with standard and circular shifts. We record
  * accuracy on the shifted images
  * agreement with the model's own prediction on the unshifted image
    (= "did the prediction flip because of the shift?")

  python shift_sweep.py runs/cifar10_resnet18_maxpool_s0 runs/cifar10_resnet18_tips_s0
  python shift_sweep.py runs/cifar10_resnet18_* --max_d 8

Outputs: results/shift_sweep.csv, results/shift_sweep.png, results/shift_sweep_table.md
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from tqdm import tqdm

from common import get_device, load_run, predict, run_label
from data import get_test_loader
from shifts import random_signs, shift_batch

MODES = ("standard", "circular")


@torch.no_grad()
def sweep(model, loader, device, max_d, seed=0):
    acc = {(m, d): 0 for m in MODES for d in range(max_d + 1)}
    agree = dict(acc)
    n = 0
    for b, (x, y) in enumerate(tqdm(loader, leave=False)):
        x, y = x.to(device), y.to(device)
        g = torch.Generator().manual_seed(seed * 100003 + b)       # same signs for every model
        sh, sw = random_signs(len(y), g), random_signs(len(y), g)
        p0 = predict(model, x)
        for m in MODES:
            for d in range(max_d + 1):
                p = p0 if d == 0 else predict(model, shift_batch(x, sh * d, sw * d, m))
                acc[(m, d)] += (p == y).sum().item()
                agree[(m, d)] += (p == p0).sum().item()
        n += y.numel()
    return [dict(mode=m, shift=d, accuracy=100 * acc[(m, d)] / n, agreement=100 * agree[(m, d)] / n)
            for m in MODES for d in range(max_d + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--max_d", type=int, default=None, help="default: image_size // 4 (8 px on CIFAR)")
    ap.add_argument("--table_shifts", default="0,1,2,3,5,8", help="columns of the markdown table")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test_subset", type=int, default=None)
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
        loader, _ = get_test_loader(cfg["dataset"], cfg["data_dir"], args.batch_size,
                                    args.workers, subset=args.test_subset)
        max_d = args.max_d if args.max_d is not None else max(1, cfg["image_size"] // 4)
        print(f"sweep {run} (0..{max_d}px)")
        for r in sweep(model, loader, device, max_d):
            r.update(run=os.path.basename(os.path.normpath(run)), method=run_label(cfg),
                     arch=cfg["arch"], dataset=cfg["dataset"], seed=cfg["seed"])
            rows.append(r)
    if not rows:
        print("no runs found")
        return

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "shift_sweep.csv"), index=False)
    agg = df.groupby(["method", "mode", "shift"], sort=False)[["accuracy", "agreement"]].mean().reset_index()

    # ---- plot: rows = metric, cols = shift type
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for j, m in enumerate(MODES):
        for i, (metric, ylabel) in enumerate([("accuracy", "Accuracy on shifted images (%)"),
                                              ("agreement", "Prediction unchanged vs. unshifted (%)")]):
            ax = axes[i, j]
            for method, sub in agg[agg["mode"] == m].groupby("method", sort=False):
                ax.plot(sub["shift"], sub[metric], marker="o", linewidth=2,
                        label=method, zorder=3 if method.startswith("TIPS") else 2)
            ax.set_title(f"{m.capitalize()} shift")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            if i == 1:
                ax.set_xlabel("Shift magnitude d (pixels, both axes)")
    axes[0, 0].legend()
    fig.suptitle("Robustness to pixel shifts", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "shift_sweep.png"), dpi=150)

    # ---- markdown table (the "0px 1px 2px 3px 5px" table)
    cols = [int(c) for c in args.table_shifts.split(",") if int(c) <= agg["shift"].max()]
    lines = []
    for m in MODES:
        for metric in ("accuracy", "agreement"):
            lines.append(f"\n**{m.capitalize()} shift - {metric} (%)**\n")
            lines.append("| Model | " + " | ".join(f"{c} px" for c in cols) + " |")
            lines.append("|---|" + "---|" * len(cols))
            for method, sub in agg[agg["mode"] == m].groupby("method", sort=False):
                vals = sub.set_index("shift")[metric]
                lines.append(f"| {method} | " + " | ".join(f"{vals[c]:.2f}" for c in cols) + " |")
    text = "\n".join(lines)
    with open(os.path.join(args.out_dir, "shift_sweep_table.md"), "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {args.out_dir}/shift_sweep.png, shift_sweep.csv, shift_sweep_table.md")


if __name__ == "__main__":
    main()
