"""
Evaluate trained runs exactly like the paper's Tables 1-2:

  Accuracy      : top-1 on the unshifted test set
  Consistency   : P[ f(shift1(x)) == f(shift2(x)) ]              (two random shifts)
  Fidelity      : P[ f(shift1(x)) == f(shift2(x)) == y ]          (consistent AND correct)
for both STANDARD (zero-fill) and CIRCULAR shifts.
Shifts are random integers in [-max_shift, max_shift] per axis, per image;
default max_shift = image_size // 8 (paper: shifts ~ U(0, h/8)) -> 4 px on CIFAR.
Repeated over --trials random draws (mean +- std reported, paper uses 5).

  python evaluate.py runs/cifar10_resnet18_maxpool_s0 runs/cifar10_resnet18_tips_s0
  python evaluate.py runs/cifar10_*           # all runs

Writes  <run>/eval.json  and prints a table.
"""
import argparse
import json
import os

import numpy as np
import torch
from tqdm import tqdm

from common import get_device, load_run, predict, run_label
from data import get_test_loader
from shifts import sample_shifts, shift_batch

MODES = ("standard", "circular")


@torch.no_grad()
def evaluate_run(model, loader, device, max_shift, trials, seed=0):
    res = {m: {"consistency": [], "fidelity": [], "shifted_acc": [], "agree_with_clean": []} for m in MODES}
    clean_correct = total = 0
    for t in range(trials):
        g = torch.Generator().manual_seed(seed * 1000 + t)
        cnt = {m: dict(cons=0, fid=0, sacc=0, agree=0) for m in MODES}
        n = 0
        for x, y in tqdm(loader, desc=f"trial {t + 1}/{trials}", leave=False):
            x, y = x.to(device), y.to(device)
            p0 = predict(model, x)
            if t == 0:
                clean_correct += (p0 == y).sum().item()
                total += y.numel()
            for m in MODES:
                h1, w1 = sample_shifts(len(y), max_shift, g)
                h2, w2 = sample_shifts(len(y), max_shift, g)
                p1 = predict(model, shift_batch(x, h1, w1, m))
                p2 = predict(model, shift_batch(x, h2, w2, m))
                same = p1 == p2
                cnt[m]["cons"] += same.sum().item()
                cnt[m]["fid"] += (same & (p1 == y)).sum().item()
                cnt[m]["sacc"] += (p1 == y).sum().item()
                cnt[m]["agree"] += (p1 == p0).sum().item()
            n += y.numel()
        for m in MODES:
            res[m]["consistency"].append(100 * cnt[m]["cons"] / n)
            res[m]["fidelity"].append(100 * cnt[m]["fid"] / n)
            res[m]["shifted_acc"].append(100 * cnt[m]["sacc"] / n)
            res[m]["agree_with_clean"].append(100 * cnt[m]["agree"] / n)
    out = {"accuracy": 100 * clean_correct / total}
    for m in MODES:
        out[m] = {}
        for k, v in res[m].items():
            out[m][k + "_mean"] = float(np.mean(v))
            out[m][k + "_std"] = float(np.std(v))
            out[m][k + "_trials"] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--max_shift", type=int, default=None, help="default: image_size // 8")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test_subset", type=int, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)

    rows = []
    for run in args.runs:
        if not os.path.exists(os.path.join(run, "config.json")):
            print(f"skip {run} (no config.json)")
            continue
        model, cfg = load_run(run, args.ckpt, device)
        loader, _ = get_test_loader(cfg["dataset"], cfg["data_dir"], args.batch_size,
                                    args.workers, subset=args.test_subset)
        max_shift = args.max_shift or max(1, cfg["image_size"] // 8)
        print(f"\n== {run}  ({run_label(cfg)}, max shift {max_shift}px)")
        r = evaluate_run(model, loader, device, max_shift, args.trials, seed=0)
        r.update(run=os.path.basename(os.path.normpath(run)), method=run_label(cfg),
                 dataset=cfg["dataset"], arch=cfg["arch"], pool=cfg["pool"], lpf=cfg["lpf"],
                 seed=cfg["seed"], padding_mode=cfg["padding_mode"], max_shift=max_shift,
                 trials=args.trials, ckpt=args.ckpt)
        with open(os.path.join(run, "eval.json"), "w") as f:
            json.dump(r, f, indent=2)
        rows.append(r)

    if rows:
        print("\n| Method | Acc | Std Consistency | Std Fidelity | Circ Consistency | Circ Fidelity |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            s, c = r["standard"], r["circular"]
            print(f"| {r['method']} ({r['run']}) | {r['accuracy']:.2f} | "
                  f"{s['consistency_mean']:.2f}±{s['consistency_std']:.2f} | "
                  f"{s['fidelity_mean']:.2f}±{s['fidelity_std']:.2f} | "
                  f"{c['consistency_mean']:.2f}±{c['consistency_std']:.2f} | "
                  f"{c['fidelity_mean']:.2f}±{c['fidelity_std']:.2f} |")


if __name__ == "__main__":
    main()
