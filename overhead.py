"""
Computational overhead of each pooling operator (checks the paper's
"marginal computational overhead" claim). Needs no trained weights.

  python overhead.py --dataset cifar10 --arch resnet18
  python overhead.py --dataset cifar10 --arch resnet18 --runs runs/cifar10_resnet18_*   # + real epoch times

Measures: #params, FLOPs per image, inference latency, training-step time.
Output: results/overhead.csv, results/overhead.md
"""
import argparse
import csv
import glob
import os
import time

import pandas as pd
import torch
import torch.nn.functional as F

from common import df_to_markdown, get_device, load_config, run_label
from data import DATASET_INFO
from models import ARCH_CHOICES, build_model
from pooling import POOL_CHOICES, clear_tips_cache, method_label, set_tips_collection
from train import tips_regularizers


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def count_flops(model, x):
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            model(x)
        return fc.get_total_flops()
    except Exception:
        return None


def time_it(fn, device, warmup, iters):
    for _ in range(warmup):
        fn()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(device)
    return (time.perf_counter() - t0) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cifar10", choices=list(DATASET_INFO))
    ap.add_argument("--arch", default="resnet18", choices=ARCH_CHOICES)
    ap.add_argument("--pools", default="maxpool,blurpool,aps,tips")
    ap.add_argument("--lpf", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", nargs="*", default=[], help="run dirs to read real epoch times from")
    ap.add_argument("--out_dir", default="./results")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    info = DATASET_INFO[args.dataset]
    s = info["size"]

    rows = []
    for pool in [p.strip() for p in args.pools.split(",") if p.strip()]:
        assert pool in POOL_CHOICES, pool
        model = build_model(args.arch, pool, info["num_classes"], num_down=info["num_down"],
                            lpf=args.lpf).to(device)
        params = sum(p.numel() for p in model.parameters())
        model.eval()
        flops = count_flops(model, torch.randn(1, 3, s, s, device=device))

        x = torch.randn(args.batch_size, 3, s, s, device=device)
        y = torch.randint(0, info["num_classes"], (args.batch_size,), device=device)
        with torch.no_grad():
            t_inf = time_it(lambda: model(x), device, args.warmup, args.iters)

        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        set_tips_collection(model, tau=True, undo=True)

        def step():
            out = model(x)
            loss = F.cross_entropy(out, y)
            undo, fm = tips_regularizers(model)
            if undo is not None:
                loss = loss + undo
            if fm is not None:
                loss = loss + fm
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            clear_tips_cache(model)

        t_train = time_it(step, device, args.warmup, args.iters)
        rows.append(dict(method=method_label(pool, args.lpf), params_M=params / 1e6,
                         GFLOPs_per_img=(flops / 1e9) if flops else None,
                         infer_ms_per_batch=1000 * t_inf, imgs_per_s=args.batch_size / t_inf,
                         train_ms_per_step=1000 * t_train))
        print(rows[-1])
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    base = df.iloc[0]
    df["params_vs_first_%"] = 100 * (df["params_M"] / base["params_M"] - 1)
    df["infer_overhead_%"] = 100 * (df["infer_ms_per_batch"] / base["infer_ms_per_batch"] - 1)
    df["train_overhead_%"] = 100 * (df["train_ms_per_step"] / base["train_ms_per_step"] - 1)

    # real epoch times from training logs, if given
    run_dirs = [r for pat in args.runs for r in glob.glob(pat)]
    epoch_times = {}
    for r in run_dirs:
        log = os.path.join(r, "log.csv")
        if os.path.exists(log) and os.path.exists(os.path.join(r, "config.json")):
            with open(log) as f:
                t = [float(row["epoch_time_s"]) for row in csv.DictReader(f)]
            if t:
                epoch_times.setdefault(run_label(load_config(r)), []).extend(t)
    if epoch_times:
        df["mean_epoch_time_s"] = df["method"].map(lambda m: (sum(epoch_times[m]) / len(epoch_times[m]))
                                                   if m in epoch_times else None)

    df.to_csv(os.path.join(args.out_dir, "overhead.csv"), index=False)
    md = f"# Computational overhead ({args.arch}, {args.dataset}, batch {args.batch_size}, {device})\n\n"
    md += df_to_markdown(df)
    with open(os.path.join(args.out_dir, "overhead.md"), "w") as f:
        f.write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
