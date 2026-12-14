"""
Train a ResNet with a chosen pooling operator.

Examples
--------
  # baseline
  python train.py --dataset cifar10 --arch resnet18 --pool maxpool --epochs 100
  # proposed
  python train.py --dataset cifar10 --arch resnet18 --pool tips    --epochs 100
  # anti-aliased variants (paper's "LPF-5" rows)
  python train.py --dataset cifar10 --pool blurpool --lpf 5
  python train.py --dataset cifar10 --pool tips     --lpf 5
  # quick smoke test (a few minutes)
  python train.py --dataset cifar10 --pool tips --epochs 2 --train_subset 2000 --test_subset 1000

TIPS objective (paper, Sec. 3):
  L = (1 - alpha) * L_task  +  alpha * 1[epoch >= eps * N] * L_undo  +  L_FM
  alpha = 0.35, eps = 0.4   (paper's values)
Baselines use plain cross-entropy with identical hyper-parameters.

Outputs (runs/<run_name>/):  config.json, log.csv, last.pt, best.pt, train_summary.json
Use --resume to continue an interrupted run (e.g. a Colab disconnect).
"""
import argparse
import csv
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from common import get_device, set_seed, torch_load
from data import DATASET_INFO, get_test_loader, get_train_loader
from models import ARCH_CHOICES, build_model
from pooling import POOL_CHOICES, clear_tips_cache, set_tips_collection, tips_layers


def parse_args():
    p = argparse.ArgumentParser(description="Train ResNet + pooling operator (TIPS replication)")
    p.add_argument("--dataset", default="cifar10", choices=list(DATASET_INFO))
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--arch", default="resnet18", choices=ARCH_CHOICES)
    p.add_argument("--pool", default="maxpool", choices=POOL_CHOICES)
    p.add_argument("--lpf", type=int, default=0, choices=[0, 3, 5], help="anti-aliasing blur before pooling")
    p.add_argument("--num_down", type=int, default=None, help="# of 2x down-samplings (default per dataset)")
    p.add_argument("--padding_mode", default="zeros", choices=["zeros", "circular"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--alpha", type=float, default=0.35, help="TIPS: weight of L_undo vs task loss")
    p.add_argument("--eps", type=float, default=0.4, help="TIPS: L_undo switched on after eps*epochs")
    p.add_argument("--no_undo", action="store_true", help="ablation: drop L_undo")
    p.add_argument("--no_fm", action="store_true", help="ablation: drop L_FM")
    p.add_argument("--tips_no_wd", action="store_true", help="no weight decay on TIPS tau-branch weights")
    p.add_argument("--no_hflip", action="store_true")
    p.add_argument("--amp", action="store_true", help="mixed precision (faster on GPU)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out_dir", default="./runs")
    p.add_argument("--run_name", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--train_subset", type=int, default=None, help="debug: use N training images")
    p.add_argument("--test_subset", type=int, default=None, help="debug: use N test images")
    return p.parse_args()


def default_run_name(a):
    name = f"{a.dataset}_{a.arch}_{a.pool}"
    if a.lpf:
        name += f"_lpf{a.lpf}"
    if a.padding_mode != "zeros":
        name += f"_{a.padding_mode}pad"
    if a.pool == "tips" and (a.no_undo or a.no_fm):
        name += "_noundo" if a.no_undo else ""
        name += "_nofm" if a.no_fm else ""
    return name + f"_s{a.seed}"


def tips_regularizers(model):
    """Return (L_undo or None, L_FM or None) averaged over all TIPS layers."""
    undo, fm = [], []
    for m in tips_layers(model):
        c = m.cache
        if "tau" in c:
            fm.append((1.0 - torch.linalg.vector_norm(c["tau"].float(), dim=-1)).mean())
        if "psi" in c:
            undo.append(F.mse_loss(c["psi"].float(), c["x_t"].float()))
    return (torch.stack(undo).mean() if undo else None,
            torch.stack(fm).mean() if fm else None)


@torch.no_grad()
def evaluate_clean(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


def make_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def main():
    a = parse_args()
    set_seed(a.seed)
    device = get_device(a.device)
    info = DATASET_INFO[a.dataset]
    a.num_down = a.num_down or info["num_down"]
    a.run_name = a.run_name or default_run_name(a)
    run_dir = os.path.join(a.out_dir, a.run_name)
    os.makedirs(run_dir, exist_ok=True)
    use_amp = a.amp and device.type == "cuda"
    is_tips = a.pool == "tips"

    train_loader, classes = get_train_loader(a.dataset, a.data_dir, a.batch_size, a.workers,
                                             hflip=not a.no_hflip, subset=a.train_subset, seed=a.seed)
    test_loader, _ = get_test_loader(a.dataset, a.data_dir, 256, a.workers, subset=a.test_subset)

    model = build_model(a.arch, a.pool, info["num_classes"], num_down=a.num_down,
                        lpf=a.lpf, padding_mode=a.padding_mode).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if a.tips_no_wd:
        tips_ids = {id(p) for m in tips_layers(model) for p in m.parameters()}
        params = [{"params": [p for p in model.parameters() if id(p) not in tips_ids]},
                  {"params": [p for p in model.parameters() if id(p) in tips_ids], "weight_decay": 0.0}]
    else:
        params = model.parameters()
    optimizer = torch.optim.SGD(params, lr=a.lr, momentum=a.momentum,
                                weight_decay=a.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    scaler = make_scaler(use_amp)

    cfg = dict(vars(a))
    cfg.update(num_classes=info["num_classes"], image_size=info["size"],
               mean=info["mean"], std=info["std"], class_names=classes, num_params=n_params)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    start_epoch, best_acc = 0, 0.0
    last_path = os.path.join(run_dir, "last.pt")
    log_path = os.path.join(run_dir, "log.csv")
    if a.resume and os.path.exists(last_path):
        ck = torch_load(last_path)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_epoch, best_acc = ck["epoch"] + 1, ck.get("best_acc", 0.0)
        print(f"Resumed from epoch {start_epoch}")
    elif os.path.exists(log_path):
        os.remove(log_path)

    print(f"Run: {a.run_name} | device={device} | params={n_params / 1e6:.2f}M | "
          f"train={len(train_loader.dataset)} test={len(test_loader.dataset)}")
    wake_up = int(math.ceil(a.eps * a.epochs))

    for epoch in range(start_epoch, a.epochs):
        model.train()
        use_undo = is_tips and not a.no_undo and epoch >= wake_up
        use_fm = is_tips and not a.no_fm
        set_tips_collection(model, tau=use_fm, undo=use_undo)

        sums = dict(loss=0.0, ce=0.0, undo=0.0, fm=0.0, correct=0, n=0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        bar = tqdm(train_loader, desc=f"ep {epoch + 1}/{a.epochs}", leave=False)
        for x, y in bar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                ce = F.cross_entropy(logits.float(), y)
                loss = ce
                undo = fm = None
                if is_tips:
                    undo, fm = tips_regularizers(model)
                    loss = (1 - a.alpha) * ce
                    if undo is not None:
                        loss = loss + a.alpha * undo
                    if fm is not None:
                        loss = loss + fm
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if a.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            clear_tips_cache(model)

            bs = y.numel()
            sums["loss"] += loss.item() * bs
            sums["ce"] += ce.item() * bs
            sums["undo"] += (undo.item() if undo is not None else 0.0) * bs
            sums["fm"] += (fm.item() if fm is not None else 0.0) * bs
            sums["correct"] += (logits.argmax(1) == y).sum().item()
            sums["n"] += bs
            bar.set_postfix(loss=f"{sums['loss'] / sums['n']:.3f}",
                            acc=f"{100 * sums['correct'] / sums['n']:.1f}")
        if device.type == "cuda":
            torch.cuda.synchronize()
        epoch_time = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        test_acc = evaluate_clean(model, test_loader, device)
        n = sums["n"]
        row = dict(epoch=epoch + 1, lr=round(lr, 6), train_loss=round(sums["loss"] / n, 4),
                   ce=round(sums["ce"] / n, 4), undo=round(sums["undo"] / n, 5),
                   fm=round(sums["fm"] / n, 5), train_acc=round(100 * sums["correct"] / n, 2),
                   test_acc=round(test_acc, 2), epoch_time_s=round(epoch_time, 2))
        new_file = not os.path.exists(log_path)
        with open(log_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(f"ep {epoch + 1:3d} | loss {row['train_loss']:.3f} (ce {row['ce']:.3f} undo {row['undo']:.4f} "
              f"fm {row['fm']:.4f}) | train {row['train_acc']:.2f}% | test {test_acc:.2f}% | "
              f"{epoch_time:.1f}s" + ("  [L_undo on]" if use_undo else ""))

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "test_acc": test_acc},
                       os.path.join(run_dir, "best.pt"))
        tmp = last_path + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_acc": best_acc, "test_acc": test_acc}, tmp)
        os.replace(tmp, last_path)

    # summary
    times, final_acc = [], None
    if os.path.exists(log_path):
        with open(log_path) as f:
            rows = list(csv.DictReader(f))
        times = [float(r["epoch_time_s"]) for r in rows]
        final_acc = float(rows[-1]["test_acc"]) if rows else None
    summary = dict(run=a.run_name, final_test_acc=final_acc, best_test_acc=best_acc,
                   mean_epoch_time_s=(sum(times) / len(times)) if times else None,
                   epochs=a.epochs, num_params=n_params)
    with open(os.path.join(run_dir, "train_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("Done:", summary)


if __name__ == "__main__":
    main()
