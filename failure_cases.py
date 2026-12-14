"""
Failure analysis: find test images where a small shift flips the BASELINE's
prediction but NOT the proposed model's (and the reverse, for honesty).

  python failure_cases.py --baseline runs/cifar10_resnet18_maxpool_s0 \
                          --proposed runs/cifar10_resnet18_tips_s0 --shift 3

Outputs (results/):
  failure_cases.png            images: original vs shifted with both models' predictions
  failure_cases_confidence.png P(true class) vs shift magnitude for those images
  failure_cases_reverse.png    cases where the PROPOSED model flips but the baseline does not
  failure_cases_summary.md     counts of each case over the whole test set
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm

from common import denormalize, get_device, load_run, predict, probs, run_label
from data import get_test_loader
from shifts import shift_batch


def show_cases(cases, cfg, names, base_lbl, prop_lbl, d, mode, path, title):
    n = len(cases)
    if n == 0:
        return False
    fig, axes = plt.subplots(n, 2, figsize=(6.4, 2.9 * n))
    if n == 1:
        axes = axes[None, :]
    for i, c in enumerate(cases):
        for j, (img, tag) in enumerate([(c["x"], "original"), (c["xs"], f"{mode} shift (+{d},+{d})")]):
            ax = axes[i, j]
            ax.imshow(denormalize(img, cfg["mean"], cfg["std"]), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            pb = names[c["pb0"] if j == 0 else c["pb1"]]
            pt = names[c["pt0"] if j == 0 else c["pt1"]]
            col_b = "green" if (c["pb0"] if j == 0 else c["pb1"]) == c["y"] else "red"
            col_t = "green" if (c["pt0"] if j == 0 else c["pt1"]) == c["y"] else "red"
            ax.set_title(tag, fontsize=9)
            ax.text(0.0, -0.08, f"{base_lbl}: {pb}", color=col_b, transform=ax.transAxes,
                    fontsize=8, va="top")
            ax.text(0.0, -0.20, f"{prop_lbl}: {pt}", color=col_t, transform=ax.transAxes,
                    fontsize=8, va="top")
        axes[i, 0].set_ylabel(f"GT: {names[c['y']]}", fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


@torch.no_grad()
def confidence_curves(cases, mb, mt, device, max_d, mode, names, base_lbl, prop_lbl, path):
    if not cases:
        return
    n = len(cases)
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    ds = list(range(max_d + 1))
    for k, c in enumerate(cases):
        x = c["x"][None].to(device)
        xs = torch.cat([shift_batch(x, d, d, mode) for d in ds])
        pb = probs(mb, xs)[:, c["y"]].cpu()
        pt = probs(mt, xs)[:, c["y"]].cpu()
        ax = axes[k // cols, k % cols]
        ax.plot(ds, pb, "o-", label=base_lbl)
        ax.plot(ds, pt, "s-", label=prop_lbl)
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"GT: {names[c['y']]}", fontsize=9)
        ax.set_xlabel("shift (px)")
        ax.set_ylabel("P(true class)")
        ax.grid(alpha=0.3)
    for k in range(n, rows * cols):
        axes[k // cols, k % cols].axis("off")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Confidence in the true class as the image is shifted ({mode})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--proposed", required=True)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--shift", type=int, default=3, help="shift by (+d, +d) pixels")
    ap.add_argument("--mode", default="standard", choices=["standard", "circular"])
    ap.add_argument("--num", type=int, default=8, help="examples to plot")
    ap.add_argument("--max_d", type=int, default=8, help="range for the confidence curves")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default="./results")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = get_device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    mb, cfg_b = load_run(args.baseline, args.ckpt, device)
    mt, cfg_t = load_run(args.proposed, args.ckpt, device)
    assert cfg_b["dataset"] == cfg_t["dataset"], "both runs must use the same dataset"
    names = cfg_b["class_names"]
    base_lbl, prop_lbl = run_label(cfg_b), run_label(cfg_t)
    loader, _ = get_test_loader(cfg_b["dataset"], cfg_b["data_dir"], args.batch_size, args.workers)
    d = args.shift

    counts = dict(total=0, both_correct_clean=0, base_flips_only=0, prop_flips_only=0, both_flip=0)
    helped, hurt = [], []
    for x, y in tqdm(loader):
        x, y = x.to(device), y.to(device)
        xs = shift_batch(x, d, d, args.mode)
        pb0, pb1 = predict(mb, x), predict(mb, xs)
        pt0, pt1 = predict(mt, x), predict(mt, xs)
        ok = (pb0 == y) & (pt0 == y)
        b_flip = ok & (pb1 != y)
        t_flip = ok & (pt1 != y)
        counts["total"] += y.numel()
        counts["both_correct_clean"] += ok.sum().item()
        counts["base_flips_only"] += (b_flip & ~t_flip).sum().item()
        counts["prop_flips_only"] += (t_flip & ~b_flip).sum().item()
        counts["both_flip"] += (b_flip & t_flip).sum().item()
        for mask, store in ((b_flip & ~t_flip, helped), (t_flip & ~b_flip, hurt)):
            for i in mask.nonzero().flatten().tolist():
                if len(store) < args.num:
                    store.append(dict(x=x[i].cpu(), xs=xs[i].cpu(), y=y[i].item(),
                                      pb0=pb0[i].item(), pb1=pb1[i].item(),
                                      pt0=pt0[i].item(), pt1=pt1[i].item()))

    show_cases(helped, cfg_b, names, base_lbl, prop_lbl, d, args.mode,
               os.path.join(args.out_dir, "failure_cases.png"),
               f"{base_lbl} flips after a {d}px shift, {prop_lbl} stays correct (green=correct, red=wrong)")
    confidence_curves(helped, mb, mt, device, args.max_d, args.mode, names, base_lbl, prop_lbl,
                      os.path.join(args.out_dir, "failure_cases_confidence.png"))
    show_cases(hurt, cfg_b, names, base_lbl, prop_lbl, d, args.mode,
               os.path.join(args.out_dir, "failure_cases_reverse.png"),
               f"Reverse: {prop_lbl} flips after a {d}px shift, {base_lbl} stays correct")

    c = counts
    md = (f"# Failure analysis ({args.mode} shift of (+{d},+{d}) px)\n\n"
          f"Test images: {c['total']}  |  correct for both models before shifting: {c['both_correct_clean']}\n\n"
          f"| Case (among images both models got right before the shift) | Count | % |\n|---|---|---|\n"
          f"| Only {base_lbl} becomes wrong | {c['base_flips_only']} | "
          f"{100 * c['base_flips_only'] / max(1, c['both_correct_clean']):.2f} |\n"
          f"| Only {prop_lbl} becomes wrong | {c['prop_flips_only']} | "
          f"{100 * c['prop_flips_only'] / max(1, c['both_correct_clean']):.2f} |\n"
          f"| Both become wrong | {c['both_flip']} | "
          f"{100 * c['both_flip'] / max(1, c['both_correct_clean']):.2f} |\n")
    with open(os.path.join(args.out_dir, "failure_cases_summary.md"), "w") as f:
        f.write(md)
    print(md)
    print(f"Figures saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
