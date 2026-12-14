"""
Robustness of trained models on the CIFAR-10 test set (no training) - small versions of
paper Fig. 10 (adversarial + patch attacks) and Table 7 (corruptions).

  FGSM (L-inf)  eps = 1, 2, 4, 8 /255           -> accuracy
  PGD-10 (L-inf) eps = 2/255, step eps/4          -> accuracy
  patch erasing  4, 8, 12 px squares (mean colour) -> accuracy and % predictions unchanged
  corruptions    gaussian noise 0.04 / 0.08, gaussian blur, low contrast, brightness -> accuracy
Attacks work in pixel space [0, 1]; images are re-normalised before the model.

  python robustness.py runs/A runs/B ...
Writes <out_dir>/robustness.csv and robustness.md
"""
import argparse, os
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from common import get_device, load_run, run_label
from data import get_test_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--batch_size", type=int, default=500)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default="./results_final/robustness")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    dev = get_device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for run in a.runs:
        model, cfg = load_run(run, "last", dev)
        model.eval()
        mean = torch.tensor(cfg["mean"], device=dev).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"], device=dev).view(1, 3, 1, 1)
        norm = lambda p: (p - mean) / std
        loader, _ = get_test_loader(cfg["dataset"], cfg["data_dir"], a.batch_size, a.workers)
        name = run_label(cfg)
        acc = {}; agree = {}; n = 0

        def add(key, pred, y, clean=None):
            acc[key] = acc.get(key, 0) + (pred == y).sum().item()
            if clean is not None:
                agree[key] = agree.get(key, 0) + (pred == clean).sum().item()

        def attack(pix, y, eps, steps, step):
            adv = pix.clone().detach()
            for _ in range(steps):
                adv.requires_grad_(True)
                loss = F.cross_entropy(model(norm(adv)), y)
                g, = torch.autograd.grad(loss, adv)
                adv = adv.detach() + step * g.sign()
                adv = torch.min(torch.max(adv, pix - eps), pix + eps).clamp(0, 1)
            return adv.detach()

        for b, (x, y) in enumerate(loader):
            x, y = x.to(dev), y.to(dev)
            pix = (x * std + mean).clamp(0, 1)
            g = torch.Generator(device="cpu").manual_seed(1000 + b)     # same noise / patches for every model
            with torch.no_grad():
                clean = model(x).argmax(1)
            add("clean", clean, y)
            for e in (1, 2, 4, 8):
                eps = e / 255
                adv = attack(pix, y, eps, 1, eps)
                with torch.no_grad():
                    add(f"FGSM eps={e}/255", model(norm(adv)).argmax(1), y)
            adv = attack(pix, y, 2 / 255, 10, 0.5 / 255)
            with torch.no_grad():
                add("PGD-10 eps=2/255", model(norm(adv)).argmax(1), y)
                H, W = x.shape[-2:]
                for s in (4, 8, 12):
                    xe = x.clone()
                    ii = torch.randint(0, H - s + 1, (len(y),), generator=g)
                    jj = torch.randint(0, W - s + 1, (len(y),), generator=g)
                    for k in range(len(y)):
                        xe[k, :, ii[k]:ii[k] + s, jj[k]:jj[k] + s] = 0     # 0 = dataset mean colour
                    add(f"patch {s}x{s}", model(xe).argmax(1), y, clean)
                for sig in (0.04, 0.08):
                    noise = torch.randn(pix.shape, generator=g).to(dev) * sig
                    add(f"noise sigma={sig}", model(norm((pix + noise).clamp(0, 1))).argmax(1), y)
                add("blur sigma=1", model(norm(TF.gaussian_blur(pix, [5, 5], [1.0, 1.0]))).argmax(1), y)
                add("contrast x0.5", model(norm((pix - 0.5) * 0.5 + 0.5)).argmax(1), y)
                add("brightness +0.2", model(norm((pix + 0.2).clamp(0, 1))).argmax(1), y)
            n += len(y)
        for k, v in acc.items():
            rows.append(dict(method=name, run=os.path.basename(os.path.normpath(run)), test=k,
                             accuracy=100 * v / n,
                             unchanged=(100 * agree[k] / n) if k in agree else None))
        print(f"done {name}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "robustness.csv"), index=False)
    tests = list(dict.fromkeys(df["test"]))
    methods = list(dict.fromkeys(df["method"]))
    lines = ["| Test | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for t in tests:
        cells = []
        for m in methods:
            r = df[(df.test == t) & (df.method == m)].iloc[0]
            cells.append(f"{r.accuracy:.2f}" + (f" ({r.unchanged:.1f} unch.)" if pd.notna(r.unchanged) else ""))
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    text = "Accuracy (%) on the CIFAR-10 test set; for patches also % of predictions unchanged vs clean.\n\n" + "\n".join(lines) + "\n"
    open(os.path.join(a.out_dir, "robustness.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
