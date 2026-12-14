"""
Live demo: shift an image and see what every trained model predicts.

Shows the original image, the shifted image, and for each model (MaxPool, BlurPool,
APS, TIPS) the prediction on both. Green = prediction unchanged by the shift,
red = the shift changed the prediction.

Usage (run from the project folder, venv active):
    python demo.py                              # interactive window, CIFAR-10 test images
    python demo.py --index 1234 --dx 3 --dy 3   # start at a given test image and shift
    python demo.py --image my_photo.jpg         # your own image (resized to 32 x 32)
    python demo.py --find                       # list test images where TIPS flips and APS does not
    python demo.py --save demo.png              # no window: save one figure and exit
    python demo.py --random 6                   # 6 random test images, each with a random shift

In the window: drag the dx / dy sliders, switch standard / circular shift,
"Next image" picks a random test image, "Find a flip" jumps to the next image
whose prediction changes for at least one model.
"""
import argparse
import os
import random
import sys

import matplotlib
import numpy as np
import torch

from common import get_device, load_run
from shifts import shift

# Models shown in the demo (all CIFAR-10, ResNet-18, circular padding, seed 0).
DEFAULT_RUNS = [
    ("MaxPool", "runs/cifar10_resnet18_maxpool_circularpad_s0"),
    ("BlurPool", "runs/cifar10_resnet18_blurpool_lpf5_circularpad_s0"),
    ("APS", "runs/cifar10_resnet18_aps_circularpad_s0"),
    ("TIPS", "old_runs/tips_circular_quadrant_s0"),
]
GREEN, RED, GREY = "#1a7f37", "#c62828", "#555555"


# ------------------------------------------------------------------ models and data
def load_models(runs, ckpt, device):
    models = []
    for name, run_dir in runs:
        if not os.path.isdir(run_dir):
            print(f"  skipping {name}: {run_dir} not found")
            continue
        model, cfg = load_run(run_dir, ckpt=ckpt, device=device)
        models.append((name, model))
        print(f"  loaded {name:9s} from {run_dir}")
    if not models:
        sys.exit("No models found. Run this from the project folder.")
    return models, cfg


def load_test_set(data_dir):
    from data import get_dataset
    ds, classes = get_dataset("cifar10", data_dir, train=False)
    return ds, classes


def load_own_image(path, mean, std):
    from PIL import Image
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    img = img.resize((32, 32), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    m = torch.tensor(mean).view(3, 1, 1)
    sd = torch.tensor(std).view(3, 1, 1)
    return (x - m) / sd


def to_display(x, mean, std):
    m = torch.tensor(mean).view(3, 1, 1)
    sd = torch.tensor(std).view(3, 1, 1)
    return (x.cpu() * sd + m).clamp(0, 1).permute(1, 2, 0).numpy()


@torch.no_grad()
def predict_pair(models, x, dx, dy, mode, device):
    """x: (3,H,W) normalised. Returns shifted image and per-model results."""
    xs = shift(x.unsqueeze(0), dy, dx, mode)[0]           # dy rows down, dx columns right
    batch = torch.stack([x, xs]).to(device)
    results = []
    for name, model in models:
        p = torch.softmax(model(batch).float(), dim=1).cpu()
        conf, pred = p.max(dim=1)
        results.append(dict(name=name, pred0=int(pred[0]), conf0=float(conf[0]),
                            pred1=int(pred[1]), conf1=float(conf[1])))
    return xs, results


@torch.no_grad()
def changed_mask(models, xb, dx, dy, mode, device):
    """For a batch: per-model boolean 'prediction changed by the shift' and predictions."""
    xb = xb.to(device)
    xs = shift(xb, dy, dx, mode)
    out = {}
    for name, model in models:
        p0 = model(xb).argmax(1)
        p1 = model(xs).argmax(1)
        out[name] = (p0.cpu(), p1.cpu())
    return out


def print_results(results, classes, label, dx, dy, mode):
    print(f"\nTrue class: {label}   shift dx={dx:+d}, dy={dy:+d} ({mode})")
    print(f"  {'Model':9s} {'Original':>22s}   {'Shifted':>22s}   Result")
    for r in results:
        a = f"{classes[r['pred0']]} {100 * r['conf0']:.0f}%"
        b = f"{classes[r['pred1']]} {100 * r['conf1']:.0f}%"
        status = "same" if r["pred0"] == r["pred1"] else "CHANGED"
        print(f"  {r['name']:9s} {a:>22s}   {b:>22s}   {status}")


# ------------------------------------------------------------------ drawing
def draw(fig, axes, x, xs, results, classes, title, dx, dy, mode, mean, std):
    ax_o, ax_s, ax_t = axes
    for a in axes:
        a.clear()
    ax_o.imshow(to_display(x, mean, std), interpolation="nearest")
    ax_o.set_title("Original", fontsize=12)
    ax_s.imshow(to_display(xs, mean, std), interpolation="nearest")
    ax_s.set_title(f"Shifted dx={dx:+d}, dy={dy:+d} ({mode})", fontsize=12)
    for a in (ax_o, ax_s):
        a.set_xticks([]); a.set_yticks([])
    ax_t.axis("off")
    ax_t.set_xlim(0, 1); ax_t.set_ylim(0, 1)
    ax_t.text(0.0, 0.97, title, fontsize=13, fontweight="bold", va="top")
    ax_t.text(0.00, 0.84, "Model", fontsize=11, color=GREY, fontweight="bold")
    ax_t.text(0.24, 0.84, "Original", fontsize=11, color=GREY, fontweight="bold")
    ax_t.text(0.58, 0.84, "Shifted", fontsize=11, color=GREY, fontweight="bold")
    y = 0.70
    for r in results:
        same = r["pred0"] == r["pred1"]
        col = GREEN if same else RED
        ax_t.text(0.00, y, r["name"], fontsize=12, fontweight="bold")
        ax_t.text(0.24, y, f"{classes[r['pred0']]} ({100 * r['conf0']:.0f}%)", fontsize=12)
        ax_t.text(0.58, y, f"{classes[r['pred1']]} ({100 * r['conf1']:.0f}%)", fontsize=12, color=col)
        ax_t.text(0.24, y - 0.075, "unchanged" if same else "changed by the shift", fontsize=10, color=col)
        y -= 0.18
    fig.canvas.draw_idle()


# ------------------------------------------------------------------ modes
def random_test(models, ds, classes, n, max_shift, mode, device, mean, std, out, seed=None):
    """Pick n random test images, shift each by a random amount, compare all models."""
    import matplotlib.pyplot as plt
    rng = random.Random(seed)
    idxs = rng.sample(range(len(ds)), n)
    names = [name for name, _ in models]
    changed = {name: 0 for name in names}
    fig, axes = plt.subplots(n, 3, figsize=(13, 2.6 * n), gridspec_kw=dict(width_ratios=[1, 1, 2.6]))
    if n == 1:
        axes = [axes]
    for row, idx in zip(axes, idxs):
        dx = dy = 0
        while dx == 0 and dy == 0:
            dx, dy = rng.randint(-max_shift, max_shift), rng.randint(-max_shift, max_shift)
        x, y = ds[idx]
        xs, results = predict_pair(models, x, dx, dy, mode, device)
        print_results(results, classes, f"{classes[y]} (test image {idx})", dx, dy, mode)
        for r in results:
            changed[r["name"]] += r["pred0"] != r["pred1"]
        row[0].imshow(to_display(x, mean, std), interpolation="nearest")
        row[0].set_title(f"#{idx}: {classes[y]}", fontsize=11)
        row[1].imshow(to_display(xs, mean, std), interpolation="nearest")
        row[1].set_title(f"shifted dx={dx:+d}, dy={dy:+d}", fontsize=11)
        for a in row[:2]:
            a.set_xticks([]); a.set_yticks([])
        t = row[2]
        t.axis("off"); t.set_xlim(0, 1); t.set_ylim(0, 1)
        for k, r in enumerate(results):
            yy = 0.85 - k * 0.24
            same = r["pred0"] == r["pred1"]
            col = GREEN if same else RED
            t.text(0.0, yy, r["name"], fontsize=11, fontweight="bold", va="center")
            t.text(0.22, yy, f"{classes[r['pred0']]} ({100 * r['conf0']:.0f}%)", fontsize=11, va="center")
            t.text(0.52, yy, "->", fontsize=11, color=GREY, va="center")
            t.text(0.60, yy, f"{classes[r['pred1']]} ({100 * r['conf1']:.0f}%)", fontsize=11, color=col, va="center")
            t.text(0.90, yy, "same" if same else "CHANGED", fontsize=10, color=col, va="center", fontweight="bold")
    fig.suptitle(f"{n} random CIFAR-10 test images, random {mode} shifts of up to {max_shift} px", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nPredictions changed by the shift (out of {n} images):")
    for name in names:
        print(f"  {name:9s} {changed[name]}")
    print(f"\nSaved {out}")


def find_flips(models, ds, classes, dx, dy, mode, device, limit=20):
    from torch.utils.data import DataLoader
    names = [n for n, _ in models]
    if "TIPS" not in names or "APS" not in names:
        sys.exit("--find needs both APS and TIPS models")
    print(f"\nTest images where the shift (dx={dx:+d}, dy={dy:+d}, {mode}) changes TIPS but not APS,")
    print("and both models are correct on the original image:\n")
    found, start = 0, 0
    for xb, yb in DataLoader(ds, batch_size=500, shuffle=False):
        res = changed_mask(models, xb, dx, dy, mode, device)
        t0, t1 = res["TIPS"]
        a0, a1 = res["APS"]
        hit = (t0 == yb) & (a0 == yb) & (t1 != t0) & (a1 == a0)
        for i in torch.nonzero(hit).flatten().tolist():
            idx = start + i
            print(f"  index {idx:5d}: {classes[int(yb[i])]:10s}  TIPS -> {classes[int(t1[i])]}")
            found += 1
            if found >= limit:
                print(f"\nTry one in the demo:  python demo.py --index {idx} --dx {dx} --dy {dy} --mode {mode}")
                return
        start += len(yb)
    print(f"\n{found} found.")


def main():
    ap = argparse.ArgumentParser(description="Shift an image and compare model predictions.")
    ap.add_argument("--image", help="your own image file (default: CIFAR-10 test images)")
    ap.add_argument("--index", type=int, default=None, help="CIFAR-10 test image index")
    ap.add_argument("--dx", type=int, default=3, help="shift right (+) / left (-) in pixels")
    ap.add_argument("--dy", type=int, default=3, help="shift down (+) / up (-) in pixels")
    ap.add_argument("--mode", choices=["standard", "circular"], default="standard")
    ap.add_argument("--find", action="store_true", help="list test images where TIPS flips but APS does not")
    ap.add_argument("--random", type=int, default=0, metavar="N",
                    help="test N random test images, each with a random shift, and save a figure")
    ap.add_argument("--max_shift", type=int, default=4, help="largest random shift for --random (pixels)")
    ap.add_argument("--seed", type=int, default=None, help="fix the random choice for --random")
    ap.add_argument("--save", help="save the figure to this file instead of opening a window")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--data_dir", default="./data")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.save or args.random:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, RadioButtons, Slider

    device = get_device(args.device)
    print(f"Loading models on {device} ...")
    models, cfg = load_models(DEFAULT_RUNS, args.ckpt, device)
    mean, std, classes = cfg["mean"], cfg["std"], cfg["class_names"]

    ds = None
    if args.image is None or args.find or args.random:
        ds, _ = load_test_set(args.data_dir)

    if args.find:
        find_flips(models, ds, classes, args.dx, args.dy, args.mode, device)
        return
    if args.random:
        random_test(models, ds, classes, args.random, args.max_shift, args.mode, device, mean, std,
                    args.save or "demo_random.png", args.seed)
        return

    state = dict(dx=args.dx, dy=args.dy, mode=args.mode)
    if args.image:
        if not os.path.isfile(args.image):
            sys.exit(f"\nImage not found: {args.image}\nGive the path of a real image, e.g.  "
                     "python demo.py --image /mnt/c/Users/<you>/Pictures/car.jpg")
        x = load_own_image(args.image, mean, std)
        state.update(x=x, title=f"Your image: {os.path.basename(args.image)}", label="unknown")
    else:
        idx = args.index if args.index is not None else random.randrange(len(ds))
        x, y = ds[idx]
        state.update(x=x, idx=idx, title=f"Test image {idx}, true class: {classes[y]}", label=classes[y])

    fig = plt.figure(figsize=(13, 6.2))
    fig.canvas.manager.set_window_title("Shift-invariance demo") if hasattr(fig.canvas, "manager") and fig.canvas.manager else None
    ax_o = fig.add_axes([0.03, 0.30, 0.26, 0.60])
    ax_s = fig.add_axes([0.31, 0.30, 0.26, 0.60])
    ax_t = fig.add_axes([0.61, 0.20, 0.38, 0.72])
    axes = (ax_o, ax_s, ax_t)

    def update(*_):
        xs, results = predict_pair(models, state["x"], state["dx"], state["dy"], state["mode"], device)
        draw(fig, axes, state["x"], xs, results, classes, state["title"],
             state["dx"], state["dy"], state["mode"], mean, std)
        print_results(results, classes, state["label"], state["dx"], state["dy"], state["mode"])

    if args.save:
        update()
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"\nSaved {args.save}")
        return

    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "template"):
        out = "demo.png"
        update()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"\nNo display window available here, so the figure was saved to {out}.")
        print("For the interactive window in WSL install Tk once:  sudo apt install python3-tk")
        return

    # ---- interactive controls
    s_dx = Slider(fig.add_axes([0.08, 0.14, 0.45, 0.035]), "dx", -8, 8, valinit=state["dx"], valstep=1)
    s_dy = Slider(fig.add_axes([0.08, 0.08, 0.45, 0.035]), "dy", -8, 8, valinit=state["dy"], valstep=1)
    radio = RadioButtons(fig.add_axes([0.61, 0.03, 0.12, 0.12]), ("standard", "circular"),
                         active=0 if state["mode"] == "standard" else 1)
    widgets = [s_dx, s_dy, radio]

    def on_dx(v): state["dx"] = int(v); update()
    def on_dy(v): state["dy"] = int(v); update()
    def on_mode(label): state["mode"] = label; update()
    s_dx.on_changed(on_dx); s_dy.on_changed(on_dy); radio.on_clicked(on_mode)

    if ds is not None:
        def set_index(i):
            x, y = ds[i]
            state.update(x=x, idx=i, title=f"Test image {i}, true class: {classes[y]}", label=classes[y])
            update()

        def next_image(_):
            set_index(random.randrange(len(ds)))

        def find_flip(_):
            # scan forward from the current image for one whose prediction changes for some model
            i = (state["idx"] + 1) % len(ds)
            for _ in range(len(ds)):
                xb = torch.stack([ds[j % len(ds)][0] for j in range(i, i + 64)])
                res = changed_mask(models, xb, state["dx"], state["dy"], state["mode"], device)
                flips = torch.zeros(len(xb), dtype=torch.bool)
                for p0, p1 in res.values():
                    flips |= p0 != p1
                hits = torch.nonzero(flips).flatten().tolist()
                if hits:
                    set_index((i + hits[0]) % len(ds))
                    return
                i = (i + 64) % len(ds)

        b_next = Button(fig.add_axes([0.76, 0.06, 0.10, 0.06]), "Next image")
        b_find = Button(fig.add_axes([0.88, 0.06, 0.10, 0.06]), "Find a flip")
        b_next.on_clicked(next_image)
        b_find.on_clicked(find_flip)
        widgets += [b_next, b_find]

    update()
    plt.show()


if __name__ == "__main__":
    main()
