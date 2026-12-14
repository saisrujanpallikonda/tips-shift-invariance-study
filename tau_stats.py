"""
Measure TIPS's mixing weights tau on the test set (no training).
For every TIPS layer: mean ||tau||_2 (0.5 = uniform, 1.0 = one-hot) and mean max(tau)
(0.25 = uniform, 1.0 = one-hot). Works for runs trained without L_FM, whose logs have no tau.

  python tau_stats.py old_runs/tips_circular_quadrant_s0 runs/tips_paper_noclip_nowd_nofm_circ_s0
Writes <run>/tau.json, <out_dir>/tau_stats.csv, <out_dir>/tau_stats.md, <out_dir>/tau_hist.png
Uses the TIPS in pooling.py, so only pass runs trained with that design.
"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from common import get_device, load_run, run_label
from data import get_test_loader
from pooling import pad_to_even, tips_layers


@torch.no_grad()
def tau_for_run(run, device, batches, batch_size, workers):
    model, cfg = load_run(run, "last", device)
    layers = tips_layers(model)
    if not layers:
        raise SystemExit(f"{run} has no TIPS layers")
    store = {i: {"norm": [], "max": []} for i in range(len(layers))}
    def make_hook(i):
        def hook(mod, inp, out):
            tau, _ = mod.mixing_coefficients(pad_to_even(inp[0]))
            tau = tau.float()
            store[i]["norm"].append(torch.linalg.vector_norm(tau, dim=-1).flatten().cpu())
            store[i]["max"].append(tau.max(-1).values.flatten().cpu())
        return hook
    hooks = [m.register_forward_hook(make_hook(i)) for i, m in enumerate(layers)]
    loader, _ = get_test_loader(cfg["dataset"], cfg["data_dir"], batch_size, workers)
    for b, (x, _) in enumerate(loader):
        if b >= batches:
            break
        model(x.to(device))
    for h in hooks:
        h.remove()
    per_layer = []
    all_max = []
    for i in range(len(layers)):
        n = torch.cat(store[i]["norm"]).numpy(); m = torch.cat(store[i]["max"]).numpy()
        all_max.append(m)
        per_layer.append(dict(layer=i, tau_norm=float(n.mean()), tau_max=float(m.mean()),
                              frac_max_over_half=float((m > 0.5).mean())))
    all_max = np.concatenate(all_max)
    summary = dict(run=os.path.basename(os.path.normpath(run)), method=run_label(cfg),
                   tau_norm=float(np.mean([p["tau_norm"] for p in per_layer])),
                   tau_max=float(all_max.mean()), frac_max_over_half=float((all_max > 0.5).mean()),
                   layers=per_layer)
    with open(os.path.join(run, "tau.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary, all_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out_dir", default="./results_final/tau")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    device = get_device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    rows, hists = [], []
    for run in a.runs:
        s, m = tau_for_run(run, device, a.batches, a.batch_size, a.workers)
        print(f"{s['method']:32s}  ||tau||={s['tau_norm']:.3f}  max tau={s['tau_max']:.3f}  "
              f"share max>0.5={100 * s['frac_max_over_half']:.1f}%")
        rows.append({k: v for k, v in s.items() if k != "layers"}); hists.append((s["method"], m))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "tau_stats.csv"), index=False)
    with open(os.path.join(a.out_dir, "tau_stats.md"), "w") as f:
        f.write("| Method | mean ||tau||_2 | mean max tau | share of channels with max tau > 0.5 |\n|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['method']} | {r['tau_norm']:.3f} | {r['tau_max']:.3f} | {100 * r['frac_max_over_half']:.1f} % |\n")
    n = len(hists); cols = min(4, n); rws = (n + cols - 1) // cols
    fig, axes = plt.subplots(rws, cols, figsize=(3.6 * cols, 2.8 * rws), squeeze=False)
    for k, (name, m) in enumerate(hists):
        ax = axes[k // cols, k % cols]
        ax.hist(m, bins=np.linspace(0.25, 1.0, 31), color="#2a78d6")
        ax.axvline(0.25, color="gray", ls="--", lw=1)
        ax.set_title(name, fontsize=9); ax.set_xlabel("max tau per channel (0.25 = uniform)")
    for k in range(n, rws * cols):
        axes[k // cols, k % cols].axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(a.out_dir, "tau_hist.png"), dpi=200)
    print(f"saved {a.out_dir}/tau_stats.md, tau_stats.csv, tau_hist.png")


if __name__ == "__main__":
    main()
