import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results_final/summary"
ROB = "results_final/robustness/robustness.csv"
os.makedirs(OUT, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10.5,
    "axes.titlesize": 12, "axes.titleweight": "bold", "legend.frameon": False,
})
W = 0.36

def labels_on(ax, bars, fmt="{:.1f}"):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, fmt.format(b.get_height()),
                ha="center", va="bottom", fontsize=9, color=INK)

# ---------------------------------------------------------- 1. ours vs paper, all circular, 6 methods
names = ["MaxPool", "BlurPool\n(LPF-5)", "APS", "TIPS", "APS\n+ LPF-5", "TIPS\n+ LPF-5"]
paper = [87.43, 91.04, 92.89, 98.38, 93.25, 98.65]
ours = [85.34, 90.10, 91.80, 88.21, 90.64, 88.80]
fig, ax = plt.subplots(figsize=(9, 4.6))
xs = range(len(names))
b1 = ax.bar([i - W / 2 - 0.01 for i in xs], paper, W, color=MUTED, label="Paper (Table 2)")
b2 = ax.bar([i + W / 2 + 0.01 for i in xs], ours, W, color=BLUE, label="Ours (circular padding)")
labels_on(ax, b1); labels_on(ax, b2)
ax.set_xticks(list(xs)); ax.set_xticklabels(names)
ax.set_ylim(75, 102); ax.set_ylabel("Standard-shift consistency (%)"); ax.grid(axis="x", visible=False)
ax.set_title("Standard-shift consistency: paper vs ours (CIFAR-10, ResNet-18)")
ax.legend(loc="upper left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ours_vs_paper.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------- 2. loss ablation 2x2
cfgs = ["Both losses", "No L_undo\n(L_FM only)", "No L_FM\n(L_undo only)", "Neither"]
std = [85.91, 85.28, 87.65, 88.08]; circ = [90.43, 89.19, 91.74, 91.80]
tau = [0.519, 0.591, 0.500, 0.502]
fig, ax = plt.subplots(figsize=(8.5, 4.9))
xs = range(len(cfgs))
b1 = ax.bar([i - W / 2 - 0.01 for i in xs], std, W, color=BLUE, label="Standard-shift consistency")
b2 = ax.bar([i + W / 2 + 0.01 for i in xs], circ, W, color=ORANGE, label="Circular-shift consistency")
labels_on(ax, b1); labels_on(ax, b2)
ax.set_xticks(list(xs)); ax.set_xticklabels([f"{c}\n‖τ‖₂ = {t:.3f}" for c, t in zip(cfgs, tau)])
ax.set_ylim(80, 95); ax.set_ylabel("Consistency (%)"); ax.grid(axis="x", visible=False)
ax.set_title("Loss ablation (TIPS, no weight decay / clipping on τ): removing L_FM helps")
ax.legend(loc="upper left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ablation.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------- 3. measured ||tau|| vs consistency, 6 runs
pts = [("no L_FM", 0.500, 87.65, 91.74), ("paper design", 0.501, 88.21, 92.26),
       ("neither loss", 0.502, 88.08, 91.80), ("both losses", 0.519, 85.91, 90.43),
       ("no L_undo", 0.591, 85.28, 89.19), ("v3 polyphase", 0.724, 79.24, 83.52)]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.scatter([p[1] for p in pts], [p[2] for p in pts], s=70, color=BLUE, marker="o", zorder=3,
           edgecolor=SURF, linewidth=1.5, label="Standard-shift consistency")
ax.scatter([p[1] for p in pts], [p[3] for p in pts], s=70, color=ORANGE, marker="s", zorder=3,
           edgecolor=SURF, linewidth=1.5, label="Circular-shift consistency")
ax.annotate("paper design, no L_FM, neither loss\n(three runs, ‖τ‖₂ ≈ 0.50)", (0.502, 87.9), xytext=(0.53, 86.6),
            fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
for lab, t, sc, c in pts[3:]:
    ax.annotate(lab, (t, sc), xytext=(-8 if lab == "v3 polyphase" else 8, -4), textcoords="offset points",
                fontsize=9, color=INK2, ha="right" if lab == "v3 polyphase" else "left")
ax.axhline(91.80, color=BLUE, linestyle="--", linewidth=1)
ax.text(0.735, 92.1, "APS standard 91.80", color=INK2, fontsize=9, ha="right")
ax.axhline(97.15, color=ORANGE, linestyle="--", linewidth=1)
ax.text(0.735, 97.45, "APS circular 97.15", color=INK2, fontsize=9, ha="right")
ax.set_xlabel("Measured ‖τ‖₂ on the test set   (0.5 = uniform mix  →  1.0 = picks one component)")
ax.set_ylabel("Consistency (%)")
ax.set_title("Six TIPS versions: the more selective τ is, the less shift-consistent TIPS is")
ax.set_xlim(0.48, 0.74); ax.set_ylim(77, 99.5)
ax.legend(loc="lower left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_tau_vs_consistency.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------- 4. robustness: FGSM curve + patch bars
rows = list(csv.DictReader(open(ROB)))
meth = list(dict.fromkeys(r["method"] for r in rows))
short = {m: m.replace(" (circular)", "").replace(" paper design", "") for m in meth}
style = dict(zip(meth, [(MUTED, "o"), (AQUA, "^"), (BLUE, "s"), (ORANGE, "D")]))
get = lambda m, t: float(next(r for r in rows if r["method"] == m and r["test"] == t)["accuracy"])
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
ax = axes[0]
eps = [0, 1, 2, 4, 8]
for m in meth:
    col, mk = style[m]
    ys = [get(m, "clean")] + [get(m, f"FGSM eps={e}/255") for e in eps[1:]]
    ax.plot(eps, ys, color=col, marker=mk, markersize=7, linewidth=2, label=short[m])
ax.set_xlabel("FGSM perturbation ε (×1/255)"); ax.set_ylabel("Accuracy (%)")
ax.set_title("Adversarial robustness (FGSM)"); ax.set_xticks(eps); ax.legend(fontsize=9)
ax = axes[1]
sizes = [4, 8, 12]; bw = 0.2
for k, m in enumerate(meth):
    col, _ = style[m]
    ys = [get(m, f"patch {s}x{s}") for s in sizes]
    ax.bar([i + (k - 1.5) * (bw + 0.01) for i in range(3)], ys, bw, color=col, label=short[m])
ax.set_xticks(range(3)); ax.set_xticklabels([f"{s}×{s} px" for s in sizes])
ax.set_ylim(70, 95); ax.set_ylabel("Accuracy (%)"); ax.set_xlabel("Size of randomly erased square patch")
ax.set_title("Patch erasing"); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_robustness.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------- 5. Tiny-ImageNet
mets = ["Accuracy", "Std consistency", "Circ consistency"]
tiny = {"MaxPool": [42.38, 37.32, 42.44], "APS": [41.05, 42.80, 66.34], "TIPS": [44.60, 40.97, 50.26]}
cols = {"MaxPool": MUTED, "APS": BLUE, "TIPS": ORANGE}
fig, ax = plt.subplots(figsize=(8.5, 4.4)); bw = 0.26
for k, (m, ys) in enumerate(tiny.items()):
    bars = ax.bar([i + (k - 1) * (bw + 0.01) for i in range(3)], ys, bw, color=cols[m], label=m)
    labels_on(ax, bars)
ax.set_xticks(range(3)); ax.set_xticklabels(mets); ax.set_ylim(0, 75); ax.set_ylabel("%")
ax.grid(axis="x", visible=False); ax.legend(loc="upper left", fontsize=9.5)
ax.set_title("Tiny-ImageNet (ResNet-18, 50 epochs, circular padding)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_tiny.png", dpi=200); plt.close(fig)
print(sorted(os.listdir(OUT)))
