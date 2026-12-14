import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

UP = "."
OUT = "results_final/summary"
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

def fm_curve(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return [int(r["epoch"]) for r in rows], [float(r["fm"]) for r in rows]

# ------------------------------------------------------------ 1. tau during training
runs = [
    ("TIPS paper design", f"{UP}/old_runs/tips_circular_quadrant_s0/log.csv", BLUE, "o"),
    ("No weight decay / clipping", f"{UP}/runs/tips_paper_noclip_nowd_circ_s0/log.csv", ORANGE, "s"),
    ("No wd / clipping, no L_undo", f"{UP}/runs/tips_paper_noclip_nowd_noundo_circ_s0/log.csv", AQUA, "^"),
    ("v3 polyphase descriptors", f"{UP}/runs/cifar10_resnet18_tips_circularpad_s0/log.csv", YELLOW, "D"),
]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for name, path, col, mk in runs:
    ep, fm = fm_curve(path)
    ax.plot(ep, fm, color=col, linewidth=2, marker=mk, markevery=10, markersize=6, label=name)
    ax.annotate(f"{fm[-1]:.3f}", (ep[-1], fm[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9.5, color=INK2)
ax.axhline(0.5, color=MUTED, linestyle="--", linewidth=1)
ax.text(2, 0.503, "uniform τ (= average pooling)", color=INK2, fontsize=9, va="bottom")
ax.axvline(41, color=MUTED, linestyle=":", linewidth=1.2)
ax.text(42, 0.30, "L_undo switches on\n(epoch 41)", color=INK2, fontsize=9)
ax.set_xlabel("Epoch")
ax.set_ylabel("L_FM = 1 − ‖τ‖₂   (lower = more selective τ)")
ax.set_title("How the mixing weights τ behave during training (circular padding)")
ax.set_xlim(0, 108)
ax.legend(loc="lower left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_tau_training.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------ 2. selectivity vs consistency
pts = [  # label, final FM, std cons, circ cons
    ("paper design", 0.499, 88.21, 92.26),
    ("no wd/clip", 0.481, 85.91, 90.43),
    ("no wd/clip/undo", 0.409, 85.28, 89.19),
    ("v3 polyphase", 0.276, 79.24, 83.52),
]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
x = [1 - p[1] for p in pts]          # ||tau||_2 : 0.5 uniform, 1 one-hot
ax.plot(x, [p[2] for p in pts], color=BLUE, linewidth=2, marker="o", markersize=8, label="Standard-shift consistency")
ax.plot(x, [p[3] for p in pts], color=ORANGE, linewidth=2, marker="s", markersize=8, label="Circular-shift consistency")
for (lab, fm, s, c) in pts:
    ax.annotate(lab, (1 - fm, s), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9, color=INK2)
ax.axhline(91.80, color=BLUE, linestyle="--", linewidth=1)
ax.text(0.722, 92.05, "APS standard 91.80", color=INK2, fontsize=9, ha="right")
ax.axhline(97.15, color=ORANGE, linestyle="--", linewidth=1)
ax.text(0.722, 97.4, "APS circular 97.15", color=INK2, fontsize=9, ha="right")
ax.set_xlabel("‖τ‖₂ at end of training   (0.5 = uniform mix  →  1.0 = picks one component)")
ax.set_ylabel("Consistency (%)")
ax.set_title("The more selective TIPS's soft mixing gets, the less shift-consistent it is")
ax.set_ylim(76, 99.5); ax.set_xlim(0.48, 0.74)
ax.legend(loc="lower left", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_selectivity_vs_consistency.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------ 3. padding study
fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
methods = ["APS", "TIPS (paper design)"]
data = {"Standard-shift consistency": ([88.54, 86.34], [91.80, 88.21]),
        "Circular-shift consistency": ([90.14, 88.49], [97.15, 92.26])}
w = 0.36
for ax, (title, (zero, circ)) in zip(axes, data.items()):
    xs = range(len(methods))
    b1 = ax.bar([i - w / 2 - 0.01 for i in xs], zero, w, color=BLUE, label="Zero padding")
    b2 = ax.bar([i + w / 2 + 0.01 for i in xs], circ, w, color=ORANGE, label="Circular padding")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}",
                    ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(list(xs)); ax.set_xticklabels(methods)
    ax.set_title(title); ax.set_ylim(80, 100); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Consistency (%)")
axes[0].legend(loc="upper left", fontsize=9.5)
fig.suptitle("Padding mode changes shift consistency (accuracy unchanged)", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_padding.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------ 4. ours vs paper
names = ["MaxPool", "BlurPool\n(LPF-5)", "APS", "TIPS"]
ours = [83.83, 89.80, 91.80, 88.21]
paper = [87.43, 91.04, 92.89, 98.38]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
xs = range(len(names))
b1 = ax.bar([i - w / 2 - 0.01 for i in xs], paper, w, color=MUTED, label="Paper (Table 2)")
b2 = ax.bar([i + w / 2 + 0.01 for i in xs], ours, w, color=BLUE, label="Ours (best setting per method)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3, f"{b.get_height():.1f}",
                ha="center", va="bottom", fontsize=9.5, color=INK)
ax.set_xticks(list(xs)); ax.set_xticklabels(names)
ax.set_ylim(75, 101); ax.set_ylabel("Standard-shift consistency (%)"); ax.grid(axis="x", visible=False)
ax.set_title("Standard-shift consistency: paper vs ours (CIFAR-10, ResNet-18)")
ax.legend(loc="upper left", fontsize=9.5)
fig.text(0.99, 0.015, "Ours: MaxPool / BlurPool zero padding; APS / TIPS circular padding (paper design)",
         ha="right", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/fig_ours_vs_paper.png", dpi=200); plt.close(fig)

# ------------------------------------------------------------ 5. MSB vs consistency
zero = [("MaxPool", 100.0, 83.83), ("BlurPool", 1.8, 89.80), ("APS", 46.5, 88.54), ("TIPS", 22.2, 86.34)]
circ = [("APS", 47.7, 91.80), ("TIPS paper", 23.2, 88.21), ("TIPS no wd/clip", 37.6, 85.91),
        ("TIPS no wd/clip/undo", 24.0, 85.28)]
fig, ax = plt.subplots(figsize=(8.5, 4.8))
ax.scatter([p[1] for p in zero], [p[2] for p in zero], s=70, color=BLUE, marker="o", label="Zero padding",
           edgecolor=SURF, linewidth=1.5, zorder=3)
ax.scatter([p[1] for p in circ], [p[2] for p in circ], s=70, color=ORANGE, marker="s", label="Circular padding",
           edgecolor=SURF, linewidth=1.5, zorder=3)
offs = {"MaxPool": (-8, 8), "BlurPool": (8, 4), "APS": (8, -12), "TIPS": (8, 4), "TIPS paper": (8, 4),
        "TIPS no wd/clip": (8, 4), "TIPS no wd/clip/undo": (8, -12)}
for lab, m, c in zero + circ:
    dx, dy = offs[lab]
    ax.annotate(lab, (m, c), xytext=(dx, dy), textcoords="offset points", fontsize=9, color=INK2,
                ha="right" if dx < 0 else "left")
ax.set_xlabel("Maximum-sampling bias, MSB (%)")
ax.set_ylabel("Standard-shift consistency (%)")
ax.set_title("MSB vs shift consistency: MaxPool and BlurPool fit the paper's trend, APS and TIPS do not")
ax.set_xlim(-5, 110); ax.set_ylim(82, 93.5)
ax.legend(loc="upper right", fontsize=9.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_msb_vs_consistency.png", dpi=200); plt.close(fig)
print("done", sorted(os.listdir(OUT)))
