import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

OUT = "results_final/summary/"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, SURF = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb"
GOOD, BAD = "#1a7f37", "#c62828"
plt.rcParams.update({"figure.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 11})
PH = [BLUE, ORANGE, AQUA, YELLOW]
PHN = ["poly₀ (even row, even col)", "poly₁ (odd row, even col)", "poly₂ (even row, odd col)", "poly₃ (odd row, odd col)"]


def cell(ax, x, y, col, txt="", s=1.0, fs=10, tc="white", ec=SURF, lw=2):
    ax.add_patch(Rectangle((x, y), s, s, facecolor=col, edgecolor=ec, linewidth=lw))
    if txt != "":
        ax.text(x + s / 2, y + s / 2, txt, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold")


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=INK2, lw=1.6, **kw))


# ------------------------------------------------------------------ 1. polyphase decomposition
fig, ax = plt.subplots(figsize=(10, 4.3))
ax.set_xlim(0, 20); ax.set_ylim(-0.6, 7.6); ax.axis("off")
phase = lambda r, c: (r % 2) + 2 * (c % 2)
labels = [[f"{chr(97 + r)}{c + 1}" for c in range(4)] for r in range(4)]
for r in range(4):
    for c in range(4):
        cell(ax, 0.5 + c * 1.2, 5.6 - r * 1.2, PH[phase(r, c)], labels[r][c], s=1.15)
ax.text(2.9, 7.25, "Feature map X (4 × 4)", ha="center", fontsize=12, fontweight="bold", color=INK)
arrow(ax, (5.6, 4.0), (7.6, 4.0))
ax.text(6.6, 4.4, "split into\n4 components", ha="center", va="bottom", fontsize=9.5, color=INK2)
pos = [(8.2, 4.2), (11.4, 4.2), (8.2, 0.6), (11.4, 0.6)]
for k, (px, py) in enumerate(pos):
    rs = [0, 2] if k in (0, 2) else [1, 3]
    cs = [0, 2] if k in (0, 1) else [1, 3]
    for i, r in enumerate(rs):
        for j, c in enumerate(cs):
            cell(ax, px + j * 1.15, py + (1 - i) * 1.15, PH[k], labels[r][c], s=1.1)
    ax.text(px + 1.15, py - 0.35, PHN[k].split(" (")[0], ha="center", fontsize=10, color=INK, fontweight="bold")
ax.text(14.8, 6.3, "Downsampling by 2 keeps one\nof these 2 × 2 maps.", fontsize=10.5, color=INK, va="top")
ax.text(14.8, 4.85, "• MaxPool / strided conv:\n   a fixed grid → a 1-px shift\n   changes what is kept.", fontsize=10, color=INK2, va="top")
ax.text(14.8, 3.0, "• APS: keep the component\n   with the largest norm.", fontsize=10, color=INK2, va="top")
ax.text(14.8, 1.65, "• TIPS: keep a weighted mix\n   Σ τₖ · polyₖ  (τ learned).", fontsize=10, color=INK2, va="top")
fig.tight_layout(); fig.savefig(OUT + "diagram_polyphase.png", dpi=220); plt.close(fig)

# ------------------------------------------------------------------ 2. hard vs soft selection under a 1-px shift
x = [1, 5, 2, 8, 3, 7, 0, 6]
xs = [x[-1]] + x[:-1]                       # circular shift right by 1
even, odd = x[0::2], x[1::2]
even_s, odd_s = xs[0::2], xs[1::2]
roll = lambda v: [v[-1]] + v[:-1]
t0, t1 = 0.3, 0.7
soft = [round(t0 * e + t1 * o, 1) for e, o in zip(even, odd)]
soft_s = [round(t1 * e + t0 * o, 1) for e, o in zip(even_s, odd_s)]   # tau even follows the swap
fig, ax = plt.subplots(figsize=(11, 6.6))
ax.set_xlim(0, 22); ax.set_ylim(0, 13.2); ax.axis("off")

def strip(y, vals, cols, x0, title, s=0.9, fs=10):
    ax.text(x0 - 0.2, y + s / 2, title, ha="right", va="center", fontsize=10, color=INK)
    for i, (v, c) in enumerate(zip(vals, cols)):
        cell(ax, x0 + i * (s + 0.08), y, c, v, s=s, fs=fs)

alt = [BLUE if i % 2 == 0 else ORANGE for i in range(8)]
ax.text(11, 12.7, "Why hard selection (APS) survives a 1-pixel shift and soft mixing (TIPS) does not",
        ha="center", fontsize=12.5, fontweight="bold", color=INK)
strip(11.1, x, alt, 4.6, "input x")
strip(9.7, xs, [ORANGE] + alt[:-1], 4.6, "x shifted by 1 px")
ax.text(13.2, 11.55, "blue = even positions,  orange = odd positions", fontsize=9.5, color=INK2, va="center")
ax.text(13.2, 10.15, "after the shift, even and odd swap roles", fontsize=9.5, color=INK2, va="center")
# APS column
ax.add_patch(Rectangle((0.4, 0.4), 10.3, 8.5, facecolor="#eef4fc", edgecolor="none"))
ax.text(5.55, 8.4, "APS: keep one component", ha="center", fontsize=11.5, fontweight="bold", color=BLUE)
strip(6.9, odd, [ORANGE] * 4, 4.2, "original → odd", s=0.85)
strip(5.5, even_s, [ORANGE] * 4, 4.2, "shifted → even pos.", s=0.85)
ax.text(5.55, 4.3, f"[{', '.join(map(str, even_s))}] = [{', '.join(map(str, odd))}] moved by one step",
        ha="center", fontsize=10, color=INK)
ax.text(5.55, 3.2, "✓ output is a shifted copy", ha="center", fontsize=12, color=GOOD, fontweight="bold")
ax.text(5.55, 1.6, "The strongest component follows the content,\nso the same values come out, just moved.",
        ha="center", fontsize=9.5, color=INK2)
# TIPS column
ax.add_patch(Rectangle((11.3, 0.4), 10.3, 8.5, facecolor="#fdf0ea", edgecolor="none"))
ax.text(16.45, 8.4, "TIPS: mix both (τ = 0.3 / 0.7)", ha="center", fontsize=11.5, fontweight="bold", color=ORANGE)
mix = "#9a6fb0"
strip(6.9, soft, [mix] * 4, 15.1, "original mix", s=0.85, fs=9)
strip(5.5, soft_s, [mix] * 4, 15.1, "shifted mix", s=0.85, fs=9)
ax.text(16.45, 4.3, f"shifted copy would be [{', '.join(map(str, roll(soft)))}]", ha="center", fontsize=10, color=INK)
ax.text(16.45, 3.2, "✗ output changes", ha="center", fontsize=12, color=BAD, fontweight="bold")
ax.text(16.45, 1.6, "Even if τ swaps along with the components, the two\ncomponents moved by different amounts, so no soft\nmix equals a shifted copy. Only one-hot τ (= APS) does.",
        ha="center", fontsize=9.5, color=INK2)
fig.tight_layout(); fig.savefig(OUT + "diagram_hard_vs_soft.png", dpi=220); plt.close(fig)
print("odd", odd, "even_s", even_s, "soft", soft, "soft_s", soft_s, "roll", roll(soft))
