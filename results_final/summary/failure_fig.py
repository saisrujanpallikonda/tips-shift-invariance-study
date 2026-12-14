import pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
TEST = "data/cifar-10-batches-py/test_batch"
OUT = "results_final/summary/failures_tips_vs_aps_clean.png"
d = pickle.load(open(TEST, "rb"), encoding="bytes")
X = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
# (test index, TIPS prediction after the shift); TIPS and APS are correct on every original,
# APS stays correct after the shift (read from results_final/failures_tips_vs_aps/failure_cases.png)
cases = [(9, "truck"), (18, "truck"), (22, "airplane"), (47, "airplane"),
         (78, "dog"), (112, "bird"), (140, "cat"), (143, "dog")]
MEAN = (np.array([0.4914, 0.4822, 0.4465]) * 255).astype(np.uint8)   # fill colour of a standard shift
def std_shift(img, d=3):
    out = np.roll(img, (d, d), axis=(0, 1)).copy()
    out[:d, :, :] = MEAN; out[:, :d, :] = MEAN
    return out
up = lambda a: np.asarray(Image.fromarray(a).resize((320, 320), Image.NEAREST))
GOOD, BAD, INK, INK2 = "#1a7f37", "#c62828", "#0b0b0b", "#52514e"

plt.rcParams.update({"font.size": 10, "figure.facecolor": "white"})
fig, axes = plt.subplots(4, 4, figsize=(7.2, 10.4))
for k, (idx, tips_wrong) in enumerate(cases):
    r, c0 = k // 2, (k % 2) * 2
    gt = names[d[b"labels"][idx]]
    for j, (img, tag) in enumerate([(X[idx], "original"), (std_shift(X[idx]), "shifted (+3, +3) px")]):
        ax = axes[r, c0 + j]
        ax.imshow(up(img), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color("#bfbfbf")
        ax.set_title(tag, fontsize=9.5, color=INK2, pad=4)
        if j == 0:
            tips, tips_ok = gt, True
        else:
            tips, tips_ok = tips_wrong, False
        ax.text(0.5, -0.06, f"TIPS: {tips} {'✓' if tips_ok else '✗'}", transform=ax.transAxes, ha="center",
                va="top", fontsize=9.5, color=GOOD if tips_ok else BAD, fontweight="bold")
        ax.text(0.5, -0.19, f"APS: {gt} ✓", transform=ax.transAxes, ha="center", va="top",
                fontsize=9.5, color=GOOD, fontweight="bold")
    # true-class label centred above the pair
    l, rr = axes[r, c0].get_position(), axes[r, c0 + 1].get_position()
fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.075, wspace=0.08, hspace=0.78)
for k, (idx, _) in enumerate(cases):
    r, c0 = k // 2, (k % 2) * 2
    p0, p1 = axes[r, c0].get_position(), axes[r, c0 + 1].get_position()
    fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.022, f"True class: {names[d[b'labels'][idx]]}",
             ha="center", va="bottom", fontsize=11, fontweight="bold", color=INK)
fig.savefig(OUT, dpi=300)
print("saved", Image.open(OUT).size)
