# Does TIPS Really Make CNNs Shift-Invariant?

**A replication study of *Translation Invariant Polyphase Sampling* (TIPS, WACV 2025) on CIFAR-10 and Tiny-ImageNet.**
Computer Vision course project · Sai Srujan · November 2026

> Paper: S. Saha and T. Gokhale, "Improving Shift Invariance in Convolutional Neural Networks with Translation Invariant Polyphase Sampling", WACV 2025 ([arXiv 2404.07410](https://arxiv.org/abs/2404.07410)).
> Full write-up: **`TIPS_Replication_Report.pdf`** (33 pages; Word version alongside).

---

## At a glance

| 22 | 11 | 91.86 ± 0.16 % | 87.99 ± 0.20 % |
|:---:|:---:|:---:|:---:|
| models trained | paper claims tested | APS consistency (3 seeds) | TIPS consistency (3 seeds) |

- **Question:** is TIPS more shift-consistent than MaxPool, BlurPool and APS, as the paper reports?
- **Answer:** **not in our setup.** The baselines replicate, but APS beats TIPS in every version and every seed, on CIFAR-10 and Tiny-ImageNet — a gap about 20× the seed noise.
- **Why:** TIPS's mixing weights τ collapse to uniform (= average pooling); weight decay, clipping and the paper's own L_undo push τ there; and when τ *does* become selective, soft mixing loses consistency — only hard selection (APS) can follow a shift.
- **Also:** padding (never stated in the paper) changes circular consistency by 4–7 points; TIPS is best with *neither* regulariser; TIPS is not the most robust model; the paper has several inconsistencies.

---

## Contents

1. [Problem statement](#1-problem-statement)
2. [Background: the paper and its idea](#2-background-the-paper-and-its-idea)
3. [What the paper claims](#3-what-the-paper-claims)
4. [Our approach and setup](#4-our-approach-and-setup)
5. [Implementation](#5-implementation)
6. [Results: replicating the main experiment](#6-results-replicating-the-main-experiment)
7. [Investigating TIPS: what we tried](#7-investigating-tips-what-we-tried)
8. [Extra checks: robustness and Tiny-ImageNet](#8-extra-checks-robustness-and-tiny-imagenet)
9. [Replication verdict](#9-replication-verdict)
10. [Why TIPS fails here](#10-why-tips-fails-here)
11. [Issues found in the paper](#11-issues-found-in-the-paper)
12. [The project journey](#12-the-project-journey)
13. [Conclusion](#13-conclusion)
14. [Limitations and future work](#14-limitations-and-future-work)
15. [Files, runs and commands](#15-files-runs-and-commands)
16. [Glossary](#16-glossary)

---

## 1. Problem statement

A classifier should give the same answer when an image moves by a pixel or two. Convolutions are shift-*equivariant*, but **downsampling** (max pooling, strided convolution) keeps every second pixel on a fixed grid, so a 1-pixel shift changes which pixels are kept and the prediction can flip (aliasing — the network subsamples without removing high frequencies).

**Two kinds of shift**
- **Standard shift:** move the image, fill the border with the mean colour (edge information is lost).
- **Circular shift:** move the image and wrap pixels around (nothing is lost).

**Metrics** (paper's definitions, 5 random trials; shifts up to ±4 px on CIFAR-10, ±8 px on Tiny-ImageNet)

| Metric | Question it answers |
|---|---|
| **Accuracy** | Is the prediction on the unshifted image correct? |
| **Consistency** | Same class for two different random shifts? (no label used) |
| **Fidelity** | Same class *and* correct for both shifts? |

**Goal:** implement TIPS and its baselines, replicate the main CIFAR-10 / ResNet-18 experiment (paper Table 2), find out which claims hold and why, and test changes to the method.

---

## 2. Background: the paper and its idea

### 2.1 Polyphase decomposition

![Polyphase decomposition](../results_final/summary/diagram_polyphase.png)

With stride 2, a feature map splits into four **polyphase components**. A 1-pixel shift swaps which component holds which content.

### 2.2 Methods compared

| Method | How it downsamples | Learned? |
|---|---|---|
| **MaxPool** | Maximum of each 2×2 window (fixed grid) | No |
| **BlurPool** (LPF-k) | Blur with a k×k low-pass filter, then subsample | No |
| **APS** | Keep the component with the largest ℓ₂ norm (hard selection) | No |
| **LPS** | Learn which component to keep (not reimplemented) | Yes |
| **TIPS** | Learned weighted mix of all four components | Yes |

### 2.3 MSB and the TIPS layer

- **Maximum-Sampling Bias (MSB):** share of pooling windows where the largest value is the one sampled (MaxPool: 100 %). The paper finds lower MSB → better shift invariance.
- **TIPS layer (paper Fig. 2):** `3×3 conv → ReLU (= ψ) → GAP s×s → 1×1 conv → softmax` gives weights τ (one per component per channel); output = Σ τₖ · polyₖ(X).
- **L_FM** ("failure modes"): meant to stop τ becoming uniform (= average pooling) or one-hot.
- **L_undo:** train ψ(X) to match a randomly shifted X.
- **Loss (Eq. 5):** `L = (1 − α)·L_task + α·L_undo + L_FM`, α = 0.35, L_undo on after εN epochs, ε = 0.4.

---

## 3. What the paper claims

**CIFAR-10, ResNet-18 (paper Table 2)**

| Method | Acc | Std Cons | Std Fid | Circ Cons | Circ Fid |
|---|---|---|---|---|---|
| MaxPool | 91.43 | 87.43 | 79.94 | 90.18 | 82.45 |
| BlurPool (LPF-5) | 94.29 | 91.04 | 85.84 | 98.27 | 92.66 |
| APS | 94.02 | 92.89 | 87.33 | 100.00 | 94.02 |
| LPS | 94.45 | 93.11 | 87.94 | 100.00 | 94.45 |
| **TIPS** | **95.75** | **98.38** | **94.20** | **100.00** | **95.75** |
| APS + LPF-5 | 94.44 | 93.25 | 88.06 | 100.00 | 94.44 |
| LPS + LPF-5 | 95.17 | 94.87 | 90.09 | 100.00 | 95.17 |
| TIPS + LPF-5 | 96.05 | 98.65 | 94.75 | 100.00 | 96.05 |

> **The paper says:** TIPS is the most shift-consistent method — 98.38 % standard-shift consistency (5.5 points above APS) and 100 % circular.

**Scope of this replication**

| Paper result | Covered? |
|---|---|
| Table 2: CIFAR-10, ResNet-18 | ✅ every row except LPS |
| Fig. 6: loss ablation | ✅ full 2×2 ablation |
| Fig. 9: consistency vs shift size | ✅ on CIFAR-10 |
| Fig. 4: MSB vs invariance | ⚠️ our own models only |
| Fig. 10, Table 7: robustness | ⚠️ small CIFAR-10 versions |
| Table 1a: Tiny-ImageNet | ⚠️ ResNet-18, 50 epochs (paper: ResNet-101, 480) |
| Tables 1b, 3: ImageNet; Tables 4, 5, 9: segmentation, detection | ❌ not feasible |
| Fig. 8, Fig. 11, supp. Tables 18–21 | ❌ not done |

---

## 4. Our approach and setup

The aim was not to match the paper digit for digit, but to test whether its **comparisons and claims** hold when every method is trained identically.

| | Paper (CIFAR-10) | Ours |
|---|---|---|
| Model | ResNet-18 | ResNet-18, 3×3 stride-1 stem, 3 downsampling layers; every stride-2 op replaced by the pooling layer under test (main path and shortcut) |
| Optimiser | SGD, LR 0.05, momentum 0.9, wd 1e-4, early stopping | Same SGD settings |
| LR schedule | Step size 50 | Cosine |
| Batch / epochs | 64, 250 (Table 20 suggests batch 32) | 128, 100 |
| Augmentation | No shifted images | Horizontal flip only |
| Other | — | AMP, gradient clipping 1.0 |
| Seeds | 5 trials | Seed 0; seeds 0–2 for the main APS vs TIPS comparison |
| α, ε | 0.35, 0.4 | 0.35, 0.4 |

**Tiny-ImageNet:** 200 classes, 64×64 px, ResNet-18 with 5 downsampling layers, 50 epochs, circular padding.
**Hardware:** one desktop GPU under WSL; long runs queued overnight in scripts that resume from the last saved epoch.

---

## 5. Implementation

| File | Purpose |
|---|---|
| `pooling.py` | MaxPool, BlurPool, APS, TIPS (paper design) |
| `models.py` | ResNet-18/34/50/101 with a swappable downsampling layer |
| `train.py` | Training with the TIPS loss; flags `--padding_mode`, `--tips_no_wd`, `--grad_clip 0`, `--no_fm`, `--no_undo`, `--seed` |
| `evaluate.py` | Accuracy, consistency, fidelity (standard and circular) |
| `shift_sweep.py` | Accuracy / prediction changes for shifts of exactly 0–8 px |
| `msb.py` | Maximum-sampling bias |
| `failure_cases.py` | Images whose prediction flips for one model but not another |
| `tau_stats.py` | Measures τ on the test set *(written for this project)* |
| `robustness.py` | FGSM, PGD, patch erasing, corruptions *(written for this project)* |
| `exp1_baselines_ablation.sh` / `exp2_tau_robustness_tiny.sh` / `exp3_extra_seeds.sh` | Training + evaluation runs |

Details: `L_FM` is implemented as `1 − ‖τ‖₂` (official `Index_Regularize`); L_undo starts at epoch 41 of 100; standard shifts fill with 0 in normalised space (the mean colour), as in the official code.

---

## 6. Results: replicating the main experiment

### 6.1 Main table — every method with circular padding

| Method | Acc | Std Cons | Std Fid | Circ Cons | Circ Fid | MSB % |
|---|---|---|---|---|---|---|
| MaxPool | 89.57 | 85.34 | 79.04 | 89.13 | 82.74 | 100.0 |
| BlurPool (LPF-5) | 92.83 | 90.10 | 84.21 | 92.49 | 86.65 | 2.2 |
| **APS** | 91.83 | **91.80** | **86.33** | **97.15** | **90.78** | 47.7 |
| TIPS (paper design) | 91.05 | 88.21 | 82.16 | 92.26 | 85.96 | 23.2 |
| APS + LPF-5 | 92.08 | 90.64 | 84.75 | 93.72 | 87.56 | 2.0 |
| TIPS + LPF-5 | 92.10 | 88.80 | 82.99 | 93.27 | 86.78 | 2.5 |

![Paper vs ours](../results_final/summary/fig_ours_vs_paper.png)

- Baselines land 1–3 points below the paper with the **same ordering** (MaxPool < BlurPool < APS).
- TIPS is 10 points below the paper and **below APS**, with and without LPF-5.
- The blur *lowers* APS's circular consistency (97.15 → 93.72); our blur pads by reflection, not circularly.

> **Key finding:** the baseline trend replicates; the headline result does not — **APS, not TIPS, is the most shift-consistent method.**

### 6.2 Three seeds — is the gap real?

| | Acc | Std Cons | Std Fid | Circ Cons | Circ Fid |
|---|---|---|---|---|---|
| APS seeds 0 / 1 / 2 | 91.83 / 92.10 / 91.89 | 91.80 / 91.74 / 92.04 | 86.33 / 86.19 / 86.27 | 97.15 / 97.16 / 97.13 | 90.78 / 90.67 / 90.65 |
| **APS mean ± std** | **91.94 ± 0.14** | **91.86 ± 0.16** | **86.26 ± 0.07** | **97.15 ± 0.02** | **90.70 ± 0.07** |
| TIPS seeds 0 / 1 / 2 | 91.05 / 91.21 / 90.96 | 88.21 / 87.81 / 87.95 | 82.16 / 81.84 / 81.79 | 92.26 / 92.57 / 92.80 | 85.96 / 86.52 / 86.59 |
| **TIPS mean ± std** | **91.07 ± 0.13** | **87.99 ± 0.20** | **81.93 ± 0.20** | **92.54 ± 0.27** | **86.36 ± 0.35** |

![Three seeds](../results_final/summary/fig_seeds.png)

> **Key finding:** APS beats TIPS by **3.9** (standard) and **4.6** (circular) points — about **20×** the seed spread. The worst APS run (91.74) beats the best TIPS run (88.21).

### 6.3 Zero-padding baselines and shift sweep

| Method | Acc | Std Cons | Std Fid | Circ Cons | Circ Fid | MSB % |
|---|---|---|---|---|---|---|
| MaxPool | 89.74 | 83.83 | 77.46 | 86.42 | 80.55 | 100.0 |
| BlurPool (LPF-5) | 92.71 | 89.80 | 84.30 | 91.97 | 86.87 | 1.8 |
| APS | 91.78 | 88.54 | 82.88 | 90.14 | 85.01 | 46.5 |
| TIPS (paper design) | 91.12 | 86.34 | 80.44 | 88.49 | 82.98 | 22.2 |

![Shift sweep, zero padding](../results_final/sweep_zeropad/shift_sweep.png)

MaxPool degrades fastest; BlurPool and APS are the most robust; TIPS sits in between at every shift size.

### 6.4 Padding study (our finding)

| Method | Zero: Std / Circ | Circular: Std / Circ | Δ Circ Cons |
|---|---|---|---|
| MaxPool | 83.83 / 86.42 | 85.34 / 89.13 | +2.7 |
| BlurPool (LPF-5) | 89.80 / 91.97 | 90.10 / 92.49 | +0.5 |
| APS | 88.54 / 90.14 | 91.80 / 97.15 | **+7.0** |
| TIPS (paper design) | 86.34 / 88.49 | 88.21 / 92.26 | **+3.8** |

![Padding study](../results_final/summary/fig_padding.png)

> **Key finding:** padding is a hidden variable. Circular padding lifts APS to **97.2 %** circular consistency (close to the paper's 100 %) with no change in accuracy. The paper never states its padding.

### 6.5 Shift sweep with circular padding

![Shift sweep, circular padding](../results_final/sweep_circular/shift_sweep.png)

| Circular shift: prediction unchanged (%) | 1 px | 2 px | 3 px | 4 px | 5 px | 8 px |
|---|---|---|---|---|---|---|
| APS | 96.52 | 97.03 | 96.20 | 99.41 | 96.37 | 100.00 |
| TIPS paper design | 92.77 | 91.54 | 90.97 | 92.97 | 90.62 | 97.57 |
| TIPS no wd / clip | 91.44 | 90.43 | 88.87 | 90.92 | 89.55 | 95.84 |
| TIPS no wd / clip / L_undo | 91.38 | 89.51 | 87.49 | 87.52 | 88.46 | 91.39 |

APS is exactly invariant at 8 px (a multiple of the total stride 2³); TIPS reaches only 97.6 %, likely because its internal 3×3 conv always zero-pads.

### 6.6 Failure cases (+3, +3 px standard shift)

| Comparison | Only first wrong | Only second wrong | Both wrong |
|---|---|---|---|
| MaxPool vs TIPS (zero padding) | MaxPool: 552 (6.37 %) | TIPS: 391 (4.52 %) | 413 (4.77 %) |
| TIPS vs APS (circular padding) | TIPS: 431 (4.91 %) | APS: 225 (2.56 %) | 147 (1.67 %) |

![Failure cases](../results_final/summary/failures_tips_vs_aps_clean.png)

TIPS flips less than MaxPool but **almost twice as often as APS**.

### 6.7 MSB vs consistency

![MSB vs consistency](../results_final/summary/fig_msb_vs_consistency.png)

MaxPool (MSB 100 %) and BlurPool (1.8 %) fit the paper's trend; **APS breaks it** — MSB ~47 % vs TIPS ~23 %, yet APS is more consistent.

---

## 7. Investigating TIPS: what we tried

| Version | What changed | What it tested | Std Cons | Final FM |
|---|---|---|---|---|
| v1 | Paper design, `fan_out` init, zero padding | Baseline TIPS | 86.34 | 0.497 |
| v2 | `fan_in` init, circular padding | Was init the problem? | 88.21 | 0.499 |
| v3 | τ from polyphase-component means, standardised | Can τ be made to learn? | 79.24 | 0.276 |
| v3 hard τ | Argmax τ at test time | Does hard selection fix v3? | 55.12 | – |
| no wd / clip | No weight decay on τ branch, no clipping | Are they freezing τ? | 85.91 | 0.481 |
| + no L_undo | Also without L_undo | Does L_undo hold τ back? | 85.28 | 0.409 |
| + no L_FM | No wd / clip, without L_FM | What does L_FM do? | 87.65 | – |
| + neither | No wd / clip, no regulariser | Is either needed? | 88.08 | – |
| + LPF-5 | Paper design + blur | Paper's best variant | 88.80 | 0.499 |

FM = 1 − ‖τ‖₂ (0.5 = uniform τ = average pooling).

### 7.1 τ during training

![τ during training](../results_final/summary/fig_tau_training.png)

| Run | Ep. 1 | Ep. 40 | Ep. 41 (L_undo on) | Ep. 100 |
|---|---|---|---|---|
| Paper design (wd + clip) | 0.489 | 0.489 | 0.494 | 0.499 |
| No wd, no clip | 0.489 | 0.446 | 0.467 | 0.481 |
| No wd, no clip, no L_undo | 0.489 | 0.446 | 0.445 | 0.409 |

With the paper's settings τ never moves. Without wd/clip it starts moving — until **L_undo switches on and pushes it straight back**.

### 7.2 Measured τ and selectivity vs consistency

| TIPS model (circular unless noted) | ‖τ‖₂ | Mean max τ | Channels max τ > 0.5 | Std Cons |
|---|---|---|---|---|
| v1 paper design (zero padding) | 0.503 | 0.269 | 3.4 % | 86.34 |
| v2 paper design | 0.501 | 0.258 | 0.8 % | 88.21 |
| Paper design + LPF-5 | 0.501 | 0.258 | 0.8 % | 88.80 |
| No wd / clip, both regularisers | 0.519 | 0.313 | 9.4 % | 85.91 |
| No wd / clip, no L_undo | 0.591 | 0.401 | 20.0 % | 85.28 |
| No wd / clip, no L_FM | 0.500 | 0.257 | 0.0 % | 87.65 |
| No wd / clip, neither | 0.502 | 0.264 | 0.4 % | 88.08 |
| v3 polyphase (training log) | 0.724 | – | – | 79.24 |

![τ histograms](../results_final/tau/tau_hist.png)
![τ vs consistency](../results_final/summary/fig_tau_vs_consistency.png)

> **Key finding:** the more selective τ becomes, the **less** consistent TIPS is. It is at its best as average pooling — and still below APS.

### 7.3 Loss ablation (paper Fig. 6)

| L_FM | L_undo | Acc | Std Cons | Circ Cons | ‖τ‖₂ |
|---|---|---|---|---|---|
| ✓ | ✓ | 90.60 | 85.91 | 90.43 | 0.519 |
| ✓ | – | 90.54 | 85.28 | 89.19 | 0.591 |
| – | ✓ | 90.65 | 87.65 | 91.74 | 0.500 |
| – | – | 91.28 | **88.08** | **91.80** | 0.502 |

![Loss ablation](../results_final/summary/fig_ablation.png)

> **Key finding:** the paper reports both regularisers are best; here TIPS is best with **neither**. **L_FM is the only term that makes τ selective**, and selective soft τ costs consistency.

### 7.4 Our variant v3

τ from polyphase-component means (instead of 2×2 regions) did learn (‖τ‖₂ = 0.72), but consistency fell to 79.24 %; argmax τ at test time fell to 55.12 % because the chosen component flips under small shifts.

> **What we learned:** making τ learn is not enough — a soft mix gets *less* stable as it gets more selective, and a hard choice is only stable if the choice itself follows the content (as APS's norm rule does).

---

## 8. Extra checks: robustness and Tiny-ImageNet

### 8.1 Robustness (CIFAR-10, circular padding; accuracy %, best in bold)

| Test | MaxPool | BlurPool LPF-5 | APS | TIPS |
|---|---|---|---|---|
| Clean | 89.57 | **92.83** | 91.84 | 91.05 |
| FGSM ε = 1/255 | 36.43 | 50.58 | **51.53** | 46.02 |
| FGSM ε = 2/255 | 16.61 | 27.28 | **30.03** | 22.51 |
| FGSM ε = 4/255 | 7.18 | 12.83 | **16.80** | 9.99 |
| FGSM ε = 8/255 | 3.98 | 7.81 | **10.12** | 5.26 |
| PGD-10 ε = 2/255 | 1.27 | **4.57** | 4.28 | 3.23 |
| Patch 4×4 / 8×8 / 12×12 | 88.44 / 84.27 / 77.33 | **91.41 / 87.77 / 79.41** | 90.74 / 86.66 / 79.07 | 90.12 / 86.40 / 78.67 |
| Noise σ = 0.04 / 0.08 | 76.30 / 48.18 | **80.57** / 47.35 | 76.25 / 42.40 | 77.25 / **48.46** |
| Blur σ = 1 | 41.28 | 31.06 | **42.20** | 41.18 |
| Contrast × 0.5 / Brightness + 0.2 | 83.70 / 86.64 | **88.38 / 90.73** | 86.37 / 89.29 | 85.39 / 88.39 |

![Robustness](../results_final/summary/fig_robustness.png)

> **Key finding:** the paper reports TIPS as the most robust method; we do not see that — APS leads under FGSM, BlurPool under patches and most corruptions.

### 8.2 Tiny-ImageNet (ResNet-18, 50 epochs, circular padding)

| Method | Acc | Std Cons | Std Fid | Circ Cons | Circ Fid | MSB % |
|---|---|---|---|---|---|---|
| MaxPool | 42.38 | 37.32 | 23.28 | 42.44 | 26.92 | 100.0 |
| APS | 41.05 | **42.80** | 24.41 | **66.34** | **35.29** | 49.0 |
| TIPS (paper design) | **44.60** | 40.97 | **24.74** | 50.26 | 30.77 | 30.1 |
| *Paper (ResNet-101, 480 ep.): MaxPool / APS / TIPS* | *78.5 / 83.0 / 86.8* | *88.5 / 91.4 / 94.3* | | *92.8 / 100 / 100* | | |

![Tiny-ImageNet](../results_final/summary/fig_tiny.png)

Same pattern: TIPS most accurate, APS most consistent, τ uniform again (‖τ‖₂ = 0.500). Absolute numbers are far lower (heavy overfitting: 99.98 % train vs ~42 % test) — a trend check, not a replication of Table 1a.

---

## 9. Replication verdict

| Paper's claim | Verdict |
|---|---|
| MaxPool least consistent; BlurPool and APS improve on it | ✅ Yes |
| TIPS improves on MaxPool | ✅ Yes (also on Tiny-ImageNet) |
| Polyphase methods reach ~100 % circular consistency | ⚠️ Partly: APS 97.15 (100 % at 8 px); TIPS 92.26 at best |
| Lower MSB → better shift invariance | ⚠️ Partly: broken by APS vs TIPS |
| TIPS improves corruption robustness (Table 7) | ⚠️ Mixed |
| TIPS is best on Tiny-ImageNet (Table 1a) | ⚠️ Partly: best accuracy, not best consistency |
| Both regularisers help (Fig. 6) | ❌ No: best with neither |
| TIPS + LPF-5 is the best variant | ❌ No: APS + LPF-5 beats it |
| TIPS most robust to adversarial / patch attacks (Fig. 10) | ❌ No |
| TIPS learns non-trivial mixing weights | ❌ No: τ uniform in every paper-design run |
| **TIPS is the most shift-consistent method (main claim)** | ❌ **No: 87.99 ± 0.20 vs APS 91.86 ± 0.16** |

**2 confirmed · 4 partly · 5 not confirmed.** None of our numbers beat the paper's (smaller training budget); showing that a claim fails under a given setup — and why — is a valid replication result.

---

## 10. Why TIPS fails here

1. **τ collapses to uniform** → TIPS = average pooling.
2. **What pushes τ there:** near-identical 2×2 region averages give equal logits; L_FM's gradient vanishes at exactly uniform τ (yet it is the only term that makes τ selective); weight decay pulls τ-branch weights to zero; **L_undo pulls τ back** (ψ is shared, and L_undo trains ψ to be a shifted copy of the input, which looks the same in every region). *The paper's two regularisers work against each other.*
3. **Soft mixing cannot follow a shift:**

![Hard vs soft selection](../results_final/summary/diagram_hard_vs_soft.png)

In 1-D, `y[m] = τ₀·x[2m] + τ₁·x[2m+1]`. After a 1-px shift the two components move by *different* amounts on the downsampled grid, so no weighted mix equals a shifted copy — except one-hot τ, i.e. hard selection (APS).

> **Key finding:** TIPS is stuck between **uniform τ** (average pooling, where the paper's setup drives it) and **selective soft τ** (a learned stride-2 filter that breaks under shifts). APS avoids both by picking exactly one component.

We cannot rule out that TIPS works under the paper's exact, partly unpublished setup; we show it does not under ours, and why.

---

## 11. Issues found in the paper

| Issue | Details |
|---|---|
| **L_FM equation (Eq. 3)** | `(‖τ‖₂ − 1) + (1 − s²‖τ‖₂)` = `−3‖τ‖₂`, which rewards one-hot τ — the opposite of its stated aim. The official code uses `1 − ‖τ‖₂`. |
| **Eq. 5 indicator** | Equation: L_undo active while `epoch < εN`; text: it starts *after* εN. We followed the text. |
| **Batch size** | Table 14 says 64; Table 20's batch-32 MaxPool row matches Table 2 exactly. |
| **τ branch pooling** | Text: "global average pooling"; Fig. 2: "GAP s×s". We followed the figure. |
| **τ branch size** | Paper: +5.51 % parameters; our depthwise branch: +0.12 %. Widths not given. |
| **Padding mode** | Never stated, yet it changes circular consistency by 4–7 points. |

---

## 12. The project journey

| # | What we did | What happened | What we learned |
|---|---|---|---|
| 1 | Built code; 2-epoch smoke tests | Pipeline worked | Test before long runs |
| 2 | Trained 4 methods, zero padding | Baseline trend matched; TIPS < APS | The question became: why is TIPS weak? |
| 3 | First results table | MaxPool 60.12 ± 29.62 — smoke runs counted as seeds | Keep test runs out of result folders |
| 4 | Read TIPS log | FM stuck at 0.5 | TIPS = average pooling |
| 5 | `fan_out` → `fan_in`, retrained (v2) | τ still uniform | Init was not the root cause |
| 6 | APS with circular padding | Circ cons 90.1 → 97.2 | Padding is a hidden variable |
| 7 | Our variant v3 | τ learned, consistency fell (79.2; hard τ 55.1) | A learning τ isn't automatically better |
| 8 | Re-read paper Fig. 2 | Original τ branch matched the paper | v2 = faithful TIPS |
| 9 | Removed wd / clip on τ | τ moved until L_undo switched on | L_undo pulls τ back |
| 10 | Also removed L_undo | τ more selective, consistency fell | Selective soft τ hurts |
| 11 | Final figures, first report | — | — |
| 12 | Experiment 1: circular baselines, LPF-5, L_FM ablation | Table 2 complete; best with neither regulariser | L_FM is the only force making τ selective |
| 13 | Experiment 2: τ, robustness, Tiny-ImageNet | Same story everywhere | Not specific to one setting |
| 14 | Experiment 3: seeds 1–2 | Gap ≈ 20× noise | Not random |

*Practical issues:* the C: drive filled up (project moved to D: and the venv repaired); the lab PC shut down during Experiment 3 after all runs had finished (scripts resume from checkpoints anyway).

---

## 13. Conclusion

1. Implemented TIPS, MaxPool, BlurPool and APS; trained 22 models on CIFAR-10 and Tiny-ImageNet.
2. **Baseline trends replicate.**
3. **Main claim does not:** APS beats TIPS in every version and seed (91.86 ± 0.16 vs 87.99 ± 0.20 %).
4. **τ collapses to uniform**; wd, clipping and L_undo push it there; only L_FM pushes away.
5. **Selective soft mixing is worse**; TIPS is best with neither regulariser.
6. Same pattern with LPF-5 and on Tiny-ImageNet; TIPS is not the most robust model.
7. **Padding** (unstated in the paper) changes circular consistency by 4–7 points.

> **In one sentence:** we implemented the paper faithfully, replicated its baselines, found that its main claim does not hold on our setup, and showed why — TIPS's soft mixing is caught between average pooling and a non-invariant learned filter, while APS's hard selection avoids both.

---

## 14. Limitations and future work

**Limitations:** 3 seeds only for APS vs TIPS (1 elsewhere); 100 epochs (Tiny 50), batch 128, cosine schedule, AMP and clipping (not in the paper); ResNet-18 only; no LPS; Tiny-ImageNet models overfit; our blur uses reflection padding.

**Future work:** TIPS-ST (hard selection with a straight-through gradient); a circular-padded blur filter; MaxPool with crop augmentation (paper Table 3); ε sweep (Fig. 8); number of TIPS layers (Fig. 11); deeper ResNets; more seeds.

---

## 15. Files, runs and commands

**Run folders**

| Folder | What |
|---|---|
| `runs/cifar10_resnet18_{maxpool,blurpool_lpf5,aps}_s0` | Baselines, zero padding |
| `old_runs/tips_fanout_s0` | TIPS v1 (zero padding) |
| `runs/cifar10_resnet18_{maxpool,blurpool_lpf5,aps}_circularpad_s0` | Baselines, circular |
| `runs/aps_circ_s{1,2}` | APS seeds 1, 2 |
| `old_runs/tips_circular_quadrant_s0`, `runs/tips_paper_circ_s{1,2}` | TIPS v2 paper design, seeds 0–2 |
| `runs/cifar10_resnet18_{aps,tips}_lpf5_circularpad_s0` | + LPF-5 |
| `runs/tips_paper_noclip_nowd_{,noundo_,nofm_,nofm_noundo_}circ_s0` | Ablation runs |
| `runs/cifar10_resnet18_tips_circularpad_s0` | TIPS v3 (polyphase variant) |
| `runs/tiny_resnet18_{maxpool,aps,tips}_circ_s0` | Tiny-ImageNet |

⚠️ A TIPS checkpoint loads with either pooling file but computes τ differently: evaluate v3 only after copying `pooling_polyphase.py` to `pooling.py`; everything else uses the paper design (`pooling_quadrant_backup.py`).

**Results:** `results_final/` — `sweep_*/`, `failures_*/`, `msb*/`, `tau*/`, `robustness/`, `summary/` (all charts and diagrams), plus `exp1_evaluate.txt`, `tiny_evaluate.txt`, `seeds_evaluate.txt`.

**Commands**
```bash
cd /mnt/d/sem3/cv/cv_project && source venv/bin/activate

# train one model
python train.py --dataset cifar10 --pool tips --epochs 100 --amp \
    --padding_mode circular --grad_clip 0 --tips_no_wd \
    --run_name tips_paper_noclip_nowd_circ_s0

# evaluate
python evaluate.py <run folder> --trials 5
python msb.py <run folder>
python tau_stats.py <TIPS run folders>
python robustness.py <run folders>

# queues
bash exp1_baselines_ablation.sh   # circular baselines, LPF-5, L_FM ablation
bash exp2_tau_robustness_tiny.sh   # tau, robustness, Tiny-ImageNet
bash exp3_extra_seeds.sh   # extra seeds
```

---

## 16. Glossary

| Term | Meaning |
|---|---|
| Shift invariance / equivariance | Output unchanged / output shifts with the input |
| Standard / circular shift | Border filled / pixels wrapped around |
| Consistency / fidelity | Same class under two shifts / same and correct |
| Aliasing | High frequencies masquerading as low ones after subsampling |
| Polyphase component | One of the four even/odd sub-grids of a feature map |
| BlurPool, LPF-k | k×k low-pass filter before subsampling |
| APS / LPS / TIPS | Keep the largest-norm component / learn which to keep / learned weighted mix |
| τ, ‖τ‖₂ | TIPS's mixing weights; 0.5 = uniform, 1.0 = one component |
| ψ | The 3×3-conv + ReLU features τ is computed from |
| L_FM, L_undo | TIPS's "failure modes" and "undo shift" regularisers |
| α, ε | L_undo weight (0.35); fraction of training before L_undo starts (0.4) |
| MSB | Share of windows where the largest value is sampled |
| Zero / circular / reflect padding | Zeros, wrap-around or mirror beyond the border |
| Weight decay / gradient clipping / AMP | Pull weights to zero / cap gradient size / 16-bit training |
| FGSM, PGD | One-step / multi-step adversarial attacks |
