# TIPS Shift-Invariance Study

**Replication and analysis of TIPS (WACV 2025) on CIFAR-10: shift invariance of MaxPool, BlurPool, APS and TIPS.**

Computer Vision course project, IIT Jammu.

> Paper: S. Saha and T. Gokhale, *Improving Shift Invariance in Convolutional Neural Networks with Translation Invariant Polyphase Sampling*, WACV 2025 ([arXiv:2404.07410](https://arxiv.org/abs/2404.07410)).
> Official code: <https://github.com/sourajitcs/tips>

---

## The problem

A CNN should give the same answer when an image is shifted by a few pixels, but in practice it often does not. The cause is downsampling (max pooling, strided convolution): it keeps a fixed grid of pixels, so after a shift it keeps different values.

The paper proposes **TIPS**, a pooling layer that learns weights τ and outputs a weighted mix of the four polyphase components of a feature map. It reports TIPS as the most shift-consistent method on CIFAR-10 (98.4% vs 92.9% for APS).

This project re-implements TIPS and the baselines, re-runs the paper's experiments (**Part 1**), and adds our own experiments to explain the results (**Part 2**).

## Main result

CIFAR-10, ResNet-18, circular padding, 100 epochs. Consistency = % of test images classified the same under two random shifts of up to 4 px.

| Method | Accuracy (paper) | Accuracy (ours) | Std. consistency (paper) | Std. consistency (ours) | Circ. consistency (ours) |
|---|---:|---:|---:|---:|---:|
| MaxPool | 91.43 | 89.57 | 87.43 | 85.34 | 89.13 |
| BlurPool (LPF-5) | 94.29 | 92.83 | 91.04 | 90.10 | 92.49 |
| APS | 94.02 | 91.83 | 92.89 | **91.80** | **97.15** |
| TIPS | 95.75 | 91.05 | 98.38 | 88.21 | 92.26 |

Over three training seeds: **APS 91.86 ± 0.16%** vs **TIPS 87.99 ± 0.20%** standard-shift consistency.

- **The baselines replicate:** 1 to 3 points below the paper (fewer epochs), in the same order.
- **The main claim does not:** APS is more shift-consistent than TIPS in every version and every seed.

![Our results vs the paper](results_final/summary/fig_ours_vs_paper.png)

## Part 1: what we replicated from the paper

| Paper experiment | Our result |
|---|---|
| Table 2: CIFAR-10 main table | Baselines match the paper's trend; TIPS is below APS |
| Fig. 9: consistency vs shift size | MaxPool drops fastest, BlurPool and APS hold up best, TIPS is in between |
| Fig. 4: maximum-sampling bias (MSB) | Low MSB does not predict consistency: APS has twice the MSB of TIPS but is more consistent |
| Fig. 6: loss ablation | TIPS is most consistent with *neither* regulariser |
| Fig. 10 / Table 7: robustness | APS or BlurPool lead; TIPS is never clearly the most robust |
| Table 1a: Tiny-ImageNet | TIPS has the best accuracy, APS the best consistency |

## Part 2: our own experiments (not in the paper)

1. **Padding study.** The paper never states its padding mode. Circular padding raises APS's circular consistency from 90.1% to 97.2% and TIPS's from 88.5% to 92.3%.
2. **Per-image failure analysis.** After a (+3, +3) px shift, 431 images flip for TIPS only and 225 for APS only.
3. **Tracking τ during training.** τ stays uniform (0.25 each), so TIPS behaves like average pooling.
4. **Training changes to make τ learn.** Different initialisation; no weight decay or clipping on the τ branch; no L_undo. τ only moves when these are removed, and when it moves, consistency drops.
5. **Our variant v3.** τ computed from each polyphase component's mean. τ learns (‖τ‖₂ = 0.72), but consistency falls to 79.2% (55.1% with a hard choice at test time).
6. **Why soft mixing cannot be shift-invariant.** After a shift, the polyphase components move by different amounts, so no soft mix can follow it; only a hard choice of one component (APS) gives a shifted copy.
7. **Issues in the paper.** Six inconsistencies, including an L_FM equation that rewards the opposite of its stated aim.
8. **Live demo** (`demo.py`, below).

![τ during training](results_final/summary/fig_tau_training.png)

## Live demo

`demo.py` shifts an image and shows every model's prediction before and after. Green = unchanged, red = changed by the shift.

![Demo](assets/demo_example.png)

```bash
python demo.py --index 9          # interactive window with shift sliders (needs Tk)
python demo.py --random 6         # 6 random test images, random shifts, saved as a figure
python demo.py --find             # test images where TIPS flips but APS does not
python demo.py --image photo.jpg  # your own image (resized to 32 x 32)
```

The demo needs trained checkpoints (see below).

## Repository structure

| File / folder | What it does |
|---|---|
| `pooling.py` | MaxPool, BlurPool, APS and TIPS (paper design) layers |
| `pooling_polyphase.py` | Our TIPS variant v3 (copy over `pooling.py` to use it) |
| `pooling_quadrant_backup.py` | Copy of the paper-design TIPS, used by `exp3_extra_seeds.sh` |
| `models.py` | ResNet-18/34/50/101 with a pluggable pooling layer |
| `data.py`, `prepare_data.py` | Data loading (no shift augmentation, as in the paper); Tiny-ImageNet setup |
| `shifts.py` | Standard and circular pixel shifts |
| `train.py` | Training; TIPS loss = (1 − α) CE + α L_undo + L_FM |
| `evaluate.py` | Accuracy, consistency and fidelity (paper metrics) |
| `shift_sweep.py`, `failure_cases.py`, `msb.py`, `tau_stats.py`, `robustness.py`, `overhead.py` | Analysis scripts |
| `demo.py` | Live demo |
| `exp1_baselines_ablation.sh`, `exp2_tau_robustness_tiny.sh`, `exp3_extra_seeds.sh` | The experiment runs we did (training + evaluation) |
| `make_figures.sh` | Makes the result figures (no training) |
| `results_final/` | All result tables and figures |
| `docs/` | Full report (PDF), presentation and the detailed project README |

## How to run

```bash
pip install -r requirements.txt

# train (CIFAR-10 downloads automatically)
python train.py --dataset cifar10 --pool aps  --padding_mode circular --epochs 100 --amp
python train.py --dataset cifar10 --pool tips --padding_mode circular --epochs 100 --amp

# evaluate one or more run folders
python evaluate.py runs/<run folder> --trials 5
```

`--pool` accepts `maxpool`, `blurpool`, `aps` or `tips`; add `--lpf 5` for the blur filter. Tiny-ImageNet: `python prepare_data.py --dataset tiny-imagenet`, then `--dataset tiny-imagenet`.

**Trained models are not included** (about 90 MB each). Train them with the commands above; each run is saved in `runs/<run name>/`.

## Setup differences from the paper

| | Paper | Ours |
|---|---|---|
| Epochs / batch size | 250 / 64 | 100 / 128, cosine learning rate |
| Optimiser, TIPS loss (α = 0.35, ε = 0.4) | SGD, lr 0.05 | Same |
| Seeds | 5 trials | 1 seed for all; 3 seeds for APS and TIPS |

Absolute numbers are therefore 1 to 3 points lower than the paper; the comparison between methods is what we test.

## Documents

- `docs/TIPS_Replication_Report.pdf`: full report with every result, figure and the reasoning behind it
- `docs/TIPS_Replication_Presentation.pptx`: presentation slides
- `docs/PROJECT_README.md`: detailed project notes

## Reference

```bibtex
@inproceedings{saha2025tips,
  title     = {Improving Shift Invariance in Convolutional Neural Networks with Translation Invariant Polyphase Sampling},
  author    = {Saha, Sourajit and Gokhale, Tejas},
  booktitle = {WACV},
  year      = {2025}
}
```
