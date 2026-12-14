#!/usr/bin/env bash
# Experiment 1: finish CIFAR-10 Table 2 (circular padding + LPF-5 rows) and the loss ablation, then evaluate.
# Run from the project folder:   bash exp1_baselines_ablation.sh
# Safe to rerun after a shutdown: finished runs are skipped, an unfinished one resumes.
set -e
cd "$(dirname "$0")"
cp pooling_quadrant_backup.py pooling.py          # paper-design TIPS

C="--dataset cifar10 --epochs 100 --amp --padding_mode circular --resume"
run() {
  local name=$1; shift
  if [ -f "runs/$name/train_summary.json" ]; then echo "=== skip $name (already finished)"; return; fi
  echo "=== training $name"
  python train.py $C --run_name "$name" "$@"
}

# --- Table 2: every method with circular padding, plus the LPF-5 rows
run cifar10_resnet18_maxpool_circularpad_s0        --pool maxpool
run cifar10_resnet18_blurpool_lpf5_circularpad_s0  --pool blurpool --lpf 5
run cifar10_resnet18_aps_lpf5_circularpad_s0       --pool aps --lpf 5
run cifar10_resnet18_tips_lpf5_circularpad_s0      --pool tips --lpf 5
# --- Fig. 6 loss ablation (same setting as the existing no-wd/no-clip runs)
run tips_paper_noclip_nowd_nofm_circ_s0            --pool tips --grad_clip 0 --tips_no_wd --no_fm
run tips_paper_noclip_nowd_nofm_noundo_circ_s0     --pool tips --grad_clip 0 --tips_no_wd --no_fm --no_undo

# --- labels for plots
python - <<'PY'
import json
labels = {
 "cifar10_resnet18_maxpool_circularpad_s0": "MaxPool (circular)",
 "cifar10_resnet18_blurpool_lpf5_circularpad_s0": "BlurPool LPF-5 (circular)",
 "cifar10_resnet18_aps_lpf5_circularpad_s0": "APS LPF-5 (circular)",
 "cifar10_resnet18_tips_lpf5_circularpad_s0": "TIPS LPF-5 (circular)",
 "tips_paper_noclip_nowd_nofm_circ_s0": "TIPS no wd/clip/FM",
 "tips_paper_noclip_nowd_nofm_noundo_circ_s0": "TIPS no wd/clip/FM/undo",
}
for r, lab in labels.items():
    p = f"runs/{r}/config.json"; c = json.load(open(p)); c["label"] = lab; json.dump(c, open(p, "w"), indent=2)
print("labels added")
PY

# --- evaluation
NEW="runs/cifar10_resnet18_maxpool_circularpad_s0 runs/cifar10_resnet18_blurpool_lpf5_circularpad_s0 \
runs/cifar10_resnet18_aps_lpf5_circularpad_s0 runs/cifar10_resnet18_tips_lpf5_circularpad_s0 \
runs/tips_paper_noclip_nowd_nofm_circ_s0 runs/tips_paper_noclip_nowd_nofm_noundo_circ_s0"
python evaluate.py $NEW --trials 5 | tee results_final/exp1_evaluate.txt
python msb.py $NEW --out_dir results_final/msb_exp1
echo "=== Experiment 1 done."
