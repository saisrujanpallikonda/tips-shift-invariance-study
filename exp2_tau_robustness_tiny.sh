#!/usr/bin/env bash
# Experiment 2:  (1) tau measurement + robustness tests on the existing CIFAR-10 models (~20-40 min, no training)
#           (2) Tiny-ImageNet, ResNet-18, circular padding: MaxPool, APS, TIPS (paper design), 50 epochs
# Run from the project folder:   bash exp2_tau_robustness_tiny.sh
# Safe to rerun: finished runs are skipped, an unfinished one resumes.
cd "$(dirname "$0")"
cp pooling_quadrant_backup.py pooling.py          # paper-design TIPS

echo "=== 1/3 tau measurement (all paper-design TIPS runs)"
python tau_stats.py old_runs/tips_fanout_s0 old_runs/tips_circular_quadrant_s0 \
  runs/tips_paper_noclip_nowd_circ_s0 runs/tips_paper_noclip_nowd_noundo_circ_s0 \
  runs/tips_paper_noclip_nowd_nofm_circ_s0 runs/tips_paper_noclip_nowd_nofm_noundo_circ_s0 \
  runs/cifar10_resnet18_tips_lpf5_circularpad_s0 || echo "WARN: tau_stats.py failed"

echo "=== 2/3 robustness tests (FGSM, PGD, patches, corruptions)"
python robustness.py runs/cifar10_resnet18_maxpool_circularpad_s0 runs/cifar10_resnet18_blurpool_lpf5_circularpad_s0 \
  runs/cifar10_resnet18_aps_circularpad_s0 old_runs/tips_circular_quadrant_s0 || echo "WARN: robustness.py failed"

echo "=== 3/3 Tiny-ImageNet training"
set -e
T="--dataset tiny-imagenet --data_dir ./data --epochs 50 --amp --padding_mode circular --resume"
run() {
  local name=$1; shift
  if [ -f "runs/$name/train_summary.json" ]; then echo "=== skip $name (already finished)"; return; fi
  echo "=== training $name"
  python train.py $T --run_name "$name" "$@"
}
run tiny_resnet18_maxpool_circ_s0 --pool maxpool
run tiny_resnet18_aps_circ_s0     --pool aps
run tiny_resnet18_tips_circ_s0    --pool tips

python - <<'PY'
import json
for r, lab in {"tiny_resnet18_maxpool_circ_s0": "MaxPool (Tiny-ImageNet)",
               "tiny_resnet18_aps_circ_s0": "APS (Tiny-ImageNet)",
               "tiny_resnet18_tips_circ_s0": "TIPS (Tiny-ImageNet)"}.items():
    p = f"runs/{r}/config.json"; c = json.load(open(p)); c["label"] = lab; json.dump(c, open(p, "w"), indent=2)
PY
TINY="runs/tiny_resnet18_maxpool_circ_s0 runs/tiny_resnet18_aps_circ_s0 runs/tiny_resnet18_tips_circ_s0"
python evaluate.py $TINY --trials 5 | tee results_final/tiny_evaluate.txt
python msb.py $TINY --out_dir results_final/msb_tiny
python tau_stats.py runs/tiny_resnet18_tips_circ_s0 --out_dir results_final/tau_tiny
echo "=== Experiment 2 done."
