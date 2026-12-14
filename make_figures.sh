#!/usr/bin/env bash
# Final figures for the report (no training). Run from the project folder:  bash make_figures.sh
set -e
cd "$(dirname "$0")"
cp pooling_quadrant_backup.py pooling.py     # paper-design TIPS for every run below

ZERO="runs/cifar10_resnet18_maxpool_s0 runs/cifar10_resnet18_blurpool_lpf5_s0 runs/cifar10_resnet18_aps_s0 old_runs/tips_fanout_s0"
CIRC="runs/cifar10_resnet18_aps_circularpad_s0 old_runs/tips_circular_quadrant_s0 runs/tips_paper_noclip_nowd_circ_s0 runs/tips_paper_noclip_nowd_noundo_circ_s0"

echo "=== 1/5 shift sweep, zero padding (all 4 methods)"
python shift_sweep.py $ZERO --out_dir results_final/sweep_zeropad
echo "=== 2/5 shift sweep, circular padding (APS vs TIPS variants)"
python shift_sweep.py $CIRC --out_dir results_final/sweep_circular
echo "=== 3/5 failure cases: MaxPool vs TIPS (zero padding)"
python failure_cases.py --baseline runs/cifar10_resnet18_maxpool_s0 --proposed old_runs/tips_fanout_s0 \
    --shift 3 --mode standard --out_dir results_final/failures_maxpool_vs_tips
echo "=== 4/5 failure cases: TIPS vs APS (circular padding)"
python failure_cases.py --baseline old_runs/tips_circular_quadrant_s0 --proposed runs/cifar10_resnet18_aps_circularpad_s0 \
    --shift 3 --mode standard --out_dir results_final/failures_tips_vs_aps
echo "=== 5/5 MSB for the circular runs"
python msb.py $CIRC --out_dir results_final/msb
echo "Done. Everything is in results_final/"
