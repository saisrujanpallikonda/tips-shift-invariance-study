#!/usr/bin/env bash
# Experiment 3: extra seeds (1 and 2) for APS and TIPS (paper design), CIFAR-10, circular padding -> error bars.
# Run from the project folder:   bash exp3_extra_seeds.sh      (safe to rerun: finished runs are skipped)
set -e
cd "$(dirname "$0")"
cp pooling_quadrant_backup.py pooling.py
C="--dataset cifar10 --epochs 100 --amp --padding_mode circular --resume"
run() {
  local name=$1; shift
  if [ -f "runs/$name/train_summary.json" ]; then echo "=== skip $name (already finished)"; return; fi
  echo "=== training $name"; python train.py $C --run_name "$name" "$@"
}
for S in 1 2; do
  run aps_circ_s$S        --pool aps  --seed $S
  run tips_paper_circ_s$S --pool tips --seed $S
done
python - <<'PY'
import json
for s in (1, 2):
    for r, lab in {f"aps_circ_s{s}": "APS (circular)", f"tips_paper_circ_s{s}": "TIPS paper design (circular)"}.items():
        p = f"runs/{r}/config.json"; c = json.load(open(p)); c["label"] = f"{lab} s{s}"; json.dump(c, open(p, "w"), indent=2)
PY
SEEDS="runs/aps_circ_s1 runs/aps_circ_s2 runs/tips_paper_circ_s1 runs/tips_paper_circ_s2"
python evaluate.py $SEEDS --trials 5 | tee results_final/seeds_evaluate.txt
python tau_stats.py runs/tips_paper_circ_s1 runs/tips_paper_circ_s2 --out_dir results_final/tau_seeds
echo "=== Experiment 3 done."
