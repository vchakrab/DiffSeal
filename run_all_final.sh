#!/bin/bash
# Full from-scratch rerun (2026-11-27): no stored results are reused.
#   1. ./reproduce.sh            every experiment, including e0 (RDR discovery) and a fresh MySQL
#   2. HoloClean (Exp. 9)        x_holoclean.py + run_hc.py per table (instead of the stored HoloClean outputs)
#   3. tools/revision.sh         Sigma rediscovered for every variant (instead of results/sigma_variants)
#   4. results/sigma_variants/   filled from the fresh variants, so tools/sigma_from_stored.sh reads this run's data
#   5. steps 5-8 of reproduce.sh again, so every table, number and figure is built from the fresh outputs
# Log: results/logs/run_all_final.log; per step: results/logs/runlog.csv.
cd "$(dirname "$0")"; root="$PWD"
if [ -x "$root/.venv/bin/python" ]; then export PATH="$root/.venv/bin:$PATH"; fi   # use ./.venv if present, else the active python
mkdir -p results/logs; exec > >(tee -a results/logs/run_all_final.log) 2>&1
SIX=$(cat results/screen/six.txt); T3="rd_aerhealthinsurance+ rd_crimedatasetspoliceshootingstbldf+ rd_cardatagssvocab+"
HC="$root/hc_work"
stage() { echo; echo "=== $(date '+%F %T') $*"; }

stage "1. reproduce.sh (full)"; ./reproduce.sh

stage "2. HoloClean"
for d in $SIX; do
  tools/run_logged.sh "$d" hc_prepare 3600 python x_holoclean.py "$d"
  HOLOCLEAN_DIR="$HC/holoclean" PYTHONPATH="$HC/stubs" tools/run_logged.sh "$d" hc_run 14400 \
    arch -x86_64 "$HC/venv38/bin/python" "$root/tools/holoclean/run_hc.py" "$root/results/holoclean/$d"
done

stage "3. revision.sh (Sigma rediscovery, a few hours)"
tools/run_logged.sh six revision 36000 bash "$root/tools/revision.sh" "$root/variants"

stage "4. results/sigma_variants from the fresh variants"
for tag in lhs1 lhs3 zw0 zw90 zw99; do
  v="$root/variants/$tag/code"; s="$root/results/sigma_variants/$tag"; mkdir -p "$s/results"
  mkdir -p "$s/deps" "$s/results/raw"
  cp "$v/config.yaml" "$s/" && rsync -a "$v/deps/" "$s/deps/" && rsync -a "$v/results/raw/" "$s/results/raw/" || echo "MISSING variant $tag"
done

stage "5. tables, numbers, figures from the fresh outputs"
tools/run_logged.sh six p1_results 3600 python p1_results.py
tools/run_logged.sh six p0_datasets 600 python p0_datasets.py
tools/run_logged.sh six measures 600 python x_measures.py
tools/run_logged.sh six p2_tables 600 python p2_tables.py
tools/run_logged.sh six epsm 600 python x_epsm.py
tools/run_logged.sh six sigma 1800 bash ../tools/sigma_from_stored.sh
tools/run_logged.sh six holoclean 600 python x_holoclean_eval.py
tools/run_logged.sh six paired 600 python x_attack_paired.py
tools/run_logged.sh six p2b 600 python p2b_revision.py
( cd figures && ../tools/run_logged.sh six p3_figures 600 python ../figures/p3_figures.py )

stage "done; failed steps:"
awk -F, 'NR>1 && $4!=0' results/logs/runlog.csv
