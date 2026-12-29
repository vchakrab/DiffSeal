#!/bin/bash
# Replaces stage 3 of run_all_final.sh (Sigma rediscovery, hours) by the stored variants (2026-11-27): RDR discovery
# is not rerun. Waits until run_all_final.sh reaches stage 3, stops it, keeps the stored results/sigma_variants, then runs
# stage 5 (tables, numbers, figures) so every output is built from this run plus the stored Sigma variants.
cd "$(dirname "$0")"; root="$PWD"
if [ -x "$root/.venv/bin/python" ]; then export PATH="$root/.venv/bin:$PATH"; fi   # use ./.venv if present, else the active python
L=results/logs/run_all_final.log
until grep -q "=== .* 3. revision.sh" "$L" 2>/dev/null; do
  pgrep -f run_all_final.sh >/dev/null || { echo "run_all_final.sh ended before stage 3"; exit 1; }; sleep 10
done
pkill -f run_all_final.sh; pkill -f tools/revision.sh; pkill -f x_epsm.py; sleep 2
exec >> "$L" 2>&1
echo; echo "=== $(date '+%F %T') 3'. stage 3 stopped: stored Sigma variants in results/sigma_variants are used (not rediscovered)"
echo; echo "=== $(date '+%F %T') 5. tables, numbers, figures"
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
echo; echo "=== $(date '+%F %T') done; failed steps:"
awk -F, 'NR>1 && $4!=0' results/logs/runlog.csv
