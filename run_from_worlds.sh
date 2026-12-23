#!/bin/bash
# Dec 10 run: K = 8 sampled databases everywhere (src/dseal/worlds.py K_DEFAULT, e1b_worlds.py "$d" 8):
# ExpD / GumD and the optimality lower bound.
# Final run after the in-memory instantiation fix (2026-11-27, src/dseal/worlds.py, experiments/e6_online.py,
# experiments/x_verify.py): everything from the sampled databases (worlds) onward. e0/e1 of this run are kept (not
# affected: they only instantiate the unedited D). Sigma variants: stored (results/sigma_variants), not rediscovered.
# Log: results/logs/run_from_worlds.log; steps: results/logs/runlog.csv (pre-fix steps: runlog_before_fix.csv).
cd "$(dirname "$0")"; root="$PWD"
if [ -x "$root/.venv/bin/python" ]; then export PATH="$root/.venv/bin:$PATH"; fi   # use ./.venv if present, else the active python
exec > >(tee -a results/logs/run_from_worlds.log) 2>&1
SIX=$(cat results/screen/six.txt); HC="$root/hc_work"
stage() { echo; echo "=== $(date '+%F %T') $*"; }
python -c "import numpy, pandas, scipy, matplotlib, yaml, sklearn, gurobipy" || { echo "missing packages"; exit 1; }

stage "0. MySQL, tests"
tools/db.sh start || exit 1
tools/run_logged.sh six mysql_load 1800 python e0b_mysql_load.py || exit 1
( python -m pytest -q tests > results/logs/tests_min_ilp.log 2>&1 ) || { echo "Min ILP unit tests failed"; exit 1; }

stage "1. sampled databases (worlds)"
for d in $SIX; do tools/run_logged.sh "$d" worlds 3600 python e1b_worlds.py "$d" 8; done
tools/run_logged.sh six check_mysql 1800 python check_mysql.py
tools/run_logged.sh six min_ilp 1800 python x_min_ilp.py

stage "2. online (timings; nothing else running)"
for d in $SIX; do tools/run_logged.sh "$d" online 7200 python e6_online.py "$d"; done

stage "3. space, binary, logodds, verify, attack"
for d in $SIX; do
  tools/run_logged.sh "$d" space 3600 python x_space.py "$d"
  tools/run_logged.sh "$d" binary 600 python x_binary.py "$d"
  tools/run_logged.sh "$d" logodds 900 python x_logodds.py "$d"
  tools/run_logged.sh "$d" verify 3600 python x_verify.py "$d" 100 6
  tools/run_logged.sh "$d" attack 3600 python x_attack.py "$d"
done

stage "4. HoloClean"
for d in $SIX; do
  tools/run_logged.sh "$d" hc_prepare 3600 python x_holoclean.py "$d"
  HOLOCLEAN_DIR="$HC/holoclean" PYTHONPATH="$HC/stubs" tools/run_logged.sh "$d" hc_run 14400 \
    arch -x86_64 "$HC/venv38/bin/python" "$root/tools/holoclean/run_hc.py" "$root/results/holoclean/$d"
done

stage "5. tables, numbers, figures (Sigma variants: stored in results/sigma_variants)"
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
