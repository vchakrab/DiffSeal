#!/bin/bash
# Reproduces every number, table and figure of Sec. 6 and of the evaluation appendix (App. E) for the seven tables
# (results/screen/six.txt; the file keeps its name). Without rerunning any experiment: tools/reproduce_from_results.sh.
# Each step is logged by tools/run_logged.sh (results/logs/<step>_<table>.log, results/logs/runlog.csv).
# Inputs: the seven tables in data/raw/rd_*.csv (Rdatasets, unchanged), config.yaml (seeds, parameters).
# Steps 1-2 rebuild the base tables (about 15 minutes); skip them with `./reproduce.sh results` to start from results/raw.
cd "$(dirname "$0")"
SIX=$(cat results/screen/six.txt)
python -c "import numpy, pandas, scipy, matplotlib, yaml, sklearn, gurobipy" || { echo "Missing Python packages: pip install -r requirements.txt"; exit 1; }   # fail before any step runs
tools/db.sh start || exit 1                                              # 0. MySQL (config db:), Min solver check
tools/run_logged.sh six mysql_load 1800 python e0b_mysql_load.py || exit 1   #    D_<table> in MySQL, read back identical
( python -m pytest -q tests > results/logs/tests_min_ilp.log 2>&1 ) || { echo "Min ILP unit tests failed"; exit 1; }
if [ "$1" != "results" ]; then
  for d in $SIX; do
    [ -n "$SKIP_E0" ] || tools/run_logged.sh "$d" e0 3600 python e0_catalogs.py "${d%+}" "$d"  # 1. weighted RDRs (SKIP_E0=1: keep deps/)
    tools/run_logged.sh "$d" e1 3600 python e1_requests.py "$d"          # 2. requests; leakage of every mask on H_max and on D
    tools/run_logged.sh "$d" worlds 3600 python e1b_worlds.py "$d" 8     #    ... and on the K = 8 sampled databases
  done
fi
tools/run_logged.sh six check_mysql 1800 python check_mysql.py         #    H_D on MySQL == H_D in memory
tools/run_logged.sh six min_ilp 1800 python x_min_ilp.py                 #    Min: Gurobi ILP vs exhaustive search
for d in $SIX; do                                                        # 3. Min, Exp, Gum executed from scratch: times and checks.
  tools/run_logged.sh "$d" online 7200 python e6_online.py "$d"          #    Run alone: nothing else should use the machine.
done
for d in $SIX; do                                                        # 4. memory per request; binary thresholds (Exp. 8);
  tools/run_logged.sh "$d" space 3600 python x_space.py "$d"             #    checks of the theorems; attackers
  tools/run_logged.sh "$d" binary 600 python x_binary.py "$d"
  tools/run_logged.sh "$d" logodds 900 python x_logodds.py "$d"        #    log-odds pooling instead of the noisy-OR (Exp. 3)
  tools/run_logged.sh "$d" verify 3600 python x_verify.py "$d" 100 6
  tools/run_logged.sh "$d" attack 3600 python x_attack.py "$d"
done
tools/run_logged.sh six p1_results 3600 python p1_results.py             # 5. exact results for every setting -> paper/sub/data/
tools/run_logged.sh six p0_datasets 600 python p0_datasets.py            # 6. dataset tables, lists of RDRs
tools/run_logged.sh six measures 600 python x_measures.py                #    weights against g3, g3', lambda, tau, mu+ of the literature
tools/run_logged.sh six p2_tables 600 python p2_tables.py                #    tables, numbers.tex (with assertions), derived data
tools/run_logged.sh six epsm 600 python x_epsm.py                        # 7. Exp. 5: eps_m alone
tools/run_logged.sh six sigma 1800 bash ../tools/sigma_from_stored.sh    #    Exp. 11: stability to Sigma (stored variants;
                                                                         #    tools/revision.sh rediscovers them)
tools/run_logged.sh six holoclean 600 python x_holoclean_eval.py         #    Exp. 9: HoloClean, from its stored outputs
                                                                         #    (to rerun HoloClean itself: tools/holoclean/setup.sh)
tools/run_logged.sh six paired 600 python x_attack_paired.py             #    Exp. 9: comparison of the releases
tools/run_logged.sh six p2b 600 python p2b_revision.py                   #    tables and numbers of Exps. 5, 9, 11
( cd figures && ../tools/run_logged.sh six p3_figures 600 python ../figures/p3_figures.py )   # 8. figures
# 9. copy the generated numbers, tables and figures into the paper: tools/export_to_paper.sh <paper directory> --figures
