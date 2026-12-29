#!/bin/bash
# Regenerates every number, table and figure of the paper and of its full version from the stored results
# (results/raw, results/worlds, results/final, results/holoclean, results/sigma_variants), without rerunning the
# experiments. Takes a few minutes. Then copy them into the paper with tools/export_to_paper.sh <paper dir> --figures.
# Usage: tools/reproduce_from_results.sh
set -e
code="$(cd "$(dirname "$0")/.." && pwd)"; cd "$code/experiments"
python p1_results.py          # exact results of every setting            -> paper/sub/data/*.csv
python p0_datasets.py         # dataset tables, RDR lists                  -> paper/sub/data/{datasets,priors}.csv, rdrs/
python x_measures.py          # weights against the measures of the literature
python p2_tables.py           # tables of Sec. 6 and App. E, numbers.tex (with assertions)
python x_epsm.py              # Exp. 5: eps_m alone                        -> epsm.csv
bash ../tools/sigma_from_stored.sh   # Exp. 11: stability to Sigma        -> sigma.csv, sigma_cross_lhs2_vs_lhs3.csv
python x_holoclean_eval.py    # Exp. 9: HoloClean from its stored outputs -> holoclean.csv
python x_attack_paired.py     # Exp. 9: comparison of the releases        -> attack_paired.csv
python p2b_revision.py        # tables and numbers of the revision        -> numbers_rev.tex, T_attacks, A_*
cd "$code/figures" && python p3_figures.py   # every figure              -> paper/sub/figures/
echo "done: paper/sub/{data,tables,figures,numbers.tex,numbers_rev.tex}"
