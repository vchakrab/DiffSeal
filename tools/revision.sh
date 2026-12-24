#!/bin/bash
# Experiments of the revision of 2026-11-25 (Exps. 5 and 11, App. E). Run from the repo root after ./reproduce.sh.
#   1. eps_m alone (x_epsm.py)                       -> paper/sub/data/epsm.csv
#   2. other declarations of Sigma on the three focus tables: a copy of code/ per setting with max_lhs and the
#      confidence of the weights changed, then discovery, requests and x_sigma_eval.py -> paper/sub/data/sigma.csv
#   3. masks certified under |X|<=2 checked against |X|<=3 (x_sigma_cross.py) -> paper/sub/data/sigma_cross_lhs2_vs_lhs3.csv
#   4. tables A_epsm, A_sigma and paper/sub/numbers_rev.tex (p2b_revision.py)
# Step 2 takes a few hours on one core . Usage: tools/revision.sh [work directory]
set -e
code="$(cd "$(dirname "$0")/.." && pwd)"; work="${1:-$code/variants}"; mkdir -p "$work"
T3="rd_aerhealthinsurance+ rd_crimedatasetspoliceshootingstbldf+ rd_cardatagssvocab+"
cd "$code/experiments" && python x_epsm.py

variant() {  # <tag> <max_lhs> <z of the weights>
  local root="$work/$1"
  if [ ! -d "$root" ]; then
    mkdir -p "$root/code" && rsync -a --exclude .mysql/ --exclude variants/ --exclude hc_work/ "$code/" "$root/code/"
    python - "$root/code/config.yaml" "$2" "$3" <<'PY'
import re, sys
p, mx, zw = sys.argv[1:]; s = open(p).read()
s = re.sub(r'max_lhs: \d+', f'max_lhs: {mx}', s); s = s.replace('  z: 1.959964', f'  z: 1.959964\n  z_weight: {zw}')
open(p, 'w').write(s)
PY
  fi
  (cd "$root/code/experiments" && for t in $T3; do python e0_catalogs.py ${t%+} $t && python e1_requests.py $t; done \
     && python x_sigma_eval.py $1 $T3)
}
variant base 2 1.959964; variant lhs1 1 1.959964; variant lhs3 3 1.959964
variant zw0 2 0; variant zw90 2 1.644854; variant zw99 2 2.575829
python - "$work" "$code/paper/sub/data/sigma.csv" <<'PY'
import sys, pandas as pd
w, out = sys.argv[1:]
pd.concat([pd.read_csv(f'{w}/{t}/code/results/sigma_{t}.csv') for t in ['base', 'lhs1', 'lhs3', 'zw0', 'zw90', 'zw99']]).to_csv(out, index=False)
PY
cd "$code/experiments" && python x_sigma_cross.py "$work/base/code" "$work/lhs3/code" lhs2_vs_lhs3 $T3

python p2b_revision.py
