#!/bin/bash
# Exp. 11 (stability to Sigma) from the stored variants, without rediscovering the RDRs: for each declaration of Sigma,
# results/sigma_variants/<tag>/ holds its config.yaml, its catalogs (deps/) and its request tables (results/raw/); the
# paper's own setting ("base") is the main tree. Recomputes paper/sub/data/sigma.csv and sigma_cross_lhs2_vs_lhs3.csv.
# Usage: tools/sigma_from_stored.sh        (a few minutes)
set -e
code="$(cd "$(dirname "$0")/.." && pwd)"; work="$(mktemp -d)"
T3="rd_aerhealthinsurance+ rd_crimedatasetspoliceshootingstbldf+ rd_cardatagssvocab+"
for tag in base lhs1 lhs3 zw0 zw90 zw99; do
  root="$work/$tag/code"; mkdir -p "$root/results" "$root/paper/sub/data"
  cp -r "$code/src" "$code/experiments" "$root/"
  if [ "$tag" = base ]; then src="$code"; else src="$code/results/sigma_variants/$tag"; fi
  cp "$src/config.yaml" "$root/"; ln -s "$src/deps" "$root/deps"; ln -s "$src/results/raw" "$root/results/raw"
  (cd "$root/experiments" && python x_sigma_eval.py "$tag" $T3 > /dev/null)
done
python - "$work" "$code/paper/sub/data/sigma.csv" <<'PY'
import sys, pandas as pd
w, out = sys.argv[1:]
pd.concat([pd.read_csv(f'{w}/{t}/code/results/sigma_{t}.csv') for t in ['base', 'lhs1', 'lhs3', 'zw0', 'zw90', 'zw99']]).to_csv(out, index=False)
PY
(cd "$code/experiments" && python x_sigma_cross.py "$work/base/code" "$work/lhs3/code" lhs2_vs_lhs3 $T3 > /dev/null)
rm -rf "$work"; echo "sigma.csv and sigma_cross_lhs2_vs_lhs3.csv rewritten"
