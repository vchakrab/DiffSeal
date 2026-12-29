"""Sensitivity to the declared RDRs (revision of 2026-11-25). Reads the request tables results/raw/<t>.pkl and the
catalogs deps/<t>/ of one code tree (one setting of the RDR discovery) and writes, per table, the size of Sigma, of the
inference zone and of H_max, Min's mask, and the mask reduction of Exp and Gum in the strict setting (eps_m = 0,
delta = 0) at alpha in {1.1, 1.25, 1.6}. In the strict setting no sampled database is needed: a mechanism releases a
universally certified mask with probability proportional to e^{-|M|/lambda} (Def. 5.2).
Usage: python x_sigma_eval.py <tag> <table> ...   -> results/sigma_<tag>.csv"""
import pickle, sys
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal import mechanisms as mech
from dseal.names import nice

LAM, TOL = CFG['cal_lambda'], 1e-12
tag, tables = sys.argv[1], sys.argv[2:]


def strict_size(B, sz, L0):
    S = B <= L0 + TOL
    w = np.exp(-(sz[S] - sz[S].min()) / LAM)
    return float((w * sz[S]).sum() / w.sum())


rows = []
for t in tables:
    T = pickle.load(open(path('results', 'raw', f'{t}.pkl'), 'rb')); R = T['reqs']
    cat = pd.read_csv(path('deps', t, 'rdr_catalog.csv'))
    nmin = float(np.mean([q['nmin'] for q in R]))
    row = dict(tag=tag, name=nice(t), rdrs=len(cat), conditional=int((cat.source == 'conditional').sum()),
               max_premise=int(cat.lhs.astype(str).str.count(r'\|').max() + 1), weight_median=float(cat.w.median()),
               zone=float(np.mean([q['z'] for q in R])), min_mask=nmin, requests=len(R))
    for a in (1.1, 1.25, 1.6):
        e, g = [], []
        for q in R:
            z = q['z']; sz = mech.sizes_of(z); L0 = mech.L0_from_alphaL(a, q['P'])
            Lmax = T['tabs_max'][q['key']]; Lun = T['tabs_union'][q['key']]
            e.append(strict_size(Lmax, sz, L0))
            f = mech.gum_family(Lun, q['Mmin'], z); g.append(strict_size(Lun[f], sz[f], L0))
        row[f'MR_Exp_{a}'] = 100 * (1 - np.mean(e) / nmin); row[f'MR_Gum_{a}'] = 100 * (1 - np.mean(g) / nmin)
    rows.append(row); print(row, flush=True)
pd.DataFrame(rows).to_csv(path('results', f'sigma_{tag}.csv'), index=False)
