"""Sensitivity (revision of 2026-11-25): masks certified with the RDRs of one discovery setting, checked against the RDRs
of another (e.g., |X| <= 2 against |X| <= 3). For each request of the certifying setting with the same request and zone
in the checking setting, the share of the released probability (strict setting) on masks whose leakage on D under the
checking RDRs exceeds L0, for Exp, Gum and Min's mask.
Usage: python x_sigma_cross.py <certifying code root> <checking code root> <tag> <tables...> -> paper/sub/data/sigma_cross_<tag>.csv"""
import pickle, sys
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal import mechanisms as mech
from dseal.names import nice

LAM, TOL = CFG['cal_lambda'], 1e-12


def strict_p(B, sz, L0):
    S = B <= L0 + TOL; w = np.where(S, np.exp(-(sz - sz[S].min()) / LAM), 0.0); return w / w.sum()


cert, check, tag, tables = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
rows = []
for t in tables:
    A = pickle.load(open(f'{cert}/results/raw/{t}.pkl', 'rb')); B = pickle.load(open(f'{check}/results/raw/{t}.pkl', 'rb'))
    idx = {(q['r'], q['A']): q for q in B['reqs']}
    for a in (1.1, 1.25, 1.6):
        ex, gm, mn = [], [], []
        for q in A['reqs']:
            q2 = idx.get((q['r'], q['A']))
            if q2 is None or q2['key'][1] != q['key'][1]:
                continue
            z = q['z']; sz = mech.sizes_of(z); L0 = mech.L0_from_alphaL(a, q['P'])
            LD2 = np.minimum(q2['LD'], B['tabs_max'][q2['key']])
            ex.append(float(strict_p(A['tabs_max'][q['key']], sz, L0) @ (LD2 > L0 + TOL)))
            Lun = A['tabs_union'][q['key']]; f = mech.gum_family(Lun, q['Mmin'], z)
            gm.append(float(strict_p(Lun[f], sz[f], L0) @ (LD2[f] > L0 + TOL)))
            mn.append(float(LD2[int(q['Mmin'])] > L0 + TOL))
        rows.append(dict(tag=tag, name=nice(t), alpha=a, requests=len(ex), above_Exp=100 * np.mean(ex), above_Gum=100 * np.mean(gm), above_Min=100 * np.mean(mn)))
D = pd.DataFrame(rows); D.to_csv(path('paper', 'sub', 'data', f'sigma_cross_{tag}.csv'), index=False); print(D.round(2).to_string())
