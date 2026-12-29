"""Exp. 5b (revision of 2026-11-25): the effect of eps_m alone. alpha_L (hence L0) is fixed, delta = delta_ext, and eps_m
varies; alpha = e^{eps_m} alpha_L therefore grows with eps_m. Exact over the output distribution of Exp and Gum, from the
stored leakage tables (results/raw, results/worlds); no new run of the mechanisms.
Writes paper/sub/data/epsm.csv.  Usage: python x_epsm.py"""
import os, pickle
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal import mechanisms as mech, worlds
from dseal.names import nice

LAM, DEXT, TOL = CFG['cal_lambda'], CFG['delta_ext'], 1e-12
SIX = [l.strip() for l in open(path('results', 'screen', 'six.txt')) if l.strip()]
OUT = path('paper', 'sub', 'data')
ALPHAL = [1.1, 1.25, 1.6]; EPS = [0.0, 0.05, 0.1, 0.2, float(np.log(1.6)), 1.0, 2.0]


def load(name):
    T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb')); assert worlds.attach(T, name)
    for q in T['reqs']:
        z = q['z']; q['sz'] = mech.sizes_of(z); q['Lmax'] = T['tabs_max'][q['key']]; q['Lun'] = T['tabs_union'][q['key']]
        q['LDraw'] = q['LD']; q['LDe'] = np.minimum(q['LD'], q['Lmax'])
        fam = dict(Exp=(np.arange(1 << z), q['sz'], q['Lmax'], q['LDe'], q['W']), Gum=mech.gum_tables(q))
        q['fam'] = {k: v + (mech.prep(v[4], v[1]),) for k, v in fam.items()}
    return T


rows = []
for name in SIX:
    R = load(name)['reqs']; nmin = float(np.mean([q['nmin'] for q in R]))
    nm_ = np.array([q['nmin'] for q in R], float); bidx = np.random.default_rng(20261123).integers(0, len(R), (2000, len(R)))
    for aL in ALPHAL:
        for m in ('Exp', 'Gum'):
            base = None
            for e in EPS:
                st = []
                for q in R:
                    f, s, B, LD, W, pw = q['fam'][m]
                    p = mech.cal_dist(LD, B, s, e, mech.L0_from_alphaL(aL, q['P']), DEXT, LAM, pw)[0]
                    st.append((float(p @ s), float(p @ (LD > mech.L0_from_alphaL(aL, q['P']) + TOL))))
                st = np.array(st); x = st[:, 0]
                bs = 100 * (1 - x[bidx].mean(1) / nm_[bidx].mean(1))
                rows.append(dict(name=nice(name), mech=m, alpha_L=aL, eps_m=e, delta=DEXT, MR=100 * (1 - x.mean() / nmin),
                                 MR_lo=float(np.percentile(bs, 2.5)), MR_hi=float(np.percentile(bs, 97.5)), fail_max=float(st[:, 1].max())))
    print('done', name, flush=True)
E = pd.DataFrame(rows); E.to_csv(f'{OUT}/epsm.csv', index=False)
g = E.groupby(['name', 'mech', 'alpha_L']).MR
mono = E.sort_values('eps_m').groupby(['name', 'mech', 'alpha_L']).MR.apply(lambda s: bool((np.diff(s.values) >= -1e-9).all()))
print('monotone in eps_m on every (table, mech, alpha_L):', bool(mono.all()))
print(E.pivot_table(index=['name', 'mech', 'alpha_L'], columns='eps_m', values='MR').round(1).to_string())
