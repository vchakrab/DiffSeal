"""Binary dependencies: what a deterministic deletion gets from the same weighted RDRs if it must treat every
dependency as either exact or absent.

A threshold theta turns the weighted catalog into a binary one: rules with weight >= theta are enforced as if exact,
the others are ignored. Seal on this catalog deletes the smallest mask that blocks every chain of the kept rules in
H_max (value-oblivious, like Min; theta = 0 is Min). The ignored rules are still in the data, so the released mask is
scored under the full weighted catalog: its dependency leakage L(D, M) on the actual database, and whether it is
certified for a bound factor alpha (L(D, M) <= L0, with the whole budget on the dependencies as in Exp. 1).

Per request and threshold: mask size, leakage on D, the bound factor that the mask needs,
alpha_req = (P + (1 - P) L(D, M)) / P, and certification at each alpha of ALPHAS.
Usage: python x_binary.py <dataset>   -> results/final/binary_<dataset>.csv
"""
import pickle, sys
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import path
from dseal import mechanisms as mech
from dseal.hypergraph import Hyper, popcount

name = sys.argv[1]
THETAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
ALPHAS = [1.1, 1.25, 1.6]
TOL = 1e-12
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb'))
rows, cache = [], {}
for i, q in enumerate(T['reqs']):
    z, P, edges = q['z'], q['P'], q['key'][2]
    for th in THETAS:
        k = (q['key'], th)
        if k not in cache:                                   # the mask depends only on H_max, i.e. on the target attribute
            kept = [e for e in edges if e[2] >= th]
            cache[k] = (mech.min_mask(Hyper(z + 1, kept, z), z), len(kept))
        M, nkept = cache[k]
        L = float(q['LD'][M])
        r = dict(dataset=name, i=i, A=q['A'], P=P, theta=th, size=popcount(M), nmin=q['nmin'], rules_kept=nkept, rules=len(edges),
                 leak=L, alpha_req=(P + (1 - P) * L) / P)
        for a in ALPHAS:
            r[f'unc_{a:g}'] = float(L > mech.L0_from_alphaL(a, P) + TOL)
        rows.append(r)
    assert cache[(q['key'], 0.0)][0] == q['Mmin'], 'theta = 0 must give the mask of Min'
df = pd.DataFrame(rows)
df.to_csv(path('results', 'final', f'binary_{name}.csv'), index=False)
g = df.groupby('theta')
print(name)
print(pd.DataFrame(dict(MR=100 * (1 - g['size'].mean() / g.nmin.mean()), leak=g.leak.mean(), alpha_req_max=g.alpha_req.max(),
                        **{f'unc_{a:g}': 100 * g[f'unc_{a:g}'].mean() for a in ALPHAS})).round(2).to_string())
