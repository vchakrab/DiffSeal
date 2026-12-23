"""Robustness of the pooling rule (Sec. 6, Exp. 3): the dependency leakage with log-odds pooling instead of the noisy-OR.

  noisy-OR (paper, Def. 3.3):  L = 1 - prod_S (1 - w_S) over the minimal derivations S of a mask
  log-odds pooling:            each derivation S alone raises the belief from P to b_S = P + (1 - P) w_S; the derivations
                               are pooled as independent evidence, logit(b) = logit(P) + sum_S [logit(b_S) - logit(P)],
                               and L_lo = (b - P) / (1 - P)
A mask is certified iff its leakage is at most L0 = (alpha - 1) P / (1 - P), as in the paper. L_lo equals L for a single
derivation and is never smaller (checked here for every evaluated mask), so it certifies fewer masks.
Unchanged: catalog, maximum hypergraph, TightLeakage (maximum over the conflict-free sub-hypergraphs), Exp and Gum in the
strict setting (eps_m = 0, delta = 0), Min, the requests of step 1.

Output: results/final/logodds_<dataset>.csv, one row per bound factor: expected mask size and mask reduction of Exp and Gum.
Usage: python x_logodds.py <dataset>"""
import math, pickle, sys, time
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal.model import Ctx, Request, Robust
from dseal import mechanisms as mech
from dseal.hypergraph import Hyper, Budget

name = sys.argv[1]
BUDGET = 150000                       # enumeration budget; beyond it a mask counts as uncertified (leakage 1)
STATE = dict(P=None, evaluated=0, beyond_budget=0, smaller=0)


def leakage_logodds(self, visible, stats=None):
    if self.exact is not None and not self.exact.blocks(visible):
        return 1.0
    if self.blocks(visible):
        return 0.0
    try:
        S = self.derivations(visible, budget=BUDGET)
    except Budget:
        STATE['beyond_budget'] += 1
        return 1.0
    if not S:
        return 0.0
    P = STATE['P']; w = [e[2] for e in self.edges]; lp = math.log(P / (1 - P)); tot, prod = lp, 1.0
    for s in S:
        ws, i = 1.0, 0
        while s:
            if s & 1:
                ws *= w[i]
            s >>= 1; i += 1
        b = P + (1 - P) * ws
        if b >= 1 - 1e-12:
            return 1.0
        tot += math.log(b / (1 - b)) - lp; prod *= 1 - ws
    b = 1 / (1 + math.exp(-tot)) if tot < 700 else 1.0
    L = min(1.0, max(0.0, (b - P) / (1 - P)))
    STATE['evaluated'] += 1; STATE['smaller'] += L < (1 - prod) - 1e-9          # never: log-odds pooling >= noisy-OR
    return L


Hyper._leakage = leakage_logodds
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb')); ctx = Ctx(name); LAM = CFG['cal_lambda']; t0 = time.time()
first = {}
for q in T['reqs']:
    first.setdefault(q['A'], q)
size = {}
for A, q0 in first.items():
    STATE['P'] = ctx.P[A]
    q = Request(ctx, q0['r'], A); z = q.z
    Lun = mech.leak_table(q.Hmax, z)
    if any(d['cond'] for d in q.deps):
        lo = min(mech.split(a, sh, ctx.P[A])[2] for a in CFG['alpha_grid'][1:] for sh in CFG['shares'])
        hi = (max(CFG['alpha_grid'] + CFG['grid_alphaL']) - 1) * ctx.P[A] / (1 - ctx.P[A])
        ell = np.minimum(Robust(q, total_budget=40000 if z <= 8 else 6000).table(None, lo, hi), Lun)
    else:
        ell = Lun
    sz = mech.sizes_of(z); f = mech.gum_family(Lun, q0['Mmin'], z); B = Lun[f].copy(); B[f == q0['Mmin']] = 0.0
    for a in CFG['alpha_grid']:
        L0 = mech.L0_from_alphaL(a, ctx.P[A])
        p = mech.cal_dist(ell, ell, sz, 0.0, L0, 0.0, LAM, np.zeros((0, 1 << z)))[0]
        pg = mech.cal_dist(B, B, sz[f], 0.0, L0, 0.0, LAM, np.zeros((0, len(f))))[0]
        size[(A, a)] = (float((p * sz).sum()), float((pg * sz[f]).sum()))
assert STATE['smaller'] == 0, 'log-odds pooling gave a smaller leakage than the noisy-OR'
nmin = float(np.mean([q['nmin'] for q in T['reqs']])); rows = []
for a in CFG['alpha_grid']:
    e = float(np.mean([size[(q['A'], a)][0] for q in T['reqs']])); g = float(np.mean([size[(q['A'], a)][1] for q in T['reqs']]))
    rows.append(dict(dataset=name, alpha=a, min_mask=nmin, EM_exp=e, MR_exp=100 * (1 - e / nmin), EM_gum=g, MR_gum=100 * (1 - g / nmin),
                     masks_evaluated=STATE['evaluated'], beyond_budget=STATE['beyond_budget']))
pd.DataFrame(rows).to_csv(path('results', 'final', f'logodds_{name}.csv'), index=False)
print(f"done {name} {time.time() - t0:.0f}s leakage evaluations {STATE['evaluated']} beyond budget {STATE['beyond_budget']} smaller than noisy-OR {STATE['smaller']}", flush=True)
