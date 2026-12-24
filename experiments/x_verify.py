"""Verification of the guarantees on real requests (no simulation of data; only the mechanism's own randomness and
the model's edge variables are sampled).

V1  Leakage bound (Thm. 4.2a): the dependency inference probability Pr_Sigma (exact if <= 18 edges, else Monte Carlo
    with 20,000 draws and a 99.9% Hoeffding margin) never exceeds the dependency leakage, on H_D, for Det's mask and
    for the masks Exp releases with probability >= 1%.
V2  Robust set S: every mask of S (robust leakage <= L0) is certified on the actual database and on every sampled
    neighbor (other values in c* and in a random subset of the tuple's zone cells).
V3  Masking privacy (Thms. 6.2, 6.3): max_M |ln Pr_D(M) - ln Pr_D'(M)| <= eps_m for Exp and Gum on the sampled neighbors;
    value-oblivious parts (zone, robust table) identical on neighbors.
V4  The value-dependent Det_D: share of neighbor pairs on which its mask differs (unbounded mask-pattern leakage).
A4  Mask-pattern attacker: the best distinguisher that sees only the mask has advantage TV(Pr_D, Pr_D') between D and
    a neighbor; masking privacy bounds it by (e^eps - 1) / (e^eps + 1). For Det_D it is 1 on every pair with different masks.
V5  Failure probability: delta_D <= delta on D and on every sampled neighbor.
Usage: python x_verify.py <dataset> [n_requests] [n_neighbors]   -> results/final/verify_<dataset>.csv
"""
import os, pickle, sys, time
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal.model import Ctx, Request
from dseal import mechanisms as mech, worlds
from dseal.hypergraph import Hyper

name = sys.argv[1]
NREQ = int(sys.argv[2]) if len(sys.argv) > 2 else 25
NNB = int(sys.argv[3]) if len(sys.argv) > 3 else 4
ZMAX = 10
DELTA, LAM = CFG['delta_ext'], CFG['cal_lambda']      # the checks use delta > 0; with delta = 0 no class candidate is released
POINTS = [(1.25, 0.0), (1.25, 0.5), (1.4, 0.25), (1.6, 0.25), (1.6, 0.5), (1.6, 1.0)]   # (alpha, share of ln alpha for eps_m): alpha <= 1.6, so alpha * P < 1
EXTRA = []
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb'))
assert worlds.attach(T, name), 'run e1b_worlds.py first'
ctx = Ctx(name)
rng = np.random.default_rng(7)


def pr_sigma(H, visible):
    """Dependency inference probability on H under `visible`: exact for small graphs, else Monte Carlo (mean, margin)."""
    m = len(H.edges)
    if m <= 18:
        return H.exact_prob(visible), 0.0
    n = 20000
    w = np.array([e[2] for e in H.edges])
    hit = 0
    for _ in range(n):
        on = rng.random(m) < w
        hit += not Hyper(H.k, [e for e, o in zip(H.edges, on) if o], H.tgt, _sub=True).blocks(visible)
    return hit / n, float(np.sqrt(np.log(2 / 0.001) / (2 * n)))


def smallest(L, sz, L0):
    ok = np.where(L <= L0 + 1e-12)[0]
    return int(ok[np.lexsort((ok, L[ok], sz[ok]))[0]])


def dists(LD, LDg, Lmax, sz, G, eps, L0, W):
    """Output distributions of Exp (all masks, bound ell) and Gum (its candidates G = (f, sizes, bound on H_max, sampled
    databases); LDg: leakage on the database capped by the leakage on H_max)."""
    pe = mech.cal_dist(LD, Lmax, sz, eps, L0, DELTA, LAM, W)[0]
    f, s, B, Wg = G
    pg = mech.cal_dist(LDg[f], B, s, eps, L0, DELTA, LAM, Wg)[0]
    return pe, pg


def maxlog(p, q):
    m = (p > 0) | (q > 0)
    if np.any((p[m] == 0) | (q[m] == 0)):
        return np.inf
    return float(np.max(np.abs(np.log(p[m]) - np.log(q[m]))))


c = dict(v1_n=0, v1_bad=0, v1_gap=0.0, v2_n=0, v2_bad=0, v3_n=0, v3_bad=0, v3_max_ratio=0.0, v3_struct_bad=0,
         v4_n=0, v4_diff=0, tv_n=0, tv_sum=0.0, tv_max=0.0, tv_max_valid=0.0, tv_bad=0, v5_n=0, v5_bad=0, v5_max=0.0, detD_fail_nb=0)
t0 = time.time()
done = 0
for qq in T['reqs']:
    if done >= NREQ:
        break
    z = qq['z']
    if z > ZMAX:
        continue
    done += 1
    r, A, P = qq['r'], qq['A'], qq['P']
    q = Request(ctx, r, A)
    assert q.z == z and tuple(q.Hmax.edges) == qq['key'][2], 'request does not match the stored template'
    Lmax = T['tabs_max'][qq['key']]
    sz = mech.sizes_of(z)
    LD = np.minimum(qq['LD'], Lmax)
    Lun = T['tabs_union'][qq['key']]
    qq['sz'] = sz; qq['Lun'] = Lun; qq['LDraw'] = qq['LD']
    gf, gs, gB, _, gW = mech.gum_tables(qq); G = (gf, gs, gB, gW); LDg = np.minimum(qq['LD'], Lun)
    # neighbors: other value in c*, other values in a random subset of the zone cells of the tuple
    nbs = []
    for _ in range(NNB):
        cells = [A] + [x for x in q.zone if rng.random() < 0.5]
        saved = {x: ctx.codes[x][r] for x in cells}
        for x in cells:
            dom = np.unique(ctx.codes[x][ctx.codes[x] >= 0]); alt = dom[dom != saved[x]]
            if len(alt):
                ctx.codes[x][r] = int(rng.choice(alt))
        old, mode = ctx._cache, ctx.mode; ctx._cache, ctx.mode = {}, 'memory'   # D edited in memory; MySQL holds the unedited D (fix 2026-11-27)
        try:
            q2 = Request(ctx, r, A)
            same = q2.zone == q.zone and q2.Hmax.edges == q.Hmax.edges
            LD2raw = mech.leak_table(q2.HD, z) if same else None
            LD2 = np.minimum(LD2raw, Lmax) if same else None
        finally:
            for x, v in saved.items():
                ctx.codes[x][r] = v
            ctx._cache, ctx.mode = old, mode
        c['v3_struct_bad'] += not same
        if same:
            nbs.append((LD2, np.minimum(LD2raw, Lun)))
    for a, share in POINTS + EXTRA:
        eps, aL, L0 = mech.split(a, share, P) if (a, share) in POINTS else (a, share, mech.L0_from_alphaL(share, P))
        S = Lmax <= L0 + 1e-12
        pe, pg = dists(LD, LDg, Lmax, sz, G, eps, L0, qq['W'])
        # V1 on the actual database
        Mdet = smallest(Lmax, sz, L0)
        for M in {Mdet} | {int(m) for m in np.where(pe >= 0.01)[0]}:
            p, marg = pr_sigma(q.HD, q.full & ~M)
            L = q.HD.leakage(q.full & ~M)
            c['v1_n'] += 1; c['v1_bad'] += p - marg > L + 1e-9; c['v1_gap'] += L - p
        # V2, V5 on D
        c['v2_n'] += int(S.sum()); c['v2_bad'] += int((LD[S] > L0 + 1e-12).sum())
        for pd_, LDx in [(pe, LD), (pg, LDg[gf])]:
            f = float(pd_ @ (LDx > L0 + 1e-12)); c['v5_n'] += 1; c['v5_bad'] += f > DELTA + 1e-9; c['v5_max'] = max(c['v5_max'], f)
        MdD = smallest(LD, sz, L0)
        for LD2, LD2g in nbs:
            c['v2_n'] += int(S.sum()); c['v2_bad'] += int((LD2[S] > L0 + 1e-12).sum())
            pe2, pg2 = dists(LD2, LD2g, Lmax, sz, G, eps, L0, qq['W'])
            for mname, p1, p2 in [('exp', pe, pe2), ('gum', pg, pg2)]:
                ml = maxlog(p1, p2)
                c['v3_n'] += 1; c['v3_bad'] += ml > eps + 1e-9; c[f'v3_n_{mname}'] = c.get(f'v3_n_{mname}', 0) + 1; c[f'v3_bad_{mname}'] = c.get(f'v3_bad_{mname}', 0) + int(ml > eps + 1e-9)
                c['v3_max_ratio'] = max(c['v3_max_ratio'], ml / eps if eps > 0 else (0.0 if ml == 0 else np.inf))
                # A4, the best mask-only distinguisher between D and the neighbor: advantage = total variation
                tv = 0.5 * float(np.abs(p1 - p2).sum())
                c['tv_n'] += 1; c['tv_sum'] += tv; c['tv_max'] = max(c['tv_max'], tv)
                if (a, share) in POINTS:                              # points with total alpha <= 1.6
                    c['tv_max_valid'] = max(c['tv_max_valid'], tv)
                c['tv_bad'] += tv > (np.exp(eps) - 1) / (np.exp(eps) + 1) + 1e-9
            for pd_, LDx in [(pe2, LD2), (pg2, LD2g[gf])]:
                f = float(pd_ @ (LDx > L0 + 1e-12)); c['v5_n'] += 1; c['v5_bad'] += f > DELTA + 1e-9; c['v5_max'] = max(c['v5_max'], f)
            c['v4_n'] += 1; c['v4_diff'] += smallest(LD2, sz, L0) != MdD
            c['detD_fail_nb'] += LD2[MdD] > L0 + 1e-12          # Det_D's mask for D would be uncertified on the neighbor
    if done % 5 == 0:
        print(name, done, f'{time.time() - t0:.0f}s', c, flush=True)
c['v1_gap'] = c['v1_gap'] / max(1, c['v1_n'])
c['tv_mean'] = c['tv_sum'] / max(1, c['tv_n'])
c['requests'] = done
pd.Series(c).to_csv(path('results', 'final', f'verify_{name}.csv'))
print('done', name, f'{time.time() - t0:.0f}s', c, flush=True)
