"""Step 1 (the only expensive step): process the deletion workload of one dataset.

For every request we build H_max and H_D, compute the dependency leakage of every candidate mask, time each online
phase, and record structural metrics. Everything the mechanisms can output is derived from these tables, so all
later experiments (step 2) are exact and cheap.

Usage: python e1_requests.py <dataset>     -> results/raw/<dataset>.pkl
"""
import os, pickle, sys, time
import numpy as np
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal.model import Ctx, Request, Robust
from dseal import mechanisms as mech, db
from dseal.hypergraph import Hyper, popcount

name = sys.argv[1]
W = dict(CFG['workload']); W['requests'] = int(sys.argv[2]) if len(sys.argv) > 2 else W['requests']
ctx = Ctx(name)
# Sigma+ ('<name>+') answers exactly the same requests as Sigma: same target attributes, same seeded draws
attrs = Ctx(name.rstrip('+')).workload_attrs() if name.endswith('+') else ctx.workload_attrs()
rng = np.random.default_rng(W['seed'])
ordrng = np.random.default_rng(W['seed'] + 1)

# storage engine for the update phase: MySQL table D_<table> (InnoDB, rid primary key); each update is rolled back
con = db.connect()


def timed_update(r, cells):
    return db.timed_update(con, ctx.table, r, cells)


tabs_max, tabs_rob, build_time, reqs, stats = {}, {}, {}, [], {}
t0 = time.time()
for i in range(W['requests']):
    A = attrs[rng.integers(len(attrs))]
    r = int(rng.integers(ctx.n))
    while ctx.codes[A][r] < 0:
        r = int(rng.integers(ctx.n))
    T = {}
    t = time.perf_counter(); q = Request(ctx, r, A); T['instantiate'] = time.perf_counter() - t
    z = q.z
    if z == 0:
        continue
    key = (A, tuple(q.zone), tuple(q.Hmax.edges))
    if key not in tabs_max:                                   # offline template, shared by requests on the same attribute
        t = time.perf_counter(); tabs_max[key] = mech.leak_table(q.Hmax, z, stats); build_time[key] = time.perf_counter() - t
        if any(d['cond'] for d in q.deps):                    # robust leakage: maximum over the possible databases
            P_ = ctx.P[A]
            lo = min(mech.split(a, sh, P_)[2] for a in CFG['alpha_grid'][1:] for sh in CFG['shares'])
            hi = (max(CFG['alpha_grid'] + CFG['grid_alphaL']) - 1) * P_ / (1 - P_)
            t = time.perf_counter()
            rb = Robust(q, total_budget=40000 if z <= 8 else 6000)
            tabs_rob[key] = np.minimum(rb.table(stats, lo, hi), tabs_max[key])
            build_time[key] += time.perf_counter() - t
        else:
            tabs_rob[key] = tabs_max[key]
    Lmax = tabs_rob[key]
    t = time.perf_counter(); Mmin = mech.min_mask(q.Hmax, z); T['min_model'] = time.perf_counter() - t
    detc = mech.det_candidates(Lmax, z)
    t = time.perf_counter(); LD = mech.leak_table(q.HD, z, stats); T['exp_model'] = time.perf_counter() - t
    t = time.perf_counter(); order = mech.gum_order(q.Hmax, z, 'score'); pre = mech.prefixes(order)
    _ = [q.HD.leakage(q.full & ~M) for M in pre]; T['gum_model'] = time.perf_counter() - t
    pre_rand = mech.prefixes(mech.gum_order(q.Hmax, z, 'random', ordrng))
    pre_zero = mech.prefixes(mech.gum_order(q.Hmax, z, 'zero'))
    cellnames = q.zone + [A]
    upd = lambda M: timed_update(r, [cellnames[c] for c in range(z) if (M >> c) & 1] + [A])
    T['update_min'] = upd(Mmin)
    T['update_typical'] = upd(pre[len(pre) // 2])
    # structural metrics (paper Table 2): density and inference paths before / after hiding
    VD = set()
    for pm, h, w in q.HD.edges:
        VD |= {c for c in range(z + 1) if (pm >> c) & 1} | {h}
    rho = len(q.HD.edges) / max(1, len(VD))
    rho_max = len(q.Hmax.edges) / (z + 1)
    paths_before = q.HD.n_derivations(q.full)                 # nothing hidden except c*
    paths_before_max = q.Hmax.n_derivations(q.full)
    paths_det = {k: q.HD.n_derivations(q.full & ~M) for k, M in enumerate(detc)}
    reqs.append(dict(r=r, A=A, P=ctx.P[A], z=z, n_attr=len(ctx.cols), key=key, Mmin=Mmin, nmin=popcount(Mmin),
                     detc=detc, detL=Lmax[detc], LD=LD, pre=pre, pre_rand=pre_rand, pre_zero=pre_zero, T=T,
                     nE_max=len(q.Hmax.edges), nE_D=len(q.HD.edges), rho=rho, rho_max=rho_max,
                     paths_before=paths_before, paths_before_max=paths_before_max, paths_det=paths_det))
    if i % 10 == 0:
        print(name, i, f'{time.time() - t0:.0f}s', 'templates', len(tabs_max), stats, flush=True)
con.close()
# Notation of the paper (Sec. 5.1): tabs_max holds the tight leakage L_tight(M) of every mask (TightLeakage; used by
# EMask), tabs_union the maximum leakage L_max(M), the leakage on the maximum hypergraph (MaxLeakage; used by GMask).
# The keys keep their historical names so that the stored results stay readable.
pickle.dump(dict(name=name, reqs=reqs, tabs_max=tabs_rob, tabs_union=tabs_max, build_time=build_time, stats=stats, attrs=attrs,
                 ndeps=len(ctx.deps), P=ctx.P, n=ctx.n, cols=ctx.cols),
            open(path('results', 'raw', f'{name}.pkl'), 'wb'))
print('done', name, f'{time.time() - t0:.0f}s', stats, flush=True)
