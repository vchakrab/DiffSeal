"""Time per request of Min, Exp and Gum with fresh computations, and checks of the online algorithms.

Per request (fresh objects; only the hash indexes of the table are shared between requests), at alpha = 1.25, eps_m = 0:
  Min   instantiate H_max, smallest blocking mask, UPDATE
  Exp   offline (per target attribute, stored): table of the value-oblivious leakage ell for all 2^z masks.
        online, delta = 0 (default): instantiate, universally certified masks from the table, one sample, UPDATE
  Gum   online only (Alg. 1), delta = 0 (default): instantiate, Min's mask, one-pass order (2z leakage evaluations on
        H_max), leakage of the candidates on H_max, Gumbel-max, UPDATE
  ExpD, GumD   the same with delta = delta_ext > 0: in addition the leakage of the candidates (Exp: all masks) on the
        K sampled databases, the class candidates and their leakage on H_D
The UPDATE time is the stored time of the request (e1_requests.py).
Checks:
  dist   the output distribution of the online Gum equals the distribution that the evaluation computes from the stored
         tables (mechanisms.gum_tables), for alpha in {1.2, 1.4, 1.6} split with a share of 0, 25% and 75% for eps_m
         (delta = delta_ext): largest difference per request
  worlds the hypergraph of every sampled database equals the instantiation used to build the stored tables
  neighbors  on databases that differ from D in the hidden cells only (first 10 requests x 3), Gum's candidates,
         robust masks and class candidates are identical
Usage: python e6_online.py <dataset> -> results/final/online/<dataset>_req.csv, <dataset>_check.csv"""
import os, pickle, sys, time
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal.model import Ctx, Request
from dseal import mechanisms as mech, worlds
from dseal.online import Online, release, TOL

name = sys.argv[1]
DELTA, DEXT, LAM = CFG['delta_star'], CFG['delta_ext'], CFG['cal_lambda']
A0 = 1.25
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb')); assert worlds.attach(T, name)
ctx = Ctx(name); ON = Online(ctx); now = time.perf_counter
rng = np.random.default_rng(CFG['workload']['seed'] + 23)


def cold_graph_differs(rq, V):
    r, A, bad = rq.r, rq.A, 0
    saved = {x: ctx.codes[x][r] for x in V[0]}
    for vals in V:
        mine = sorted(ON.world_graph(rq, vals).edges)
        for x, v in vals.items():
            ctx.codes[x][r] = v
        old, mode = ctx._cache, ctx.mode; ctx._cache, ctx.mode = {}, 'memory'   # D edited in memory; MySQL holds the unedited D (fix 2026-11-27)
        try:
            q2 = Request(ctx, r, A)
            bad += not (q2.zone == rq.zone and q2.Hmax.edges == rq.Hmax.edges and sorted(q2.HD.edges) == mine)
        finally:
            for x, v in saved.items():
                ctx.codes[x][r] = v
            ctx._cache, ctx.mode = old, mode
    return bad


def signature(r, A, L0s):
    rq = Request(ctx, r, A); F = ON.gum_candidates(rq); out = [tuple(F['R'])]
    for L0 in L0s:
        Ms, pr, cc, unc, _ = ON.gum_release(rq, F, 0.2, L0, DEXT, LAM)
        S = tuple(M for M in F['R'] if F['bound'][M] <= L0 + TOL)
        Mk = tuple(sorted(min((M for M, l in Wk.items() if M in S or l <= L0 + TOL), key=lambda M: (bin(M).count('1'), Wk[M], M)) for Wk in F['cand']))
        out.append((S, Mk))
    return rq, out


rows, chk = [], dict(dataset=name, dist_tests=0, dist_differ=0, dist_maxdiff=0.0, worlds=0, worlds_differ=0, nb_tests=0, nb_differ=0)
t_all = time.time()
for i, q in enumerate(T['reqs']):
    r, A, z, P = q['r'], q['A'], q['z'], q['P']
    full = (1 << z) - 1; sz = mech.sizes_of(z); L0 = mech.L0_from_alphaL(A0, P)
    ellv = T['tabs_max'][q['key']]; upd = q['T']['update_typical']
    q['sz'] = sz; q['Lun'] = T['tabs_union'][q['key']]; q['LDraw'] = q['LD']
    base = dict(dataset=name, i=i, z=z, nmin=q['nmin'])
    # ------------------------------------------------------------------ Min
    t = now(); rq = Request(ctx, r, A); t_inst = now() - t
    t = now(); mech.min_mask(rq.Hmax, z); t_m = now() - t
    rows.append(dict(**base, mech='Min', t_inst=t_inst, t_cand=t_m, t_sampled=0.0, t_release=0.0, t_update=q['T']['update_min'], offline_s=0.0, n_hmax=0, n_sampled=0, n_D=0))
    # ------------------------------------------------------------------ Exp, delta = 0: lookup in the offline table
    t = now(); rq = Request(ctx, r, A); t_inst = now() - t
    t = now(); p = mech.cal_dist(ellv, ellv, sz, 0.0, L0, 0.0, LAM, np.zeros((0, 1 << z)))[0]; int(np.argmax(np.log(np.maximum(p, 1e-300)) + rng.gumbel(size=len(p))))
    rows.append(dict(**base, mech='Exp', t_inst=t_inst, t_cand=0.0, t_sampled=0.0, t_release=now() - t, t_update=upd, offline_s=T['build_time'][q['key']], n_hmax=0, n_sampled=0, n_D=0))
    # ------------------------------------------------------------------ Gum, delta = 0: no sampled databases
    t = now(); rq = Request(ctx, r, A); t_inst = now() - t
    F0 = ON.gum_candidates(rq, sampled=False)
    t = now(); ON.gum_release(rq, F0, 0.0, L0, 0.0, LAM, rng)
    rows.append(dict(**base, mech='Gum', t_inst=t_inst, t_cand=F0['t_min'] + F0['t_order'], t_sampled=0.0, t_release=now() - t, t_update=upd, offline_s=0.0,
                     n_hmax=F0['n_hmax'], n_sampled=0, n_D=0, t_minmask=F0['t_min'], n_cand=len(F0['R'])))
    # ------------------------------------------------------------------ Exp, delta > 0
    t = now(); rq = Request(ctx, r, A); t_inst = now() - t
    t = now(); V = ON.world_values(rq)
    W = np.stack([np.minimum(mech.leak_table(ON.world_graph(rq, vals), z), ellv) for vals in V]); t_w = now() - t
    t = now(); S = ellv <= L0 + TOL; prepW = mech.prep(W, sz); v = mech.class_weights(prepW, sz, S, L0); LDc = np.zeros(1 << z)
    for j in np.flatnonzero(v > 0):
        LDc[j] = min(rq.HD.leakage(full & ~int(j)), ellv[j])
    p = mech.cal_dist(LDc, ellv, sz, 0.0, L0, DEXT, LAM, prepW)[0]; int(np.argmax(np.log(np.maximum(p, 1e-300)) + rng.gumbel(size=len(p))))
    rows.append(dict(**base, mech='ExpD', t_inst=t_inst, t_cand=0.0, t_sampled=t_w, t_release=now() - t, t_update=upd, offline_s=T['build_time'][q['key']],
                     n_hmax=0, n_sampled=len(V) << z, n_D=int((v > 0).sum())))
    # ------------------------------------------------------------------ Gum, delta > 0
    t = now(); rq = Request(ctx, r, A); t_inst = now() - t
    F = ON.gum_candidates(rq)
    t = now(); Ms, pr, cc, unc, out = ON.gum_release(rq, F, 0.0, L0, DEXT, LAM, rng)
    rows.append(dict(**base, mech='GumD', t_inst=t_inst, t_cand=F['t_min'] + F['t_order'], t_sampled=F['t_worlds'], t_release=now() - t, t_update=upd, offline_s=0.0,
                     n_hmax=F['n_hmax'], n_sampled=F['n_world'], n_D=len(cc), t_minmask=F['t_min'], n_cand=len(F['R'])))
    # ------------------------------------------------------------------ checks
    chk['worlds'] += len(V); chk['worlds_differ'] += cold_graph_differs(rq, V)
    f, s, B, LDg, Wg = mech.gum_tables(q); pw = mech.prep(Wg, s)
    assert list(f) == F['R'], (i, list(f), F['R'])
    for a_ in (1.2, 1.4, 1.6):
        for sh_ in (0.0, 0.25, 0.75):
            e, _, l0 = mech.split(a_, sh_, P)
            ps = mech.cal_dist(LDg, B, s, e, l0, DEXT, LAM, pw)[0]
            Ms, pr, _, _, _ = ON.gum_release(rq, F, e, l0, DEXT, LAM)
            po = np.zeros(len(f)); po[[F['R'].index(M) for M in Ms]] = pr
            d = float(np.abs(po - ps).max()); chk['dist_tests'] += 1; chk['dist_differ'] += d > 1e-9; chk['dist_maxdiff'] = max(chk['dist_maxdiff'], d)
    if i % 20 == 0:
        print(name, i, f'{time.time() - t_all:.0f}s', flush=True)

# neighbor test
nrng = np.random.default_rng(CFG['workload']['seed'] + 19)
for q in T['reqs'][:10]:
    r, A, P = q['r'], q['A'], q['P']
    L0s = [mech.L0_from_alphaL(a, P) for a in (1.1, 1.25, 1.6)]
    rq, ref = signature(r, A, L0s)
    cells = [A] + list(rq.zone); saved = {x: ctx.codes[x][r] for x in cells}; others = np.delete(np.arange(ctx.n), r)
    for j in range(3):
        s_ = int(others[nrng.integers(len(others))]) if j else None
        for x in cells:                                                      # first: every hidden cell NULL; then another tuple's values
            ctx.codes[x][r] = -1 if s_ is None else ctx.codes[x][s_]
        old, oldix, mode = ctx._cache, ON._ix, ctx.mode; ctx._cache, ON._ix, ctx.mode = {}, {}, 'memory'   # D edited in memory; MySQL holds the unedited D (fix 2026-11-27)
        try:
            chk['nb_tests'] += 1; chk['nb_differ'] += signature(r, A, L0s)[1] != ref
        finally:
            for x, v in saved.items():
                ctx.codes[x][r] = v
            ctx._cache, ON._ix, ctx.mode = old, oldix, mode

df = pd.DataFrame(rows).fillna(0.0)
df['t_total'] = df.t_inst + df.t_cand + df.t_sampled + df.t_release + df.t_update
os.makedirs(path('results', 'final', 'online'), exist_ok=True)
df.to_csv(path('results', 'final', 'online', f'{name}_req.csv'), index=False)
pd.DataFrame([chk]).to_csv(path('results', 'final', 'online', f'{name}_check.csv'), index=False)
g = df.groupby('mech', sort=False)
print((1000 * g[['t_inst', 't_cand', 't_sampled', 't_release', 't_update', 't_total']].mean()).round(2).to_string())
print(g[['offline_s', 'n_hmax', 'n_sampled', 'n_D']].mean().round(2).to_string()); print(chk)
