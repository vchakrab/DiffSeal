"""Memory per request of Min, Exp and Gum (Exp. 7), measured with tracemalloc at the setting of the time measurement
(alpha = 1.25, eps_m = 0). The algorithms run from scratch for every request, as in e6_online.py;
the table and its hash indexes are shared by all requests and are not counted.
  Min   instantiate H_max, smallest blocking mask
  Exp   delta = 0 (default): instantiate, universally certified masks from the offline table, one sample;
        offline_bytes: the stored bounds ell(M) of all 2^z masks of the request's target attribute (8 bytes each)
  Gum   delta = 0 (default): instantiate, Min's mask, one-pass order, candidates on H_max, Gumbel-max
  ExpD, GumD   delta = delta_ext > 0: in addition the leakage on the K sampled databases, class candidates, leakage on H_D
Per request and mechanism: peak_bytes = peak of the memory allocated while the request is answered: python_bytes
(tracemalloc) + gurobi_bytes (Gurobi's MaxMemUsed of the request's Min ILP, native memory that tracemalloc does not see;
Min, Gum and GumD solve it, Exp and ExpD do not; added 2026-11-27).
Run separately from e6_online.py: tracing slows the algorithms down, so no time is measured here.
A run that is interrupted resumes from results/final/space_<dataset>.partial.csv (written every 10 requests).
Usage: python x_space.py <dataset> -> results/final/space_<dataset>.csv"""
import gc, os, pickle, sys, tracemalloc
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal.model import Ctx, Request
from dseal import mechanisms as mech, worlds
from dseal.online import Online, TOL

name = sys.argv[1]
DEXT, LAM, A0 = CFG['delta_ext'], CFG['cal_lambda'], 1.25
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb')); assert worlds.attach(T, name)
ctx = Ctx(name); ON = Online(ctx)
rng = np.random.default_rng(CFG['workload']['seed'] + 29)


def run_min(q, L0):
    rq = Request(ctx, q['r'], q['A'])
    return mech.min_mask(rq.Hmax, rq.z)


def run_exp(q, L0):
    z = q['z']; full = (1 << z) - 1; sz = mech.sizes_of(z); ellv = T['tabs_max'][q['key']]
    rq = Request(ctx, q['r'], q['A'])
    W = np.stack([np.minimum(mech.leak_table(ON.world_graph(rq, vals), z), ellv) for vals in ON.world_values(rq)])
    S = ellv <= L0 + TOL; prepW = mech.prep(W, sz); v = mech.class_weights(prepW, sz, S, L0); LDc = np.zeros(1 << z)
    for j in np.flatnonzero(v > 0):
        LDc[j] = min(rq.HD.leakage(full & ~int(j)), ellv[j])
    p = mech.cal_dist(LDc, ellv, sz, 0.0, L0, DEXT, LAM, prepW)[0]
    return int(np.argmax(np.log(np.maximum(p, 1e-300)) + rng.gumbel(size=len(p))))


def run_gum(q, L0):
    rq = Request(ctx, q['r'], q['A'])
    F = ON.gum_candidates(rq)
    return ON.gum_release(rq, F, 0.0, L0, DEXT, LAM, rng)[4]


def run_exp0(q, L0):
    z = q['z']; sz = mech.sizes_of(z); ellv = T['tabs_max'][q['key']]
    rq = Request(ctx, q['r'], q['A'])
    p = mech.cal_dist(ellv, ellv, sz, 0.0, L0, 0.0, LAM, np.zeros((0, 1 << z)))[0]
    return int(np.argmax(np.log(np.maximum(p, 1e-300)) + rng.gumbel(size=len(p))))


def run_gum0(q, L0):
    rq = Request(ctx, q['r'], q['A'])
    F = ON.gum_candidates(rq, sampled=False)
    return ON.gum_release(rq, F, 0.0, L0, 0.0, LAM, rng)[4]


for q in T['reqs'][:3]:                                       # warm-up: imports, hash indexes and caches of the table
    for f in (run_min, run_exp0, run_gum0, run_exp, run_gum):
        f(q, mech.L0_from_alphaL(A0, q['P']))
part = path('results', 'final', f'space_{name}.partial.csv')
rows = pd.read_csv(part).to_dict('records') if os.path.exists(part) else []
done = {r['i'] for r in rows}
for i, q in enumerate(T['reqs']):
    if i in done:
        continue
    L0 = mech.L0_from_alphaL(A0, q['P'])
    for m, f in (('Min', run_min), ('Exp', run_exp0), ('Gum', run_gum0), ('ExpD', run_exp), ('GumD', run_gum)):
        gc.collect(); mech._GRB['mem_gb'] = 0.0
        tracemalloc.start(); f(q, L0); peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        grb = int(round(mech._GRB['mem_gb'] * 2 ** 30))      # Gurobi's native peak of the request (Min's ILP; Gum calls Min), added to the peak
        rows.append(dict(dataset=name, i=i, z=q['z'], mech=m, peak_bytes=peak + grb, python_bytes=peak, gurobi_bytes=grb,
                         offline_bytes=int(T['tabs_max'][q['key']].nbytes) if m in ('Exp', 'ExpD') else 0))
    if i % 10 == 9:
        pd.DataFrame(rows).to_csv(part, index=False)
df = pd.DataFrame(rows); df.to_csv(path('results', 'final', f'space_{name}.csv'), index=False)
if os.path.exists(part):
    os.remove(part)
print(name); print((df.groupby('mech', sort=False)[['peak_bytes', 'offline_bytes']].mean() / 1024).round(1).to_string())
