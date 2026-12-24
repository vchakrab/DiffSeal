"""HoloClean as a third attacker (Exp. 9, revision of 2026-11-25), step 1 of 3: the requests of Exp. 9 (same request
generator and seed, first requests on distinct tuples), one release per mechanism at alpha = 1.25 (eps_m = 0, delta = 0;
the masks of EMask and GMask are sampled from their output distributions), and the files that HoloClean reads:
  results/holoclean/<table>/clean.csv     the context: the request tuples and other tuples (at most n_context), values
                                          normalised as HoloClean normalises them (lower case, stripped)
  results/holoclean/<table>/dcs.txt       the unconditional RDRs of Sigma as denial constraints
  results/holoclean/<table>/releases.json per release: the hidden cells of every request and the deleted value
The first n_requests requests are attacked; the next n_calib requests serve only to calibrate HoloClean's probabilities.
Step 2: tools/holoclean/run_hc.py (Python 3.8, HoloClean, PostgreSQL). Step 3: x_holoclean_eval.py.
Usage: python x_holoclean.py <table> [n_requests=100] [n_calib=400] [n_context=2000]"""
import json, os, pickle, re, sys
import numpy as np, pandas as pd
import _common  # noqa
from dseal.config import CFG, path
from dseal.model import Ctx, Request
from dseal import mechanisms as mech

name = sys.argv[1]; NR = int(sys.argv[2]) if len(sys.argv) > 2 else 100
NC = int(sys.argv[3]) if len(sys.argv) > 3 else 400; NCTX = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
A_ = 1.25; LAM = CFG['cal_lambda']
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb')); ctx = Ctx(name); cols = ctx.cols
by_attr = {}
for q in T['reqs']:
    by_attr.setdefault(q['A'], dict(key=q['key'], Mmin=q['Mmin'], z=q['z']))
# the request generator of x_attack.py (same seed): the first requests on distinct tuples
rng = np.random.default_rng(CFG['workload']['seed'] + 41); attrs = T['attrs']; reqs, seen, used = [], set(), set()
while len(reqs) < NR + NC:
    A = attrs[rng.integers(len(attrs))]; r = int(rng.integers(ctx.n))
    if ctx.codes[A][r] < 0 or (r, A) in seen or A not in by_attr:
        continue
    seen.add((r, A))
    if r in used:
        continue
    used.add(r); reqs.append((r, A, list(Request(ctx, r, A).zone)))
dist = {}
for A, k in by_attr.items():
    z, key = k['z'], k['key']; sz = mech.sizes_of(z); ell, Lun = T['tabs_max'][key], T['tabs_union'][key]
    f = mech.gum_family(Lun, k['Mmin'], z); B = Lun[f].copy(); B[f == k['Mmin']] = 0.0
    L0 = mech.L0_from_alphaL(A_, ctx.P[A])
    pe = mech.cal_dist(ell, ell, sz, 0.0, L0, 0.0, LAM, np.zeros((0, 1 << z)))[0]
    pg = mech.cal_dist(B, B, sz[f], 0.0, L0, 0.0, LAM, np.zeros((0, len(f))))[0]
    dist[A] = dict(One=([0], [1.0]), Min=([int(k['Mmin'])], [1.0]), Exp=(list(range(1 << z)), pe.tolist()), Gum=([int(x) for x in f], pg.tolist()))
mrng = np.random.default_rng(7)
releases = {m: [] for m in ('One', 'Min', 'Exp', 'Gum')}
for i, (r, A, zone) in enumerate(reqs):
    for m in releases:
        Ms, ps = dist[A][m]; ps = np.asarray(ps) / np.sum(ps); M = int(Ms[mrng.choice(len(Ms), p=ps)])
        hidden = [A] + [zone[c] for c in range(len(zone)) if (M >> c) & 1]
        releases[m].append(dict(r=r, A=A, hidden=hidden, size=len(hidden) - 1, calib=i >= NR))
# context: the request tuples and other tuples, at most NCTX
others = np.setdiff1d(np.arange(ctx.n), np.array(sorted(used)))
ctx_rows = np.concatenate([np.array(sorted(used)), np.random.default_rng(3).permutation(others)[:max(0, NCTX - len(used))]])
san = lambda c: re.sub(r'[^a-z0-9]', '_', c.lower())
df = ctx.df[cols].iloc[ctx_rows].astype(str).copy(); df.columns = [san(c) for c in cols]
for c in df.columns:
    df[c] = df[c].str.strip().str.lower().replace({'nan': '', 'none': ''})
tid = {int(r): j for j, r in enumerate(ctx_rows)}
out = path('results', 'holoclean', name); os.makedirs(out, exist_ok=True)
df.to_csv(f'{out}/clean.csv', index=False)
cat = pd.read_csv(path('deps', name, 'rdr_catalog.csv'))
dcs = set()
for x in cat[cat.cond_attr.isna()].itertuples():
    lhs = [san(a) for a in str(x.lhs).split('|')]
    dcs.add('t1&t2&' + '&'.join(f'EQ(t1.{a},t2.{a})' for a in lhs) + f'&IQ(t1.{san(x.rhs)},t2.{san(x.rhs)})')
open(f'{out}/dcs.txt', 'w').write('\n'.join(sorted(dcs)) + '\n')
json.dump(dict(name=name, P={san(a): float(ctx.P[a]) for a in cols}, releases={m: [dict(tid=tid[d['r']], A=san(d['A']), hidden=[san(h) for h in d['hidden']], size=d['size'], calib=d['calib'],
           truth=df.iloc[tid[d['r']]][san(d['A'])]) for d in v] for m, v in releases.items()}), open(f'{out}/releases.json', 'w'))
print(name, 'context', len(df), 'requests', NR, 'calibration', NC, 'DCs', len(dcs), {m: float(np.mean([d['size'] for d in v[:NR]])) for m, v in releases.items()})
