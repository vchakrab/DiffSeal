"""Step 1b: leakage tables of K possible databases per request (class candidates of Exp and Gum, see dseal/worlds.py).
Usage: python e1b_worlds.py <dataset> [K] -> results/worlds/<dataset>.pkl  {'W': [K x 2^z float32 per request], 't_exp', 't_gum', 'K'}"""
import os, pickle, sys, time
import numpy as np
import _common  # noqa: F401
from dseal.config import path
from dseal.model import Ctx, Request
from dseal import mechanisms as mech, worlds

name = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else worlds.K_DEFAULT
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb')); ctx = Ctx(name)
Ws, te, tg = [], [], []; t0 = time.time()
for i, q in enumerate(T['reqs']):
    rq = Request(ctx, q['r'], q['A'])
    Lmax = T['tabs_max'][q['key']]
    pre = mech.prefixes(mech.peel_order(Lmax, q['z']))
    W, t, tp = worlds.tables(ctx, rq, Lmax, K, pre)
    Ws.append(W); te.append(t - tp); tg.append(tp)
    if i % 20 == 0:
        print(name, i, f'{time.time() - t0:.0f}s', flush=True)
os.makedirs(path('results', 'worlds'), exist_ok=True)
pickle.dump(dict(W=Ws, t_exp=te, t_gum=tg, K=K), open(path('results', 'worlds', f'{name}.pkl'), 'wb'))
print('done', name, f'{time.time() - t0:.0f}s', 'worlds per request', float(np.mean([len(w) for w in Ws])), flush=True)
