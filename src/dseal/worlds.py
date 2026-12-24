"""Possible databases ("worlds") of a deletion request, for the class candidates of the mechanisms (Sec. 5.1).
A world replaces the hidden cells of the requester's tuple (c* and its inference zone) by other values and keeps every
other cell. The draw never reads the tuple's own hidden values: it is seeded by the request (tuple id, attribute) and
uses the other tuples only, so the worlds - and the candidates derived from them - are the same on every neighbor.
  donor worlds     the hidden cells take the values (nulls included) of a randomly chosen other tuple
  marginal worlds  every hidden cell takes the value (nulls included) of that column in an independently chosen other tuple
`tables(ctx, rq, Lmax, K)` returns the leakage of every mask of the zone on each world (float32, K x 2^z), capped by
the leakage on H_max, and the seconds spent."""
import os, pickle, time
import numpy as np
from .config import path
from . import mechanisms as mech
from .model import Request

K_DEFAULT = 8   # sampled databases per request (16 until the Dec 10 run)


def tables(ctx, rq, Lmax, K=K_DEFAULT, prefixes=None):
    r, A, z = rq.r, rq.A, rq.z
    rng = np.random.default_rng([int(r), sum(map(ord, A)), 20261117])
    cells = [A] + list(rq.zone); saved = {x: ctx.codes[x][r] for x in cells}
    others = np.delete(np.arange(ctx.n), r)
    out, t0, tpre = [], time.perf_counter(), 0.0
    for k in range(K):
        if k % 2 == 0:                                         # donor world
            s = int(others[rng.integers(len(others))]); vals = {x: int(ctx.codes[x][s]) for x in cells}
        else:                                                  # marginal world
            vals = {x: int(ctx.codes[x][int(others[rng.integers(len(others))])]) for x in cells}
        for x in cells:
            ctx.codes[x][r] = vals[x]
        old, mode = ctx._cache, ctx.mode; ctx._cache, ctx.mode = {}, 'memory'   # D edited in memory; MySQL holds the unedited D (fix 2026-11-27)
        try:
            q2 = Request(ctx, r, A)
            if q2.zone == rq.zone and q2.Hmax.edges == rq.Hmax.edges:
                if prefixes is not None:                       # cost of Gum's candidates only: the z + 1 prefixes
                    t = time.perf_counter(); [q2.HD.leakage(q2.full & ~int(M)) for M in prefixes]; tpre += time.perf_counter() - t
                    q2.HD.__dict__.pop('_lmemo', None)
                out.append(np.minimum(mech.leak_table(q2.HD, z), Lmax).astype(np.float32))
        finally:
            for x, v in saved.items():
                ctx.codes[x][r] = v
            ctx._cache, ctx.mode = old, mode
    W = np.stack(out) if out else np.zeros((0, 1 << z), dtype=np.float32)
    return W, time.perf_counter() - t0, tpre


def load(name):
    f = path('results', 'worlds', f'{name}.pkl')
    return pickle.load(open(f, 'rb')) if os.path.exists(f) else None


def attach(T, name):
    """Set q['W'] (K_DEFAULT x 2^z, float64, capped by the stored robust table) and q['Wall'] (every stored database, capped)
    on every request; False if no worlds file."""
    X = load(name)
    if X is None:
        return False
    for q, W in zip(T['reqs'], X['W']):
        assert len(W) >= K_DEFAULT, f'{name}: {len(W)} stored sampled databases, the mechanisms need K = {K_DEFAULT}'
        cap = T['tabs_max'][q['key']][None, :]
        q['Wall'] = np.minimum(W.astype(float), cap)            # every stored database (optimality lower bound, p1_results.py; = K_DEFAULT when e1b stores K_DEFAULT)
        q['Wraw'] = W[:K_DEFAULT].astype(float)                 # the mechanisms: the first K (= the draws of K sampled databases)
        q['W'] = np.minimum(q['Wraw'], cap)
    T['worlds'] = X
    return True
