"""Online phases of Exp and Gum as described in Sec. 5, computed from scratch for one request (used for the time
measurements and to check the distributions that the evaluation computes from stored tables).

Sampled databases: D with the hidden cells of the requester's tuple overwritten by values of other tuples. Their
hypergraphs are instantiated from one hash index per RDR (premise values -> number of tuples that can serve as
partner), built once per table; the requester's own tuple is removed from the count, so the result does not depend on
its hidden values.
"""
import math, time
import numpy as np
from .config import CFG
from .hypergraph import Hyper
from .model import Request
from . import mechanisms as mech
from .worlds import K_DEFAULT

TOL = 1e-12
now = time.perf_counter
pc = lambda M: bin(M).count('1')


def eps1(eps, delta):
    """Exponent eps_1 of the score (Def. 5.2)."""
    if delta <= 0:
        return eps
    d = delta / (1 - delta)
    return math.log((math.sqrt(1 + 4 * d * (1 + d) * math.exp(eps)) - 1) / (2 * d))


class Online:
    def __init__(self, ctx, K=K_DEFAULT):
        self.ctx, self.K, self._ix = ctx, K, {}
        t = now()
        for d in ctx.deps:
            self.index(d)
        self.t_index = now() - t

    def index(self, d):
        ctx = self.ctx
        if d['id'] not in self._ix:
            ok = ctx._ok(d)
            if d['X']:
                A = np.stack([ctx.codes[x] for x in d['X']], 1); okx = ok & (A >= 0).all(1)
                u, c = np.unique(A[okx], axis=0, return_counts=True)
                self._ix[d['id']] = {tuple(map(int, row)): int(n) for row, n in zip(u, c)}
            else:
                self._ix[d['id']] = int(ok.sum())
        return self._ix[d['id']]

    def exists(self, d, r, vals):
        """Is RDR d instantiated on tuple r when r's hidden cells hold `vals`?"""
        ctx = self.ctx
        val = lambda a: vals[a] if a in vals else int(ctx.codes[a][r])
        c = d['cond']
        if c and val(c[0]) != c[1]:
            return False
        okr = bool(ctx._ok(d)[r])
        if d['X']:
            key = tuple(val(x) for x in d['X'])
            if min(key) < 0:
                return False
            n = self.index(d).get(key, 0) - int(okr and all(int(ctx.codes[x][r]) == k for x, k in zip(d['X'], key)))
        else:
            n = self.index(d) - int(okr)
        return n >= 1

    def world_values(self, rq):
        """Hidden-cell values of the K sampled databases (the draws of worlds.tables: seeded by the request)."""
        ctx, r, A = self.ctx, rq.r, rq.A
        rng = np.random.default_rng([int(r), sum(map(ord, A)), 20261117])
        cells = [A] + list(rq.zone); others = np.delete(np.arange(ctx.n), r); out = []
        for k in range(self.K):
            if k % 2 == 0:
                s = int(others[rng.integers(len(others))]); out.append({x: int(ctx.codes[x][s]) for x in cells})
            else:
                out.append({x: int(ctx.codes[x][int(others[rng.integers(len(others))])]) for x in cells})
        return out

    def world_graph(self, rq, vals):
        return Hyper(rq.z + 1, rq._merge([(d, e) for d, e in zip(rq.deps, rq._e) if self.exists(d, rq.r, vals)]), rq.z)

    # ------------------------------------------------------------------------------------------------------ Gum
    def gum_candidates(self, rq, order=None, sampled=True, Mmin=None):
        """Steps of Gum (Alg. 1) that do not depend on L0: Min's mask, the one-pass order, the leakage of the candidates on
        H_max and, if sampled (needed only for delta > 0), on the K sampled databases. Returns a dict with the candidates
        and the time of each step."""
        z = rq.z; full = (1 << z) - 1; hm = {}
        def lh(M):
            if M not in hm:
                hm[M] = rq.Hmax.leakage(full & ~M)
            return hm[M]
        t = now(); Mmin = mech.min_mask(rq.Hmax, z) if Mmin is None else Mmin; t_min = now() - t
        t = now()
        if order is None:
            order = sorted(range(z), key=lambda c: (round(lh(1 << c) - lh(full & ~(1 << c)), 12), c))
        R = sorted(set(mech.prefixes(order)) | {Mmin})
        bound = {M: (0.0 if M == Mmin or M == full else lh(M)) for M in R}                # blocking masks leave no derivation
        t_order = now() - t
        t = now(); V = self.world_values(rq) if sampled else []; cand = []
        for vals in V:
            H = self.world_graph(rq, vals)
            cand.append({M: (0.0 if bound[M] == 0.0 else min(H.leakage(full & ~M), bound[M])) for M in R})
        return dict(R=R, Mmin=Mmin, bound=bound, cand=cand, t_min=t_min, t_order=t_order, t_worlds=now() - t, n_hmax=len(hm),
                    n_world=sum(1 for M in R if bound[M] > 0) * len(V))

    def gum_release(self, rq, F, eps, L0, delta, lam, rng=None):
        """Robust candidates, class candidates, weights and (with rng) one Gumbel-max sample. Returns
        (masks, probabilities, class candidates, uncertified class candidates, sample)."""
        full = (1 << rq.z) - 1
        S = {M for M in F['R'] if F['bound'][M] <= L0 + TOL}
        Mk = []
        for Wk in F['cand']:
            M = min((M for M, l in Wk.items() if M in S or l <= L0 + TOL), key=lambda M: (pc(M), Wk[M], M))
            Mk.append(None if M in S else M)
        LD = lambda M: min(rq.HD.leakage(full & ~M), F['bound'][M])
        return release(S, Mk, LD, eps, L0, delta, lam, rng)


def release(S, Mk, LD, eps, L0, delta, lam, rng=None):
    """Sampling distribution of Sec. 5.2 (score times e^{eps_1 u_D}). S: universally certified masks; Mk: class candidate per sampled database (None: a robust mask); LD(M): leakage on D."""
    m0 = min(pc(M) for M in S)
    w = {M: math.exp(-(pc(M) - m0) / lam) for M in S}; wS = sum(w.values())
    v = {}
    for M in Mk:
        if M is not None:
            v[M] = v.get(M, 0) + 1
    p = dict(w); unc = []
    if v and delta > 0:
        e1, d = eps1(eps, delta), delta / (1 - delta)
        for M, c in v.items():
            p[M] = d * math.exp(e1) * wS * c / sum(v.values())
            if LD(M) > L0 + TOL:
                p[M] *= math.exp(-e1); unc.append(M)
    Ms = sorted(p); pr = np.array([p[M] for M in Ms]); pr = pr / pr.sum()
    out = None
    if rng is not None:
        out = Ms[int(np.argmax(np.log(np.maximum(pr, 1e-300)) + rng.gumbel(size=len(pr))))]
    return Ms, pr, sorted(v) if delta > 0 else [], unc, out
