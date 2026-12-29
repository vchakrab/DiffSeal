"""Per-dataset context (catalog, indexes, P) and per-request hypergraphs H_max and H_D (paper Defs. 3.1, 3.2)."""
import os, numpy as np, pandas as pd
from .config import CFG, path
from . import data, db, weights
from .hypergraph import Hyper


class Ctx:
    """Loads a dataset and its retained RDR catalog; builds hash indexes so that each binding is found in O(1)."""

    def __init__(self, name, catalog=None, df=None, instantiate=None):
        self.name = name
        # D lives in MySQL table D_<table> (config db:, loaded by e0b_mysql_load.py); H_D is instantiated there by
        # EXISTS queries. A caller-supplied frame (a modified D) has no table, so it is instantiated in memory.
        self.mode = 'memory' if df is not None else (instantiate or CFG['db']['instantiate'])
        self.table = name.rstrip('+')
        if self.mode == 'sql':
            self.con = db.connect()
            self.df = db.fetch(self.table, self.con)
            ref = data.load(name)
            if not (list(ref.columns) == list(self.df.columns) and ref.equals(self.df)):
                raise RuntimeError(f'MySQL table {db.table(self.table)} differs from data.load({name!r}); rerun e0b_mysql_load.py')
        else:
            self.df = data.load(name) if df is None else df
        cat = pd.read_csv(path('deps', name, 'rdr_catalog.csv')) if catalog is None else catalog.copy()
        cat = cat[cat.retained].reset_index(drop=True)
        cat['lhs'] = cat['lhs'].apply(lambda s: tuple(s.split('|')) if isinstance(s, str) and s else
                                      (tuple(s) if isinstance(s, (tuple, list)) else ()))
        if 'cond_attr' not in cat:
            cat['cond_attr'], cat['cond_code'] = '', -1
        cat['cond_attr'] = cat['cond_attr'].fillna('').astype(str)
        self.cat = cat
        self.C = weights.Coded(self.df)
        self.cols, self.codes, self.n = self.C.cols, self.C.codes, self.C.n
        self.deps, self._gid, self._cnt, self._cache = [], {}, {}, {}
        for i, row in cat.iterrows():
            cond = (row.cond_attr, int(row.cond_code)) if row.cond_attr else None
            # premise cells of t: the LHS and, for a conditional RDR (B = b, X -> A), the condition cell t.B
            prem = row.lhs + ((cond[0],) if cond and cond[0] not in row.lhs else ())
            d = dict(id=i, lhs=prem, rhs=row.rhs, w=float(row.w), cond=cond, X=row.lhs)
            if cond:   # the condition's value as stored in MySQL (codes are pd.factorize positions)
                d['condv'] = str(self.df[cond[0]].iloc[int(np.argmax(self.codes[cond[0]] == cond[1]))])
            self.deps.append(d)
            key = (row.lhs, cond)
            if key not in self._gid:
                g = weights.group_ids(self.C, row.lhs) if row.lhs else np.zeros(self.n, dtype=np.int64)
                if cond:
                    g = np.where(self.codes[cond[0]] == cond[1], g, -1)
                self._gid[key] = g
            d['key'] = key
            g = self._gid[key]
            ok = (g >= 0) & (self.codes[d['rhs']] >= 0)
            self._cnt[i] = np.bincount(g[ok], minlength=g.max() + 1)   # index: group -> #tuples with non-null head
        self.P = {c: self.C.P(c) for c in self.cols}
        if self.mode == 'sql':
            db.ensure_indexes(self.con, self.table, {d['lhs'] for d in self.deps})

    def instantiated(self, r, deps):
        """H_D: for each RDR in deps, does it hold on tuple r in D?  sql: one EXISTS query on MySQL; memory: indexes."""
        if self.mode == 'sql':
            return db.instantiated(self.con, self.table, r,
                                   [dict(X=d['X'], rhs=d['rhs'], cond=(d['cond'][0], d['condv']) if d['cond'] else None) for d in deps])
        return [self.exists(d, r) for d in deps]

    def exists_old(self, d, r):
        g = self._gid[d['key']][r]
        return g >= 0 and self._cnt[d['id']][g] >= 2

    def exists(self, d, r):
        """Is the RDR instantiated on tuple r in D (every predicate evaluated)?"""
        return self.exists_vis(d, r, None)

    def _ok(self, d):
        """Tuples that can serve as partner s: condition s.B = b holds and the head s.A is non-null."""
        k = ('ok', d['id'])
        if k not in self._cache:
            ok = self.codes[d['rhs']] >= 0
            if d['cond']:
                ok = ok & (self.codes[d['cond'][0]] == d['cond'][1])
            self._cache[k] = ok
        return self._cache[k]

    def _grp(self, Xv):
        k = ('g', Xv)
        if k not in self._cache:
            self._cache[k] = weights.group_ids(self.C, Xv)
        return self._cache[k]

    def _cnt_vis(self, d, Xv):
        k = ('c', d['id'], Xv)
        if k not in self._cache:
            ok = self._ok(d)
            if Xv:
                g = self._grp(Xv)
                self._cache[k] = np.bincount(g[ok & (g >= 0)], minlength=g.max() + 1)
            else:
                self._cache[k] = int(ok.sum())
        return self._cache[k]

    def exists_vis(self, d, r, vis, over=None):
        """Edge of RDR d on tuple r in the release hypergraph H_M(D) (optionB_design.md, Def. R).
        vis = set of r's attributes whose predicates are evaluated (cells outside M and c*); None = all (H_D);
        empty = none (H_max). Exists iff some tuple s != r has s.B = b, s.A non-null and s.X_j = r.X_j for every
        evaluated X_j, and r.B = b if r.B is evaluated. r's unevaluated cells enter only through [r is a partner],
        which is subtracted, so the result does not depend on them."""
        ev = (lambda a: True) if vis is None else (lambda a: a in vis)
        c = d['cond']
        if c and over and c[0] in over:               # hypothetical class of a revealed cell (-2: no listed constant)
            if over[c[0]] != c[1]:
                return False
        elif c and ev(c[0]) and self.codes[c[0]][r] != c[1]:
            return False
        Xv = tuple(x for x in d['X'] if ev(x))
        if Xv:
            g = self._grp(Xv)[r]
            if g < 0:                                   # an evaluated premise of r is NULL: matches nothing
                return False
            n = int(self._cnt_vis(d, Xv)[g])
        else:
            n = self._cnt_vis(d, Xv)
        n -= int(self._ok(d)[r])                        # r itself is never its own partner
        return n >= 1

    def heads(self):
        return sorted({d['rhs'] for d in self.deps}, key=self.cols.index)

    def workload_attrs(self):
        w = CFG['workload']
        return [a for a in self.heads() if w['P_min'] <= self.P[a] < w['P_max']]


class Request:
    """Deletion request for cell (r, A).
    H_max (Def. 3.1): the hyperedges of the relaxed instantiations (all predicates on r's cells treated as satisfied)
    that lead to c*; the inference zone = r's cells from which c* can be reached in H_max. Value-oblivious: r's values
    are never read.
    H_D (Def. 3.2): the hyperedges whose instantiation holds in D."""

    def __init__(self, ctx, r, A):
        self.ctx, self.r, self.A = ctx, r, A
        cols = ctx.cols
        deps = [d for d in ctx.deps if ctx.exists_vis(d, r, frozenset())]
        R, changed = {A}, True
        while changed:
            changed = False
            for d in deps:
                if d['rhs'] in R and not set(d['lhs']) <= R:
                    R |= set(d['lhs']); changed = True
        deps = [d for d in deps if d['rhs'] in R]
        self.zone = sorted(R - {A}, key=cols.index)
        self.z = len(self.zone)
        idx = {c: i for i, c in enumerate(self.zone)}
        idx[A] = self.z
        self.deps = deps
        self.idx = idx
        emax, ed, self.dep_ids = [], [], []
        inD = ctx.instantiated(r, deps)
        for d, ok in zip(deps, inD):
            pm = 0
            for a in d['lhs']:
                pm |= 1 << idx[a]
            e = (pm, idx[d['rhs']], d['w'])
            emax.append(e); self.dep_ids.append(d['id'])
            if ok:
                ed.append((d, e))
        self._e = emax
        self.HD = Hyper(self.z + 1, self._merge(ed), self.z)
        self.full = (1 << self.z) - 1
        self._HM = {}
        self.Hmax = self.HM(self.full)

    def _merge(self, items, vis=None):
        """Parallel edges (same premise cells, same head) come from the same predictor: the plurality of the head among
        the tuples that agree with t on every premise attribute. This holds for the plain RDR X + {B} -> A and its
        conditional slices (B = b, X -> A), and for the slices (B = b) of one X -> A for different b (which need
        different values of t.B, so at most one holds in any database). They are one inference event, so they form one
        edge whose weight is the largest of theirs (each weight bounds the predictor on a population containing t).
        Sound: every H_{D'} maps edge-wise and injectively into the result with weights no smaller (Lemma C)."""
        out, grp = [], {}
        for d, e in items:
            k = (e[0], e[1])
            if k in grp:
                j = grp[k]
                out[j] = (out[j][0], out[j][1], max(out[j][2], e[2]))
                continue
            grp[k] = len(out)
            out.append(e)
        return out

    def classes(self, c):
        """Value classes of zone cell c that decide edge existence: each constant b of a conditional RDR on it, and -2
        (any other value). Equality predicates on c are relaxed in the robust test, so they need no class."""
        a = self.zone[c]
        return sorted({d['cond'][1] for d in self.deps if d['cond'] and d['cond'][0] == a}) + [-2]

    def HMv(self, M, c, v):
        """Graph for mask M when zone cell c (not in M, revealed in this step) holds a value of class v: as H_M(D), but
        the conditional predicates on c are evaluated at v and its equality predicates are relaxed. For every value of
        c, H_{D'} of a database D' agreeing with D outside M_t is dominated by HMv(M, c, class of D'[c])."""
        key = (M, c, v)
        if key not in self._HM:
            a = self.zone[c]
            vis = frozenset(set(self.ctx.cols) - {self.zone[k] for k in range(self.z) if (M >> k) & 1} - {self.A, a})
            over = {a: v}
            items = [(d, e) for d, e in zip(self.deps, self._e) if self.ctx.exists_vis(d, self.r, vis, over)]
            self._HM[key] = Hyper(self.z + 1, self._merge(items, vis | {a}), self.z)
        return self._HM[key]

    def HM(self, M):
        """Release hypergraph H_M(D) for mask M (bitmask over the zone): predicates on r's cells outside M and c* are
        evaluated, those on M and c* relaxed; exclusive conditional edges merged (_merge). H_full = H_max (fact R1)."""
        if M not in self._HM:
            vis = frozenset(set(self.ctx.cols) - {self.zone[c] for c in range(self.z) if (M >> c) & 1} - {self.A})
            items = [(d, e) for d, e in zip(self.deps, self._e) if self.ctx.exists_vis(d, self.r, vis)]
            self._HM[M] = Hyper(self.z + 1, self._merge(items, vis), self.z)
        return self._HM[M]


# ---------------------------------------------------------------------------------------------------------------------
# Robust certification: certified on every database the adversary considers possible.
# A mask belongs to S if L(M, c*, D') <= L0 for every D' in C(D). The leakage on H_max is a sufficient test, but H_max
# holds, side by side, conditional RDRs that need different values of the same cell of t (t.B = b and t.B = b'), which
# no database satisfies together. Here the maximum over the values of the condition cells is taken instead: for each
# attribute B that carries constant conditions, either one constant b (the rules with condition B = b exist) or none.
# Equality predicates stay relaxed, so the graph of an assignment dominates H_{D'} of every D' with these values.
# ---------------------------------------------------------------------------------------------------------------------
class Robust:
    def __init__(self, q, budget=300, total_budget=40000):
        self.q, self.budget, self.total_budget, self.total = q, budget, total_budget, 0
        self.unc = [e for d, e in zip(q.deps, q._e) if not d['cond']]
        self.by = {}
        for d, e in zip(q.deps, q._e):
            if d['cond']:
                self.by.setdefault(d['cond'][0], {}).setdefault(d['cond'][1], []).append(e)
        self.cells = sorted(self.by, key=lambda B: -sum(len(v) for v in self.by[B].values()))
        self._g, self._ok, self._hy = {}, {}, {}
        # values of a condition cell with the same rules are one choice
        self.choices = {}
        for B, vals in self.by.items():
            seen = {}
            for b, es in vals.items():
                seen.setdefault(tuple(sorted(es)), b)
            self.choices[B] = list(seen.values()) + [None]

    def graph(self, kappa):
        """kappa: tuple of (B, b) for the assigned condition cells (b = None: no constant holds); others keep all."""
        if kappa not in self._g:
            k = dict(kappa)
            best = {}
            for pm, h, w in self.unc:
                best[(pm, h)] = max(best.get((pm, h), -1.0), w)
            for B, vals in self.by.items():
                use = vals.values() if B not in k else ([vals[k[B]]] if k[B] is not None else [])
                for es in use:
                    for pm, h, w in es:
                        best[(pm, h)] = max(best.get((pm, h), -1.0), w)
            ek = tuple(sorted((pm, h, w) for (pm, h), w in best.items()))
            if ek not in self._hy:
                self._hy[ek] = Hyper(self.q.z + 1, list(ek), self.q.z)
            self._g[kappa] = self._hy[ek]
        return self._g[kappa]

    def certified(self, M, L0, stats=None):
        """True iff the leakage of M is <= L0 for every assignment of the condition cells (False if the search budget
        is exhausted: conservative)."""
        key = (M, round(L0, 12))
        if key in self._ok:
            return self._ok[key]
        vis = self.q.full & ~M
        nodes = [0]

        def leak(kappa):
            return self.graph(kappa).leakage(vis, stats)

        def rec(kappa, rem):
            if leak(kappa) <= L0 + 1e-12:
                return True
            if not rem:
                return False
            none = kappa + tuple((B, None) for B in rem)
            if leak(tuple(sorted(none, key=str))) > L0 + 1e-12:
                return False                               # already violated with no constant on the open cells
            # branch on the open cell whose conditional rules matter most here
            gain = [(leak(tuple(sorted(kappa + ((B, None),), key=str))), B) for B in rem]
            lo, B = min(gain, key=lambda x: (x[0], str(x[1])))
            rest = tuple(x for x in rem if x != B)
            for b in list(self.by[B]) + [None]:
                nodes[0] += 1
                if nodes[0] > self.budget:
                    if stats is not None:
                        stats['robust_budget'] = stats.get('robust_budget', 0) + 1
                    return False
                if not rec(tuple(sorted(kappa + ((B, b),), key=str)), rest):
                    return False
            return True

        res = rec((), tuple(self.cells))
        self._ok[key] = res
        return res

    def leak(self, M, stats=None, lo=0.0, hi=1.0):
        """Robust leakage of M: the largest leakage over the assignments of the condition cells (branch and bound).
        If the search budget is exhausted, the leakage on H_max (an upper bound of it) is returned."""
        if M in self._ok:
            return self._ok[M]
        vis = self.q.full & ~M
        key = lambda k: tuple(sorted(k, key=str))
        ub0 = self.graph(()).leakage(vis, stats)
        best = [self.graph(key(tuple((B, None) for B in self.cells))).leakage(vis, stats)]
        nodes, out = [0], [False]

        def rec(kappa, rem, ub):
            if ub <= best[0] + 1e-12 or out[0]:
                return
            if not rem:
                best[0] = ub
                return
            _, _, B = min((self.graph(key(kappa + ((x, None),))).leakage(vis, stats), str(x), x) for x in rem)
            rest = tuple(x for x in rem if x != B)
            kids = []
            for b in self.choices[B]:
                k2 = key(kappa + ((B, b),))
                kids.append((self.graph(k2).leakage(vis, stats), k2))
            for u, k2 in sorted(kids, key=lambda x: -x[0]):
                nodes[0] += 1
                if nodes[0] > self.budget:
                    out[0] = True
                    return
                rec(k2, rest, u)

        # only thresholds in [lo, hi] are ever tested: outside this range the exact value does not matter
        if best[0] < ub0 - 1e-12 and ub0 > lo + 1e-12 and best[0] <= hi + 1e-12 and self.total < self.total_budget:
            rec((), tuple(self.cells), ub0)
            self.total += nodes[0]
        elif best[0] < ub0 - 1e-12:
            best[0] = ub0
        if out[0]:
            if stats is not None:
                stats['robust_budget'] = stats.get('robust_budget', 0) + 1
            best[0] = ub0
        self._ok[M] = best[0]
        return best[0]

    def table(self, stats=None, lo=0.0, hi=1.0):
        return np.array([self.leak(M, stats, lo, hi) for M in range(1 << self.q.z)])

    def det(self, L0, stats=None, union_first=None):
        """Smallest robustly certified mask (ties: smallest bitmask). The union test on H_max is tried first."""
        from itertools import combinations
        q = self.q
        for k in range(q.z + 1):
            for comb in combinations(range(q.z), k):
                M = sum(1 << c for c in comb)
                if q.Hmax.leakage(q.full & ~M, stats) <= L0 + 1e-12 or self.certified(M, L0, stats):
                    return M
        return q.full
