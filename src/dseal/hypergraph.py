"""Dependency hypergraphs over the target tuple's cells and the dependency leakage (paper Sec. 3, App. B.5).

Cells are the attributes of the target tuple t (the deletion scope is t's non-key cells); cells of other tuples are
always visible, so they only decide whether an instantiation exists. An RDR X -> A instantiated on t is a hyperedge
with head t.A and other cells t.X (and the condition cell t.B of a conditional RDR): if it is informative, it infers
its head once its other cells are known (Sec. 2.3). An edge is (bitmask of the other cells, head, weight).
"""
import numpy as np
from .config import CFG


def popcount(x):
    return bin(x).count('1')


class Hyper:
    """Directed hypergraph over cells 0..k-1; target cell index = tgt."""

    def __init__(self, k, edges, tgt, _sub=False):
        # edges: list of (premise_bitmask, head, weight)
        self.k = k
        self.edges = edges
        self.tgt = tgt
        ex = [e for e in edges if e[2] >= 1.0]
        self.exact = Hyper(k, ex, tgt, _sub=True) if (ex and not _sub) else None
        self.by_head = [[] for _ in range(k)]
        for i, (pm, h, w) in enumerate(edges):
            self.by_head[h].append(i)

    def closure(self, visible):
        known = visible
        changed = True
        while changed:
            changed = False
            for pm, h, w in self.edges:
                if not (known >> h) & 1 and (pm & known) == pm:
                    known |= 1 << h
                    changed = True
        return known

    def blocks(self, visible):
        return not (self.closure(visible) >> self.tgt) & 1

    def derivations(self, visible, budget=None):
        """Minimal derivations of tgt (Alg. 1, Der) as edge bitmasks.
        Raises Budget if more than `budget` partial combinations are generated."""
        budget = budget or CFG['leakage']['enum_budget']
        edges, by_head = self.edges, self.by_head
        memo = {}
        work = [0]

        def der(x, F):
            if (visible >> x) & 1:
                return [0]
            key = (x, F)
            if key in memo:
                return memo[key]
            F2 = F | (1 << x)
            T = []
            for ei in by_head[x]:
                pm = edges[ei][0]
                if pm & F2:
                    continue
                B = [1 << ei]
                masked = pm & ~visible
                y = 0
                while masked and B:
                    if masked & 1:
                        D = der(y, F2)
                        if not D:
                            B = []
                            break
                        work[0] += len(B) * len(D)
                        if work[0] > budget:
                            raise Budget()
                        B = [b | d for b in B for d in D]
                        if len(B) > 64:
                            B = minimal(B)
                    masked >>= 1
                    y += 1
                T.extend(B)
            res = minimal(T)
            memo[key] = res
            return res

        return der(self.tgt, 0)

    def best_derivation(self, visible, banned=0):
        """Max-product derivation tree (Knuth-style fixpoint); returns (edge-set bitmask, product) or None.
        Uses only edges not in `banned`; never uses tgt as a premise."""
        k, tgt = self.k, self.tgt
        best = [1.0 if (visible >> c) & 1 else 0.0 for c in range(k)]
        arg = [-1] * k
        changed = True
        while changed:
            changed = False
            for i, (pm, h, w) in enumerate(self.edges):
                if (banned >> i) & 1 or (visible >> h) & 1 or (pm >> tgt) & 1:
                    continue
                v = w
                x = pm
                c = 0
                while x and v > 0:
                    if x & 1:
                        v *= best[c]
                    x >>= 1
                    c += 1
                if v > best[h] + 1e-15:
                    best[h] = v
                    arg[h] = i
                    changed = True
        if best[tgt] <= 0:
            return None
        S, stack, seen = 0, [tgt], 0
        while stack:
            c = stack.pop()
            if (visible >> c) & 1 or (seen >> c) & 1:
                continue
            seen |= 1 << c
            i = arg[c]
            S |= 1 << i
            pm = self.edges[i][0]
            for y in range(k):
                if (pm >> y) & 1:
                    stack.append(y)
        ws = 1.0
        for i in range(len(self.edges)):
            if (S >> i) & 1:
                ws *= self.edges[i][2]
        return S, ws

    def disjoint_lower_bound(self, visible, rounds=12):
        """Noisy-OR over greedily chosen edge-disjoint derivations: a lower bound on the
        dependency inference probability (independent events), hence on L(M)."""
        banned, prod = 0, 1.0
        for _ in range(rounds):
            r = self.best_derivation(visible, banned)
            if r is None:
                break
            S, ws = r
            prod *= 1 - ws
            banned |= S
            if prod < 1e-12:
                break
        return 1 - prod

    def recursive_upper_bound(self, visible):
        """U(M) >= Pr_Sigma[c* inferred] without enumerating derivations:
        U(y|F) = 1 - prod_{e->y, prem(e) disjoint from F+y} (1 - w_e * min_{z in masked prem(e)} U(z|F+y)).
        Valid by Harris' inequality (complement events are decreasing) and because the edges into y
        are independent of whether their premises are derivable without y."""
        edges, by_head = self.edges, self.by_head
        memo = {}

        def U(y, F):
            if (visible >> y) & 1:
                return 1.0
            key = (y, F)
            if key in memo:
                return memo[key]
            F2 = F | (1 << y)
            prod = 1.0
            for ei in by_head[y]:
                pm, h, w = edges[ei]
                if pm & F2:
                    continue
                masked = pm & ~visible
                m = 1.0
                z = 0
                while masked and m > 0:
                    if masked & 1:
                        m = min(m, U(z, F2))
                    masked >>= 1
                    z += 1
                prod *= 1 - w * m
            memo[key] = 1 - prod
            return 1 - prod

        return U(self.tgt, 0)

    def leakage(self, visible, stats=None):
        memo = self.__dict__.setdefault('_lmemo', {})
        if visible not in memo:
            memo[visible] = self._leakage(visible, stats)
        return memo[visible]

    def _leakage(self, visible, stats=None):
        """Dependency leakage L(M) (Def. 3.3, noisy-OR over the minimal derivations; ComputeLeakage, App. B.5).
        Shortcuts, all conservative (never below L): a chain of exact edges gives 1; a blocking mask gives 0;
        a certified lower bound >= lb_cutoff gives 1; if enumeration exceeds its budget, the recursive bound U >= Pr_Sigma
        is used instead (counted in `stats`)."""
        hi = CFG['leakage']['lb_cutoff']
        # a chain of exact edges reaching tgt gives L = 1
        if self.exact is not None and not self.exact.blocks(visible):
            return 1.0
        if self.blocks(visible):
            return 0.0
        # if a certified lower bound already exceeds `hi`, report the trivial upper bound 1
        lb = self.disjoint_lower_bound(visible, rounds=8)
        if lb >= hi:
            if stats is not None:
                stats['lb_hi'] = stats.get('lb_hi', 0) + 1
            return 1.0
        if stats is not None:
            stats['enumerated'] = stats.get('enumerated', 0) + 1
        try:
            S = self.derivations(visible)
        except Budget:
            # enumeration too large: fall back to the recursive upper bound (still >= Pr_Sigma)
            if stats is not None:
                stats['fallback'] = stats.get('fallback', 0) + 1
            return self.recursive_upper_bound(visible)
        if not S:
            return 0.0
        w = [e[2] for e in self.edges]
        prod = 1.0
        for s in S:
            ws = 1.0
            i = 0
            while s:
                if s & 1:
                    ws *= w[i]
                s >>= 1
                i += 1
            prod *= (1 - ws)
            if prod == 0.0:
                break
        return 1 - prod

    def n_derivations(self, visible):
        """|Pi|: number of minimal derivations (inference paths) of the target under the visible set; -1 if > budget."""
        try:
            return len(self.derivations(visible))
        except Budget:
            return -1

    def exact_prob(self, visible):
        """Exact dependency inference probability by enumerating edge states (small graphs only)."""
        rel = [i for i, e in enumerate(self.edges)]
        m = len(rel)
        assert m <= 20
        tot = 0.0
        for st in range(1 << m):
            p = 1.0
            sub = []
            for j, i in enumerate(rel):
                w = self.edges[i][2]
                if (st >> j) & 1:
                    p *= w
                    sub.append(self.edges[i])
                else:
                    p *= 1 - w
            if p == 0:
                continue
            h = Hyper(self.k, sub, self.tgt)
            if not h.blocks(visible):
                tot += p
        return tot


class Budget(Exception):
    pass


def minimal(sets):
    sets = sorted(set(sets), key=popcount)
    out = []
    for s in sets:
        if not any((o & s) == o for o in out):
            out.append(s)
    return out


class Budget(Exception):
    pass


def minimal(sets):
    sets = sorted(set(sets), key=popcount)
    out = []
    for s in sets:
        if not any((o & s) == o for o in out):
            out.append(s)
    return out
