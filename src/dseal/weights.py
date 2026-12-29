"""Weighted RDR catalog and the baseline P (paper Sec. 6.1, App. E.1).

RDRs.  A rule X -> A (|X| <= 2) predicts the head t.A of a tuple t from t.X: the most frequent value of A among the
other tuples s with s.X = t.X. It applies to t (is instantiated on t) whenever such a tuple s exists. Every attribute
is tried as head, so each inference direction is a rule of its own, with its own weight (Sec. 2.1).

Weight (Sec. 6.1, App. E.1).
  p1 = leave-one-out accuracy of the prediction over the tuples that have a partner (ties broken uniformly),
  p0 = average relative frequency, in the whole table, of the predicted values (the accuracy of the same predictions
       if X carried no information: the chance level),
  w  = (p1 - p0) / (1 - p0): the gain of the prediction beyond chance.
In the terms of dependency discovery: without the leave-one-out, p1 is g3 (Kivinen and Mannila 1995), the largest share
of tuples on which X -> A holds exactly; the normalization by the chance level is that of the certainty factor
(Berzal et al. 2002) and of the proportional reduction in error (Goodman and Kruskal 1954); it is Cohen's kappa
(1960) between the predicted and the actual value, with p_o = p1 and p_e = p0. It corrects g3 for the
skew of A as tau and mu+ do (Piatetsky-Shapiro and Matheus 1993; Parciak et al. 2024). experiments/x_measures.py
compares the weights of the catalogs with g3, g3', lambda, tau and mu+.
Conservative estimate (Sec. 2.6: an underestimated weight would understate leakage):
  w_hat = (UCB(p1) - LCB(p0)) / (1 - LCB(p0)),  Wilson bounds at 95%;  w_hat = 1 if every prediction is correct.
Retention.  Keep X -> A iff its support n_E (tuples with a partner) is >= max(nE_min_abs, nE_min_frac * n) and
  LCB(p1) - UCB(p0) > gamma_frac * (1 - UCB(p0))           (gamma_frac = 0: the gain is significant at 95%);
a rule with two attributes in X must clear the same test against the accuracy of each of its one-attribute rules.
A rule without counted tuples has n_E = 0 and is dropped.

Baseline P (Sec. 2.4).  Background knowledge = the value frequencies of the target attribute; the best guess without
the database is its most frequent value, so P(A) = UCB of the frequency of that value (errs upward). P is computed
once per attribute, before any request. Since p0 <= P, P + (1 - P) w >= p1: the reference predictor of Sec. 2.4 is at
least as accurate as the rule.
"""
import numpy as np
import pandas as pd
from itertools import combinations
from .config import CFG

Z = CFG['weights']['z']
ZW = CFG['weights'].get('z_weight', Z)   # confidence of the weight bound (sensitivity, revision of 2026-11-25); retention keeps Z


def wilson(p, n, z=None):
    z = Z if z is None else z
    if n == 0:
        return 0.0, 1.0
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


class Coded:
    """Dictionary-encoded table: integer codes per column (-1 = null) and marginal frequencies."""

    def __init__(self, df):
        self.cols = list(df.columns)
        self.codes, self.freq = {}, {}
        for c in self.cols:
            codes, uniq = pd.factorize(df[c], use_na_sentinel=True)
            self.codes[c] = codes.astype(np.int64)
            cnt = np.bincount(codes[codes >= 0], minlength=len(uniq))
            self.freq[c] = cnt / max(1, cnt.sum())
        self.n = len(df)

    def P(self, a):
        nn = int((self.codes[a] >= 0).sum())
        return wilson(float(self.freq[a].max()), nn)[1]


def group_ids(C, X):
    """Group id per row for attribute set X (-1 if any attribute is null)."""
    g = np.zeros(C.n, dtype=np.int64)
    valid = np.ones(C.n, dtype=bool)
    for a in X:
        c = C.codes[a]
        valid &= c >= 0
        g = g * (int(c.max()) + 2) + (c + 1)
    _, gid = np.unique(g, return_inverse=True)
    gid = gid.astype(np.int64)
    gid[~valid] = -1
    return gid


def _pair_terms(C, A, gid, freq=None, with_a=False):
    """Per (group, A-value) pair: count c, leave-one-out plurality credit, partner flag and modal base rate.
    freq: base-rate frequencies of A's values (default: the marginal); with_a: also return the A-value of each pair."""
    a = C.codes[A]
    ok = (gid >= 0) & (a >= 0)
    g, a = gid[ok], a[ok]
    if len(g) == 0:
        return None
    K = int(a.max()) + 1
    uk, cnt = np.unique(g * K + a, return_counts=True)
    df = pd.DataFrame({'g': uk // K, 'a': uk % K, 'c': cnt}).sort_values(['g', 'c'], ascending=[True, False])
    grp = df.groupby('g')['c']
    m, max1 = grp.transform('sum').values, grp.transform('max').values
    c = df.c.values
    nmax1 = pd.Series(c == max1).groupby(df.g.values).transform('sum').values
    max2 = pd.Series(np.where(c < max1, c, 0)).groupby(df.g.values).transform('max').values
    nmax2 = pd.Series((c == max2) & (max2 > 0)).groupby(df.g.values).transform('sum').values
    sole = (c == max1) & (nmax1 == 1)
    credit = np.zeros(len(df))
    credit[sole & (c - 1 > max2)] = 1.0                       # t's value stays the strict plurality without t
    tie = sole & (c - 1 == max2) & (max2 > 0)
    credit[tie] = 1.0 / (1 + nmax2[tie])                      # tie broken uniformly
    inE = m >= 2                                               # t has at least one partner
    fr = (C.freq[A] if freq is None else freq)[df.a.values]
    modefr = pd.Series(np.where(c == max1, fr, np.nan)).groupby(df.g.values).transform('mean').values
    if with_a:
        return df.g.values, c * inE, c * credit * inE, c * modefr * inE, df.a.values
    return df.g.values, c * inE, c * credit * inE, c * modefr * inE


def afd_stats(C, X, A, gid):
    """Leave-one-out plurality accuracy p1, base rate p0 and premise support nE of X -> A."""
    t = _pair_terms(C, A, gid)
    if t is None:
        return dict(nE=0, p1=0.0, p0=0.0)
    _, e, s1, s0 = t
    nE = int(e.sum())
    if nE == 0:
        return dict(nE=0, p1=0.0, p0=0.0)
    return dict(nE=nE, p1=float(s1.sum() / nE), p0=float(s0.sum() / nE))


def afd_stats_by(C, A, gid, slice_of_group):
    """afd_stats of the same RDR restricted to each slice: slice_of_group[g] labels group g (e.g. the value b of the
    condition attribute). Returns {slice: dict(nE, p1, p0)}."""
    t = _pair_terms(C, A, gid)
    if t is None:
        return {}
    g, e, s1, s0 = t
    lab = slice_of_group[g]
    out = {}
    df = pd.DataFrame({'l': lab, 'e': e, 's1': s1, 's0': s0}).groupby('l').sum()
    for l, r in df.iterrows():
        if r.e > 0:
            out[int(l)] = dict(nE=int(r.e), p1=float(r.s1 / r.e), p0=float(r.s0 / r.e))
    return out


def weight(st):
    nE, p1, p0 = st['nE'], st['p1'], st['p0']
    l1, u1 = wilson(p1, nE)
    l0, u0 = wilson(p0, nE)
    wu1, wl0 = (u1, l0) if ZW == Z else (wilson(p1, nE, ZW)[1], wilson(p0, nE, ZW)[0])
    w = 1.0 if p1 >= 1.0 else (float(np.clip((wu1 - wl0) / (1 - wl0), 0, 1)) if wl0 < 1 else 0.0)
    return w, (l1, u1, l0, u0)


def build_catalog(df, gold_fds, gamma_frac):
    """Return the RDR catalog (all candidates, with a `retained` flag) and the coded table."""
    C = Coded(df)
    cols = C.cols
    nE_min = max(CFG['weights']['nE_min_abs'], int(CFG['weights']['nE_min_frac'] * C.n))
    gids = {}

    def gid(X):
        if X not in gids:
            gids[X] = group_ids(C, X)
        return gids[X]

    rows, single = [], {}

    def test(st, base_u0):
        _, (l1, u1, l0, u0) = weight(st)
        u = u0 if base_u0 is None else base_u0
        return (l1 - u) > gamma_frac * (1 - u)

    for A in cols:
        for B in cols:
            if A != B:
                single[(B, A)] = afd_stats(C, (B,), A, gid((B,)))
    for (B, A), st in single.items():
        w, _ = weight(st)
        rows.append(dict(lhs=(B,), rhs=A, **st, w=w, retained=bool(st['nE'] >= nE_min and test(st, None)), source='discovered'))
    stats = {((B,), A): st for (B, A), st in single.items()}
    for k in range(2, CFG['weights']['max_lhs'] + 1):          # premises of size 2 (paper) and, for the sensitivity runs, 3
        for A in cols:
            for X in combinations([c for c in cols if c != A], k):
                subs = [tuple(sorted(Y)) for Y in combinations(X, k - 1)]
                if any(stats[(Y, A)]['p1'] >= 1 for Y in subs if (Y, A) in stats):
                    continue                                   # a sub-LHS is already exact: X is not minimal
                st = afd_stats(C, X, A, gid(X)); stats[(tuple(sorted(X)), A)] = st
                w, _ = weight(st)
                ok = st['nE'] >= nE_min and test(st, None)
                for Y in subs:                                 # must improve significantly on each sub-LHS
                    sy = stats.get((Y, A))
                    if sy is not None:
                        uy = wilson(sy['p1'], max(1, sy['nE']))[1]
                        ok = ok and test(st, uy)
                rows.append(dict(lhs=tuple(sorted(X)), rhs=A, **st, w=w, retained=bool(ok), source='discovered'))
    cat = pd.DataFrame(rows)
    for X, A in gold_fds:
        X = tuple(sorted(X))
        hit = [(l == X and r == A) for l, r in zip(cat.lhs, cat.rhs)]
        if any(hit):
            cat.loc[hit, 'source'] = 'discovered+gold'
            cat.loc[hit, 'retained'] = cat.loc[hit, 'w'] > 0
        else:
            st = afd_stats(C, X, A, gid(X)); w, _ = weight(st)
            cat = pd.concat([cat, pd.DataFrame([dict(lhs=X, rhs=A, **st, w=w, retained=w > 0, source='gold')])],
                            ignore_index=True)
    cat['retained'] = cat['retained'] & (cat['w'] > 0)
    return cat, C


def build_conditional(C, cat, gamma_frac):
    """Conditional RDRs (B = b, X -> A) with B not in X and |X| in CFG['weights']['cond_X_sizes'] (default [1]): the
    RDR X -> A whose condition query additionally requires t.B = b and s.B = b, i.e. X -> A restricted to the slice
    B = b (a CFD with pattern B = b, X = _ ; Fan et al., TODS 2008). Weight: the same estimator (App. E.1, Wilson bounds)
    on the slice, with the global base rate p0.
    Retention (same tests as the unconditional catalog): support n_E >= nE_min and a significant lift over the base
    rate on the slice, and a significant improvement over every dependency it refines -- X -> A on the whole table
    (the condition must matter), X + {B} -> A on the whole table (the slice must beat the average slice), and the
    constant rule (B = b) -> A on the slice (X must add information within the slice). Skipped when one of the refined
    dependencies is already exact."""
    cols = C.cols
    nE_min = max(CFG['weights']['nE_min_abs'], int(CFG['weights']['nE_min_frac'] * C.n))
    sizes = CFG['weights'].get('cond_X_sizes', [1])
    gcache, scache = {}, {}

    def gid(X):
        X = tuple(sorted(X))
        if X not in gcache:
            gcache[X] = group_ids(C, X)
        return gcache[X]

    def stats(X, A):
        k = (tuple(sorted(X)), A)
        if k not in scache:
            scache[k] = afd_stats(C, k[0], A, gid(k[0]))
        return scache[k]

    def ucb(st):
        return wilson(st['p1'], max(1, st['nE']))[1]

    def test(st, base_u):
        _, (l1, u1, l0, u0) = weight(st)
        u = u0 if base_u is None else base_u
        return (l1 - u) > gamma_frac * (1 - u)

    rows = []
    for B in cols:
        cb = C.codes[B]
        vals, cnt = np.unique(cb[cb >= 0], return_counts=True)
        vals = set(vals[cnt >= nE_min].tolist())
        if len(vals) < 2:
            continue                                     # a condition that always holds is not conditional
        for A in cols:
            if A == B:
                continue
            const = afd_stats_by(C, A, np.where(cb >= 0, 0, -1) + np.where(cb >= 0, cb, 0),
                                 np.arange(int(cb.max()) + 1))          # (B = b) -> A on each slice
            for k in sizes:
                for X in combinations([c for c in cols if c not in (A, B)], k):
                    sX, sXB = stats(X, A), stats(X + (B,), A)
                    if sX['p1'] >= 1 or sXB['p1'] >= 1:
                        continue                          # a refined dependency is already exact
                    g = gid(X + (B,))
                    lab = np.full(int(g.max()) + 1, -1, dtype=np.int64)
                    lab[g[g >= 0]] = cb[g >= 0]
                    refs = [ucb(sX), ucb(sXB)]
                    for b, st in afd_stats_by(C, A, g, lab).items():
                        if b not in vals or st['nE'] < nE_min:
                            continue
                        rb = refs + ([ucb(const[b])] if b in const else [])
                        if not test(st, None) or not all(test(st, u) for u in rb):
                            continue
                        w, _ = weight(st)
                        if w <= 0:
                            continue
                        rows.append(dict(lhs=tuple(sorted(X)), rhs=A, cond_attr=B, cond_code=int(b), **st, w=w,
                                         retained=True, source='conditional'))
    return pd.DataFrame(rows)
