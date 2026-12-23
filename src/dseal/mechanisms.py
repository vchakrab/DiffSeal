"""Mechanisms (paper Sec. 5) and the split of the bound factor (Sec. 2.7).

Min   : P2E2 / Seal -- smallest mask under which no chain of H_max reaches c* (exact: enumeration by mask size).
Exp   : Alg. 1 over all 2^z masks with the bound ell of TightLeakage (model.Robust).
Gum   : Alg. 1 over the prefixes of the one-pass order and Min's mask, with the leakage on H_max as bound.
The output distribution of both is cal_dist(..., W) below (universally certified masks, class candidates from the K
sampled databases, scores of Def. 5.2). All expectations are computed exactly from the output distributions.
Functions that are not used by the experiments of the paper (earlier variants) are kept for reference.
"""
import numpy as np
from itertools import combinations, islice
from .hypergraph import Hyper, popcount
from .config import CFG

MIN_SOLVER = CFG.get('min_solver', 'ilp')   # ilp (Gurobi) | enum (exhaustive search)


def split(alpha, share, P):
    """alpha = e^{eps_m} * alpha_L with eps_m = share * ln(alpha); returns (eps_m, alpha_L, L0), with the threshold L0 of Sec. 2.7."""
    eps = share * np.log(alpha)
    aL = alpha * np.exp(-eps)
    return eps, aL, max(0.0, (aL - 1) * P / (1 - P))


def L0_from_alphaL(aL, P):
    return max(0.0, (aL - 1) * P / (1 - P))


def leak_table(H, z, stats=None):
    full = (1 << z) - 1
    return np.array([H.leakage(full & ~M, stats) for M in range(1 << z)])


def sizes_of(z):
    return np.array([popcount(M) for M in range(1 << z)], dtype=float)


def min_mask(H, z):
    """Min (Seal): the smallest mask of zone cells after which the target c* = z is not derivable on H.
    Solved with the Gurobi ILP (min_mask_ilp) or the exhaustive search (min_mask_enum), per config `min_solver`."""
    return min_mask_ilp(H, z) if MIN_SOLVER == 'ilp' else min_mask_enum(H, z)


_GRB = {}


def _grb_env():
    if 'env' not in _GRB:
        import gurobipy as gp
        env = gp.Env(empty=True); env.setParam('OutputFlag', 0); env.setParam('Threads', 1); env.start()
        _GRB.update(gp=gp, env=env)
    return _GRB['gp'], _GRB['env']


def min_mask_ilp(H, z):
    """Min as a 0-1 ILP solved with Gurobi. a_i = 1 deletes zone cell i; r_i = 1 means cell i is derivable.
      r_i >= 1 - a_i                          (a kept cell is known)
      r_h >= sum_{x in X} r_x - |X| + 1       (each directed edge X -> h fires when its whole premise is derivable;
                                               X may contain c*)
      r_z = 0                                 (c* is not derivable)
    Objective sum_i (2^z - 2^(z-1-i)) a_i: fewest cells, and among the masks of that size the one min_mask_enum
    returns (the first in itertools.combinations order), so both solvers give identical masks."""
    gp, env = _grb_env()
    GRB = gp.GRB
    m = gp.Model(env=env)
    a = m.addVars(z, vtype=GRB.BINARY); r = m.addVars(z + 1, vtype=GRB.BINARY)
    m.addConstrs(r[i] >= 1 - a[i] for i in range(z))
    m.addConstr(r[z] == 0)
    for pm, h, _w in H.edges:
        X = [i for i in range(z + 1) if (pm >> i) & 1]
        m.addConstr(r[h] >= gp.quicksum(r[x] for x in X) - len(X) + 1)
    m.setObjective(gp.quicksum((2 ** z - 2 ** (z - 1 - i)) * a[i] for i in range(z)), GRB.MINIMIZE)
    m.optimize()
    _GRB['mem_gb'] = max(_GRB.get('mem_gb', 0.0), float(m.MaxMemUsed))   # Gurobi's native peak (GB), not seen by tracemalloc (x_space.py)
    if m.Status == GRB.INFEASIBLE:      # no mask blocks c* (only edges whose premise is c* alone, or empty)
        m.dispose(); return (1 << z) - 1
    assert m.Status == GRB.OPTIMAL, m.Status
    M = sum(1 << i for i in range(z) if a[i].X > 0.5); m.dispose()
    return M


def min_mask_enum(H, z):
    """Exhaustive Min: masks by increasing size in itertools.combinations order; the first that blocks c*."""
    full = (1 << z) - 1
    for s in range(z + 1):
        for comb in combinations(range(z), s):
            M = sum(1 << c for c in comb)
            if H.blocks(full & ~M):
                return M
    return full


def det_candidates(Lmax, z):
    """Per mask size k, the mask of size k with the smallest H_max leakage (ties: smallest index).
    Det(L0) is the smallest k whose candidate has leakage <= L0."""
    sz = sizes_of(z)
    out = []
    for k in range(z + 1):
        idx = np.where(sz == k)[0]
        out.append(int(idx[np.lexsort((idx, Lmax[idx]))[0]]))
    return out


def det(detc, detL, L0):
    k = int(np.where(detL <= L0 + 1e-12)[0][0])
    return detc[k]


def em_dist(LD, sz, eps, L0, lam):
    U = -sz - lam * (LD > L0 + 1e-12)
    lw = eps * U / (2 * lam)
    lw -= lw.max()
    p = np.exp(lw)
    return p / p.sum()


def gum_order(Hmax, z, kind='score', rng=None, nu=1e-3):
    """Cell ordering for Gum: 'score' (Def. 5.3), 'random' (seeded, value-oblivious) or 'zero' (fixed schema order)."""
    if kind == 'zero':
        return list(range(z))
    if kind == 'random':
        return list(rng.permutation(z))
    score = np.zeros(z)
    for pm, h, w in Hmax.edges:
        s = -np.log(1 - min(w, 1 - nu))
        cells = pm | (1 << h)
        for c in range(z):
            if (cells >> c) & 1:
                score[c] += s
    return sorted(range(z), key=lambda c: (-score[c], c))


def prefixes(order):
    pre, M = [0], 0
    for c in order:
        M |= 1 << int(c)
        pre.append(M)
    return pre


def stats_of(p, sz, LD, L0):
    """Expected mask size, expected leakage, failure probability, expected efficiency eta = (1-L)/(|M|+1)."""
    unc = LD > L0 + 1e-12
    return float(p @ sz), float(p @ LD), float(p @ unc), float(p @ ((1 - LD) / (sz + 1)))


def certified_saving(q, eps, L0, lam, family):
    """E[(|M_Min| - |M|) * 1[L(M) <= L0]]: deletions saved by the released mask, counting a failed release as no saving.
    Used only to choose lambda."""
    if family == 'Gum':
        LD = q['LD'][q['pre']]; sz = np.arange(len(q['pre']), dtype=float)
    else:
        LD, sz = q['LD'], q['sz']
    p = em_dist(LD, sz, eps, L0, lam)
    return float(p @ ((q['nmin'] - sz) * (LD <= L0 + 1e-12)))


def run_exp(LD, sz, eps, L0, lam):
    if eps <= 0:
        p = np.full(len(LD), 1 / len(LD))
    else:
        p = em_dist(LD, sz, eps, L0, lam)
    return stats_of(p, sz, LD, L0)


def run_gum(LD, pre, eps, L0, lam):
    LDp = LD[pre]; szp = np.arange(len(pre), dtype=float)
    p = em_dist(LDp, szp, eps, L0, lam) if eps > 0 else np.full(len(pre), 1 / len(pre))
    return stats_of(p, szp, LDp, L0)


def sample_exp(LD, sz, eps, L0, lam, rng):
    p = em_dist(LD, sz, eps, L0, lam)
    return int(rng.choice(len(p), p=p))


def sample_gum(LD, pre, eps, L0, lam, rng):
    """Gumbel-max: argmax_k eps U_k / (2 lam) + G_k (Alg. 2)."""
    LDp = LD[pre]; szp = np.arange(len(pre), dtype=float)
    U = -szp - lam * (LDp > L0 + 1e-12)
    k = int(np.argmax(eps * U / (2 * lam) + rng.gumbel(size=len(pre))))
    return pre[k]


# ------------------------------------------------------------------------------------------------------------------
# delta-calibrated Exp / Gum. Parameters: eps_m (alpha_M = e^{eps_m}), L0 (alpha_L), the failure budget delta, and lambda.
#
#   Pr_D(M) ∝ w_delta(M) * exp(-|M| / lambda) * exp(-(eps_m/2) * 1[L_D(M) > L0])
#
#   S        = {M : L_max(M) <= L0}: certified on every database (Lemma 3.3a);
#   w_delta  = 1 on S and rho on the other candidates, rho = min(1, delta e^{eps_m/2} Z_S / ((1 - delta) Z_out)),
#              Z_S, Z_out = sums of exp(-|M|/lambda) over S and over the other candidates.
#
# The size term and w_delta depend only on H_max, which every neighbor shares (Prop. 4.1), so they cancel in
# Pr_D(M)/Pr_D'(M): eps_m-masking privacy holds as in Lemma 5.1. Only candidates outside S can fail; if all of them
# fail, their mass is at most delta, so delta_D <= delta on every database. rho = 1 (no reweighting) whenever the
# unweighted mechanism already meets delta. lambda only sets the preference for small masks; lambda -> 0 releases the
# smallest candidate of each class.
# ------------------------------------------------------------------------------------------------------------------
def eps1_of(eps, delta, _c={}):
    """Exponent eps1 of the class-candidate mechanism for a mask-pattern budget eps:
    eps = eps1 + ln((1 + d e^{eps1}) / (1 + d)), d = delta / (1 - delta)  (the equation for eps_1 of Sec. 5.2 in implicit form; App. D.2)."""
    k = (round(float(eps), 9), round(float(delta), 9))
    if k not in _c:
        d = delta / (1 - delta); lo, hi = 0.0, float(eps)
        for _ in range(80):
            m = (lo + hi) / 2
            if m + np.log((1 + d * np.exp(m)) / (1 + d)) > eps:
                hi = m
            else:
                lo = m
        _c[k] = lo
    return _c[k]


def prep(W, sz):
    """Precompute, per possible database, the candidates in the order (size, leakage on that database, index):
    the smallest certified candidate at any threshold is then the first one in this order whose leakage is <= L0."""
    idx = np.arange(W.shape[1])
    order = np.stack([np.lexsort((idx, W[k], sz)) for k in range(W.shape[0])]) if W.shape[0] else np.zeros((0, W.shape[1]), dtype=int)
    return order, np.take_along_axis(W, order, 1) if W.shape[0] else W


def class_weights(W, sz, S, L0):
    """v(M) = number of possible databases (rows of W: leakage of every candidate on that database) whose smallest
    certified candidate is M, counted only for M outside S (ties: smaller leakage on that database, then index).
    W: the K x n tables, or prep(W, sz)."""
    order, Ws = W if isinstance(W, tuple) else prep(W, sz)
    v = np.zeros(len(sz))
    if order.shape[0] == 0:
        return v
    ok = Ws <= L0 + 1e-12
    first = ok.argmax(1); has = ok.any(1)
    j = order[np.arange(order.shape[0]), first][has]
    np.add.at(v, j[~S[j]], 1.0)
    return v


def cal_dist(LD, Lmax, sz, eps, L0, delta, lam, W=None):
    """Output distribution over the candidates (arrays restricted to the candidate family), rho, worst-case failure.
    W is None: the delta-calibrated mechanism of rounds 4-13 (every candidate outside S keeps the size weight times rho).
    W given (K x n leakage tables of K possible databases, value-independent): the class-candidate mechanism.
      candidates  S (certified on every possible database) and the class candidates (class_weights)
      base        w(M) = e^{-|M|/lam} on S;  w(M) = rho v(M) on the class candidates, with
                  rho = d e^{eps1} w(S) / v(N),  d = delta/(1-delta),  eps1 = eps1_of(eps, delta)
      output      Pr[M] proportional to w(M) exp(-eps1 1[L_D(M) > L0])
      guarantees  eps-masking privacy; failure probability <= delta on every database."""
    S = Lmax <= L0 + 1e-12
    if W is None:
        w0 = np.exp(-(sz - sz.min()) / lam)
        zs, zo = w0[S].sum(), w0[~S].sum()
        e = np.exp(-eps / 2)
        rho = 1.0 if zo == 0 else min(1.0, delta * zs / (e * (1 - delta) * zo))
        mu = w0 * np.where(S, 1.0, rho)
        bound = float(e * mu[~S].sum() / (mu[S].sum() + e * mu[~S].sum()))
        p = mu * np.where(LD > L0 + 1e-12, e, 1.0)
        return p / p.sum(), rho, bound
    w = np.where(S, np.exp(-(sz - sz[S].min()) / lam), 0.0)
    v = class_weights(W, sz, S, L0)
    d = delta / (1 - delta); e1 = eps1_of(eps, delta) if delta > 0 else 0.0
    rho = 0.0
    if v.sum() > 0 and d > 0:
        rho = d * np.exp(e1) * w.sum() / v.sum(); w = w + rho * v
    p = w * np.where(LD > L0 + 1e-12, np.exp(-e1), 1.0)
    return p / p.sum(), rho, float(delta if rho > 0 else 0.0)


def run_cal(LD, Lmax, sz, eps, L0, delta, lam, W=None):
    """(E|M|, E[L], fail, eta, worst-case failure bound, adaptive mass).
    Adaptive mass: probability of a candidate outside S that is certified on D (the only releases that exploit c*)."""
    p, rho, bound = cal_dist(LD, Lmax, sz, eps, L0, delta, lam, W)
    adapt = float(p @ ((Lmax > L0 + 1e-12) & (LD <= L0 + 1e-12)))
    return stats_of(p, sz, LD, L0) + (bound, adapt)


def sample_cal(LD, Lmax, sz, eps, L0, delta, lam, rng, W=None):
    p = cal_dist(LD, Lmax, sz, eps, L0, delta, lam, W)[0]
    return int(rng.choice(len(p), p=p))


def onepass_order(Lh, z):
    """Cell order of Gum (Def. 5.3): every zone cell c is scored once on the leakage on H_max,
    sigma(c) = L(mask {c}) - L(mask zone minus c), i.e. the leakage that remains when only c is masked minus the leakage
    when only c is released; cells are masked by increasing sigma (ties: schema order). Lh: leakage on H_max per mask
    (table or function values); 2z leakage evaluations."""
    full = (1 << z) - 1
    return sorted(range(z), key=lambda c: (round(float(Lh[1 << c]) - float(Lh[full & ~(1 << c)]), 12), c))


def gum_family(Lh, Mmin, z, order=None):
    """Candidates of Gum: the z + 1 prefixes of the cell order and Min's mask (sorted bitmasks)."""
    o = onepass_order(Lh, z) if order is None else [int(c) for c in order]
    return np.array(sorted(set(prefixes(o)) | {int(Mmin)}))


def gum_tables(q, fam=None):
    """Arrays of Gum's candidates for a stored request q (needs q['Lun'], q['LDraw'], q['Wraw'], q['sz'], q['Mmin']):
    candidates f, sizes, value-oblivious bound (leakage on H_max), leakage on D and on the sampled databases, the last
    two capped by the bound, as the online algorithm computes them."""
    f = gum_family(q['Lun'], q['Mmin'], q['z']) if fam is None else np.asarray(fam)
    B = q['Lun'][f]
    return f, q['sz'][f], B, np.minimum(q['LDraw'][f], B), np.minimum(q['Wraw'][:, f], B[None, :])


def peel_order(Lmax, z):
    """Value-oblivious ordering for calibrated Gum: start from the full mask and repeatedly unmask the cell whose
    release raises the H_max leakage least; the prefixes are the masks of this peeling sequence."""
    M, removed = (1 << z) - 1, []
    for _ in range(z):
        c = min((c for c in range(z) if (M >> c) & 1), key=lambda c: (Lmax[M & ~(1 << c)], c))
        M &= ~(1 << c); removed.append(c)
    return removed[::-1]


# ---------------------------------------------------------------------------------------------------------------
# Iterated release (optionB_design.md): deterministic, 0-masking-private under the release-consistent Def. 5.3',
# certified on every database (delta = 0), alpha = alpha_L.  Round 1 reads only H_max (offline, = Det for Exact);
# later rounds read the release hypergraph H_{M_t}(D), whose predicates on cells outside M_t and c* are evaluated.
# ---------------------------------------------------------------------------------------------------------------

def sel_exact(H, M, z, L0, stats=None, table=None):
    """A smallest M' subset of M with Lambda(M', H) <= L0 (ties: smallest Lambda, then smallest bitmask);
    M if none.  `table` (optional) holds Lambda(., H) for all 2^z masks."""
    full = (1 << z) - 1
    cells = [c for c in range(z) if (M >> c) & 1]
    for k in range(len(cells) + 1):
        best = None
        for comb in combinations(cells, k):
            Mp = sum(1 << c for c in comb)
            L = table[Mp] if table is not None else H.leakage(full & ~Mp, stats)
            if L <= L0 + 1e-12 and (best is None or (L, Mp) < best):
                best = (L, Mp)
        if best is not None:
            return best[1]
    return M


def peel_seq(H, M, z, stats=None):
    """Peeling on H from M: repeatedly remove the cell whose removal gives the smallest Lambda (ties: smallest index).
    Returns [(mask, Lambda)] from M down to the empty mask."""
    full = (1 << z) - 1
    cur, out = M, [(M, H.leakage(full & ~M, stats))]
    while cur:
        best = None
        for c in range(z):
            if (cur >> c) & 1:
                L = H.leakage(full & ~(cur & ~(1 << c)), stats)
                if best is None or (L, c) < best:
                    best = (L, c)
        cur &= ~(1 << best[1])
        out.append((cur, best[0]))
    return out


def sel_greedy(H, M, z, L0, stats=None, seq=None):
    seq = seq if seq is not None else peel_seq(H, M, z, stats)
    ok = [m for m, L in seq if L <= L0 + 1e-12]
    return ok[-1] if ok else M


def robust_reveal(q, M, L0, stats=None):
    """One robust reveal step from M: the cell x of M (ties: smallest index) minimizing the worst case over the value
    classes of x of Lambda(M - x) on HMv; returns M - x if that worst case is <= L0, else M. Reads only cells outside M."""
    full = (1 << q.z) - 1
    best = None
    for c in range(q.z):
        if (M >> c) & 1:
            Mp = M & ~(1 << c)
            worst = 0.0
            for v in q.classes(c):
                worst = max(worst, q.HMv(Mp, c, v).leakage(full & ~Mp, stats))
                if worst > L0 + 1e-12:
                    break
            if worst <= L0 + 1e-12 and (best is None or (worst, c) < best):
                best = (worst, c)
    return M if best is None else M & ~(1 << best[1])


def iterated(q, L0, rule, stats=None, first=None):
    """IR_rule(D): M_0 = zone, M_{t+1} = sel(M_t, H_{M_t}(D)) until a fixpoint. Returns (mask, iterates).
    `first` = precomputed sel(zone, H_max) (value-oblivious round 1, computed offline)."""
    M, its = q.full, [q.full]
    while True:
        H = q.HM(M)
        if first is not None and M == q.full:
            nxt = first
        elif rule == 'robust':
            nxt = robust_reveal(q, M, L0, stats)
        else:
            nxt = sel_exact(H, M, q.z, L0, stats) if rule in ('exact', 'exact+') else sel_greedy(H, M, q.z, L0, stats)
        if nxt == M and rule in ('exact+', 'greedy+'):     # stuck on the merged graph: try a robust single-cell reveal
            nxt = robust_reveal(q, M, L0, stats)
        if nxt == M:
            return M, its
        M = nxt
        its.append(M)


def min_mask_fast(H, z, chunk=4000):
    """Same result as min_mask (smallest blocking mask, first in the order of itertools.combinations), with the closure
    computed for many masks at once (numpy). Used for the scale experiment on wide tables (x_large.py)."""
    full = (1 << z) - 1
    P = np.array([pm for pm, h, w in H.edges], dtype=np.int64); Hb = np.array([1 << h for pm, h, w in H.edges], dtype=np.int64)
    tb = 1 << H.tgt
    for s in range(z + 1):
        it = combinations(range(z), s)
        while True:
            block = [sum(1 << c for c in comb) for comb in islice(it, chunk)]
            if not block:
                break
            M = np.array(block, dtype=np.int64); known = full & ~M
            while True:
                ok = (known[:, None] & P[None, :]) == P[None, :]
                new = known | np.bitwise_or.reduce(np.where(ok, Hb[None, :], 0), axis=1)
                if np.array_equal(new, known):
                    break
                known = new
            hit = np.nonzero((known & tb) == 0)[0]
            if len(hit):
                return int(M[hit[0]])
    return full
