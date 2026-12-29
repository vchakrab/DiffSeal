"""Attack experiment (Exp. 9): what does an attacker believe about the deleted value after each release?

alpha-Seal bounds, for every release, the belief in the deleted value by alpha * P. We therefore measure, per request
and release, the BELIEF FACTOR = (attacker's belief in the deleted value) / (baseline P of the target attribute):
  only c* deleted (One)   no bound; the factor can reach 1 / P
  Seal (Min)              factor <= 1 for the adversary of the model
  alpha-Seal (Exp, Gum)   factor <= alpha for the adversary of the model; a factor between 1 and alpha is the leakage that
                          the bound admits and is expected to be used as alpha grows
Default setting: eps_m = 0, delta = 0, so the bound holds for every release.

Every attacker sees the release: all other tuples in full, the target tuple without c* and the masked cells, the mask,
the schema and the RDR catalog.

A1  dependency attacker (the adversary of the model). Applies every RDR whose premises it knows. Hidden premise cells
    are first reconstructed by the most reliable chain (confidence = product of the weights on the chain). Every
    applicable rule on c* then votes for the value it predicts (plurality among the partner tuples) with its chain
    confidence; rules with the same premise cells are one predictor (largest confidence kept), votes for one value are
    combined by noisy-OR, s(v) = 1 - prod(1 - c), and scaled to sum to at most 1. The belief is coherent:
    b(v) = s(v) + (1 - sum_u s(u)) f(v), with f the value frequencies. It guesses argmax b.
A2  learned imputer (outside the model: it may use regularities that Sigma does not list). For the visible attributes
    of a release it fits several learners on other tuples, picks the one with the lowest log-loss on held-out tuples
    (a proper score, so over-confident learners are not chosen), and CALIBRATES its probabilities on further held-out
    tuples by isotonic regression (probability stated for a value -> share of the tuples on which that value is the
    true one). A stated belief is thus an observed frequency; an over-confident attacker would exceed any bound
    whenever its guess happens to be right. Learners: random forests with minimum leaf size 1 / 5 / 25 and categorical
    naive Bayes; if none beats the value frequencies on the held-out tuples (or nothing is visible) it answers with the
    value frequencies. The target tuple is never used for fitting, selection or calibration: the requests are split
    into NFOLD folds, and the models that attack a fold are fitted on tuples outside it (cross-fitting), so an attacker
    trains on almost all other tuples, as on a real release.

Requests: NREQ (default 1,000) per table, a target attribute and a tuple drawn uniformly at random (own seed). With
eps_m = 0 and delta = 0 the masks of Exp and Gum depend only on the target attribute (the maximum hypergraph is the
same for every tuple), so they are read from the stored per-attribute tables and no per-request computation is needed.
Exp and Gum are evaluated under their exact output distribution (ties between masks of the same size): every mask
with probability >= 0.002 is attacked, and each row of the output carries the renormalised probability p.

Output: results/final/attack_<dataset>.csv, one row per request, release and released mask:
  i, A, P, alpha, mech, size, p, freq_true, and per attacker (dep, ml): belief in the true value (_b), belief in its
  guess (_g), success of the guess (_hit).  One, Min, All have alpha = 1.0 (their mask does not depend on alpha).
results/final/attack_models_<dataset>.csv: the learner chosen for every (fold, attribute, visible attributes).
Usage: python x_attack.py <dataset> [n_requests]"""
import pickle, sys, time, warnings
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal.model import Ctx, Request
from dseal import mechanisms as mech
from dseal.hypergraph import popcount

warnings.filterwarnings('ignore')
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.naive_bayes import CategoricalNB  # noqa: E402

name = sys.argv[1]
NREQ = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
ALPHAS = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6]
DELTA, LAM = CFG['delta_star'], CFG['cal_lambda']
assert DELTA == 0, 'the attack experiment reads the masks from the per-attribute tables, which requires delta = 0'
NFOLD, NFIT, NVAL, PMIN = 5, 8000, 1500, 0.002
T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb'))
ctx = Ctx(name)
cols = ctx.cols
C = np.stack([ctx.codes[c] for c in cols], 1)
ci = {c: i for i, c in enumerate(cols)}

# ---------------------------------------------------------------- requests and their masks (per target attribute)
by_attr = {}
for q in T['reqs']:
    k = by_attr.setdefault(q['A'], dict(key=q['key'], Mmin=q['Mmin'], z=q['z']))
    assert k['key'] == q['key'] and k['Mmin'] == q['Mmin'], 'the maximum hypergraph differs between tuples'
rq_rng = np.random.default_rng(CFG['workload']['seed'] + 41)
attrs, reqs, seen = T['attrs'], [], set()
while len(reqs) < NREQ:
    A = attrs[rq_rng.integers(len(attrs))]; r = int(rq_rng.integers(ctx.n))
    if ctx.codes[A][r] < 0 or (r, A) in seen or A not in by_attr:
        continue
    q = Request(ctx, r, A)
    assert (A, tuple(q.zone), tuple(q.Hmax.edges)) == by_attr[A]['key'], 'the maximum hypergraph differs between tuples'
    seen.add((r, A)); reqs.append((r, A, list(q.zone)))
releases = {}                                                              # attribute -> {(mech, alpha): [(mask, probability)]}
for A, k in by_attr.items():
    z, key = k['z'], k['key']; sz = mech.sizes_of(z); ell, Lun = T['tabs_max'][key], T['tabs_union'][key]
    f = mech.gum_family(Lun, k['Mmin'], z); B = Lun[f].copy(); B[f == k['Mmin']] = 0.0
    rel = {('One', 1.0): [(0, 1.0)], ('Min', 1.0): [(int(k['Mmin']), 1.0)], ('All', 1.0): [((1 << z) - 1, 1.0)]}
    for a in ALPHAS:
        L0 = mech.L0_from_alphaL(a, ctx.P[A])
        p = mech.cal_dist(ell, ell, sz, 0.0, L0, 0.0, LAM, np.zeros((0, 1 << z)))[0]
        rel[('Exp', a)] = [(int(M), float(p[M])) for M in np.where(p >= PMIN)[0]]
        p = mech.cal_dist(B, B, sz[f], 0.0, L0, 0.0, LAM, np.zeros((0, len(f))))[0]
        rel[('Gum', a)] = [(int(f[j]), float(p[j])) for j in np.where(p >= PMIN)[0]]
    releases[A] = rel

# ---------------------------------------------------------------- folds: the models that attack a request never saw its tuple
tuples = np.array(sorted({r for r, _, _ in reqs}))
fold_of = dict(zip(tuples.tolist(), np.random.default_rng(11).permutation(len(tuples)) % NFOLD))
splits = []
for j in range(NFOLD):
    held = np.array([t for t in tuples if fold_of[int(t)] == j])
    perm = np.random.default_rng(100 + j).permutation(np.setdiff1d(np.arange(ctx.n), held))
    nval = min(NVAL, len(perm) // 8)
    splits.append((perm[:nval], perm[nval:2 * nval], perm[2 * nval:2 * nval + NFIT]))   # selection, calibration, fitting: disjoint

# ---------------------------------------------------------------- dependency attacker
_grp = {}


def group(X):
    if X not in _grp:
        g = ctx._grp(X)
        order = np.argsort(g, kind='stable')
        starts = np.searchsorted(g[order], np.arange(g.max() + 2))
        vmap = {tuple(int(ctx.codes[x][i]) for x in X): k for k, i in enumerate(order[starts[:-1]])}
        _grp[X] = (order, starts, vmap)
    return _grp[X]


def members(d, vals, r):
    ok = ctx._ok(d)
    if d['X']:
        order, starts, vmap = group(d['X'])
        k = vmap.get(tuple(vals[x] for x in d['X']))
        if k is None:
            return np.empty(0, dtype=np.int64)
        idx = order[starts[k]:starts[k + 1]]
    else:
        idx = np.where(ok)[0]
    idx = idx[ok[idx]]
    return idx[idx != r]


def dep_attack(r, A, visible):
    known = {x: int(ctx.codes[x][r]) for x in visible if ctx.codes[x][r] >= 0}
    conf = {x: 1.0 for x in known}
    for _ in range(len(cols)):                                            # reconstruct hidden premise cells (best chain)
        changed = False
        for d in ctx.deps:
            y = d['rhs']
            if y == A or y in visible or any(p not in known for p in d['lhs']):
                continue
            if d['cond'] and known[d['cond'][0]] != d['cond'][1]:
                continue
            c = d['w'] * float(np.prod([conf[p] for p in d['lhs']]))
            if c <= conf.get(y, 0.0) + 1e-12:
                continue
            idx = members(d, known, r)
            if len(idx) == 0:
                continue
            known[y] = int(np.bincount(ctx.codes[y][idx]).argmax()); conf[y] = c; changed = True
        if not changed:
            break
    best = {}                                                             # premise cells -> (confidence, predicted value)
    for d in ctx.deps:
        if d['rhs'] != A or any(p not in known for p in d['lhs']):
            continue
        if d['cond'] and known[d['cond'][0]] != d['cond'][1]:
            continue
        idx = members(d, known, r)
        if len(idx) == 0:
            continue
        c = d['w'] * float(np.prod([conf[p] for p in d['lhs']]))
        k = frozenset(d['lhs'])
        if k not in best or c > best[k][0]:
            best[k] = (c, int(np.bincount(ctx.codes[A][idx][ctx.codes[A][idx] >= 0]).argmax()) if (ctx.codes[A][idx] >= 0).any() else -1)
    f = ctx.C.freq[A]; truth = int(ctx.codes[A][r])
    miss = {}
    for c, v in best.values():
        if v >= 0:
            miss[v] = miss.get(v, 1.0) * (1.0 - c)
    s = {v: 1.0 - m for v, m in miss.items()}
    tot = sum(s.values())
    if tot > 1.0:
        s = {v: x / tot for v, x in s.items()}; tot = 1.0
    b = (1.0 - tot) * np.asarray(f, dtype=float)
    for v, x in s.items():
        b[v] += x
    return float(b[truth]), float(b.max()), float(int(b.argmax()) == truth)


# ---------------------------------------------------------------- learned imputer with calibrated beliefs
_models, model_log = {}, []


def _logloss(P, classes, y):
    pos = {c: k for k, c in enumerate(classes)}
    p = np.array([P[i, pos[t]] if t in pos else 0.0 for i, t in enumerate(y)])
    return float(-np.log(np.clip(p, 1e-6, 1.0)).mean())


def _calibrator(P, classes, y):
    """Isotonic map from the probability that the learner states for a value to the share of the calibration tuples on
    which that value is the true one. All (tuple, value) pairs are used; with more than 60 values, the 30 most probable
    values of a tuple and its true value."""
    pos = {c: k for k, c in enumerate(classes)}
    hit = np.zeros(P.shape, dtype=bool)
    for i, t in enumerate(y):
        if t in pos:
            hit[i, pos[t]] = True
    if P.shape[1] > 60:
        keep = np.zeros(P.shape, dtype=bool)
        np.put_along_axis(keep, np.argsort(-P, axis=1)[:, :30], True, axis=1)
        keep |= hit
    else:
        keep = np.ones(P.shape, dtype=bool)
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds='clip').fit(P[keep], hit[keep].astype(float))


def fit_imputer(fold, A, visible):
    sel, cal, trn = splits[fold]
    feats = [ci[x] for x in visible]
    rows = trn[C[trn, ci[A]] >= 0]; y = C[rows, ci[A]]
    vr = sel[C[sel, ci[A]] >= 0]; yv = C[vr, ci[A]]
    cr = cal[C[cal, ci[A]] >= 0]; yc = C[cr, ci[A]]
    if not feats or len(np.unique(y)) < 2 or len(vr) == 0 or len(cr) == 0:
        return None
    X, Xv, Xc = C[rows][:, feats] + 1, C[vr][:, feats] + 1, C[cr][:, feats] + 1   # codes shifted: 0 = missing value
    ncls = len(np.unique(y)); big = ncls > 100                             # many classes: smaller forests (time, memory)
    cands = {f'RF leaf {m}': RandomForestClassifier(n_estimators=15 if big else 30, max_depth=12 if big else None,
                                                    min_samples_leaf=m, n_jobs=1, random_state=0) for m in (1, 5, 25)}
    cands['Naive Bayes'] = CategoricalNB(alpha=1.0, min_categories=[int(C[:, j].max()) + 2 for j in feats])
    best, scores = None, {}
    for k, m in cands.items():
        try:
            m.fit(X, y); scores[k] = _logloss(m.predict_proba(Xv), list(m.classes_), yv)
        except Exception:                                                   # a learner that cannot be fitted is skipped (logged)
            scores[k] = float('nan'); continue
        if best is None or scores[k] < scores[best]:
            best = k
    fq = np.bincount(y, minlength=len(ctx.C.freq[A])) / len(y)
    scores['Frequencies'] = float(-np.log(np.clip(fq[yv], 1e-6, 1.0)).mean())
    use = best is not None and scores[best] < scores['Frequencies']
    model_log.append(dict(dataset=name, fold=fold, A=A, n_visible=len(feats), n_fit=len(rows), chosen=best if use else 'Frequencies', **{f'logloss {k}': v for k, v in scores.items()}))
    if not use:                                                             # no learner beats the blind guess on held-out tuples
        return None
    mod = cands[best]
    return mod, feats, _calibrator(mod.predict_proba(Xc), list(mod.classes_), yc)


def ml_attack(r, A, visible):
    key = (fold_of[r], A, visible)
    truth = int(ctx.codes[A][r]); f = ctx.C.freq[A]
    if key not in _models:
        _models[key] = fit_imputer(*key)
    if _models[key] is None:                                             # nothing visible / nothing learnable: the value frequencies
        return float(f[truth]), float(f.max()), float(int(f.argmax()) == truth)
    mod, feats, iso = _models[key]
    p = mod.predict_proba((C[r, feats] + 1).reshape(1, -1))[0]
    cls = list(mod.classes_); j = int(p.argmax())
    pt = float(p[cls.index(truth)]) if truth in cls else 0.0
    bt, bg = iso.predict([pt, float(p[j])])
    return float(bt), float(bg), float(int(cls[j]) == truth)


rows = []
t0 = time.time()
for i, (r, A, zone) in enumerate(reqs):
    z = len(zone); P = ctx.P[A]; cache = {}

    def attack(M):
        if M not in cache:
            hidden = {zone[c] for c in range(z) if (M >> c) & 1} | {A}
            visible = tuple(x for x in cols if x not in hidden)
            cache[M] = dep_attack(r, A, visible) + ml_attack(r, A, visible)
        return cache[M]

    ft = float(ctx.C.freq[A][int(ctx.codes[A][r])])
    for (m, a), dist in releases[A].items():
        tot = sum(p for _, p in dist)
        for M, p in dist:
            db, dg, dh, mb, mg, mh = attack(M)
            rows.append(dict(i=i, A=A, P=P, alpha=a, mech=m, size=popcount(M), p=p / tot, freq_true=ft,
                             dep_b=db, dep_g=dg, dep_hit=dh, ml_b=mb, ml_g=mg, ml_hit=mh))
    if i % 100 == 0:
        print(name, i, f'{time.time() - t0:.0f}s', 'models', len(_models), flush=True)
pd.DataFrame(rows).to_csv(path('results', 'final', f'attack_{name}.csv'), index=False, float_format='%.6g')
pd.DataFrame(model_log).to_csv(path('results', 'final', f'attack_models_{name}.csv'), index=False)
print('done', name, f'{time.time() - t0:.0f}s', 'requests', len(reqs), 'rows', len(rows), flush=True)
