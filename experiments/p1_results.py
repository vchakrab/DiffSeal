"""Results of the submission, computed exactly (no sampling) from the request tables of the six evaluated tables.
Every number is an expectation under the output distribution of the mechanism, averaged over the requests of a table.

Mechanisms (Sec. 5)
  Exp   all 2^z masks; robust masks by the value-oblivious leakage ell (stored table tabs_max)
  Gum   prefixes of the one-pass order and Min's mask; robust masks by the leakage on H_max (mechanisms.gum_tables)
References
  ValueAdapted  smallest mask certified on the actual database (deterministic; reads the hidden cells; no masking privacy)
  Robust        smallest mask of Exp's robust set (deterministic; delta = 0)
Outputs (paper/sub/data/)
  pareto.csv     eps_m = 0, delta = 0 (the default), alpha in config alpha_grid: MR, mask size in % of Min, failure, no-reduction share
  ablation.csv   alpha_L x delta (eps_m = 0), Exp and Gum: MR, failure (mean, max over requests), share of class candidates,
                 no-reduction share
  reference.csv  ValueAdapted and Robust per alpha_L (union of both grids)
  order.csv      Gum with the one-pass, schema and random cell order (each with Min's mask), eps_m = 0, delta = 0
  split.csv      total alpha <= 1.6 split between eps_m (share of ln alpha, 0 to 100%) and alpha_L, delta = 5%
  requests.csv   per table: requests, mean zone size, mean |M_Min|, All in % of Min
  by_attribute.csv  per target attribute and alpha: requests, |M_Min|, size of the smallest robust mask of Exp and of Gum
  optimality.csv  per alpha: Exp with delta = 0 against the lower bound of Prop. 5.2 (consequence (b), App. D.3) for strict masking privacy: the smallest
                  mask that is certified on the database and on its first k sampled databases (k = 0, 4, 8)
  intervals.csv   95% bootstrap intervals (2,000 resamples of the requests, fixed seed) of the mask reduction
  Every mask reduction of pareto, ablation, order, split and reference.csv carries its interval (MR_lo, MR_hi; va_lo, va_hi).
  paired.csv      differences in mask reduction between two settings on the same requests (average over alpha_L >= 1.1), with intervals
MR = 100 (1 - E|M| / E|M_Min|); no-reduction share = probability that the released mask has at least |M_Min| cells.
Usage: python p1_results.py"""
import os, pickle
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal import mechanisms as mech, worlds
from dseal.names import nice

LAM, DELTA, DEXT, TOL = CFG['cal_lambda'], CFG['delta_star'], CFG['delta_ext'], 1e-12
SIX = [l.strip() for l in open(path('results', 'screen', 'six.txt')) if l.strip()]
OUT = path('paper', 'sub', 'data'); os.makedirs(OUT, exist_ok=True)
AGRID = CFG['alpha_grid']                                              # Pareto
ALPHAL = [1.0, 1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6]; DELTAS = [0.0, 0.01, 0.05, 0.1]   # every setting has alpha <= 1.6, hence alpha * P < 1
SPLIT_A = [1.2, 1.4, 1.6]


def smallest(L, sz, L0):
    ok = np.where(L <= L0 + TOL)[0]
    return int(ok[np.lexsort((ok, L[ok], sz[ok]))[0]])


def load(name):
    T = pickle.load(open(path('results', 'raw', f'{name}.pkl'), 'rb')); assert worlds.attach(T, name)
    for q in T['reqs']:
        z = q['z']; q['sz'] = mech.sizes_of(z); q['Lmax'] = T['tabs_max'][q['key']]; q['Lun'] = T['tabs_union'][q['key']]
        q['LDraw'] = q['LD']; q['LDe'] = np.minimum(q['LD'], q['Lmax'])
        fam = dict(Exp=(np.arange(1 << z), q['sz'], q['Lmax'], q['LDe'], q['W']), Gum=mech.gum_tables(q),
                   schema=mech.gum_tables(q, mech.gum_family(q['Lun'], q['Mmin'], z, range(z))),
                   random=mech.gum_tables(q, sorted(set(int(M) for M in q['pre_rand']) | {int(q['Mmin'])})))
        q['fam'] = {k: v + (mech.prep(v[4], v[1]),) for k, v in fam.items()}
    return T


def run(q, m, eps, L0, delta):
    f, s, B, LD, W, pw = q['fam'][m]
    p = mech.cal_dist(LD, B, s, eps, L0, delta, LAM, pw)[0]
    return float(p @ s), float(p @ (LD > L0 + TOL)), float(p @ (B > L0 + TOL)), float(p @ (s >= q['nmin'] - 1e-9))


pareto, abl, ref, order, split, grid, reqs, byattr, optim, inter, paired = [], [], [], [], [], [], [], [], [], [], []
for name in SIX:
    T = load(name); R = T['reqs']; nm = nice(name); nmin = float(np.mean([q['nmin'] for q in R]))
    base = dict(dataset=name, name=nm)
    MR = lambda EM: 100 * (1 - EM / nmin)
    reqs.append(dict(**base, requests=len(R), zone=float(np.mean([q['z'] for q in R])), min_mask=nmin, all_pct_of_min=100 * float(np.mean([q['z'] for q in R])) / nmin))

    # 95% bootstrap interval of a mask reduction over the requests (2,000 resamples, the same resamples for every setting of a table)
    nm_ = np.array([q['nmin'] for q in R], float); bidx = np.random.default_rng(20261123).integers(0, len(R), (2000, len(R)))

    def ci(x):
        lo, hi = np.percentile(100 * (1 - np.asarray(x, float)[bidx].mean(1) / nm_[bidx].mean(1)), [2.5, 97.5])
        return dict(MR_lo=float(lo), MR_hi=float(hi))

    def point(m, eps, aL, delta):
        st = np.array([run(q, m, eps, mech.L0_from_alphaL(aL, q['P']), delta) for q in R])
        return dict(MR=MR(st[:, 0].mean()), EM=st[:, 0].mean(), fail_mean=st[:, 1].mean(), fail_max=st[:, 1].max(), class_share=st[:, 2].mean(), no_reduction=st[:, 3].mean(), **ci(st[:, 0]))

    for a in AGRID:
        for m in ('Exp', 'Gum'):
            r = point(m, 0.0, a, DELTA); pareto.append(dict(**base, mech=m, alpha=a, **r, pct_of_min=100 - r['MR']))
        for o in ('Gum', 'schema', 'random'):
            r = point(o, 0.0, a, DELTA); order.append(dict(**base, order={'Gum': 'one-pass'}.get(o, o), alpha=a, MR=r['MR'], fail_max=r['fail_max'], no_reduction=r['no_reduction'], MR_lo=r['MR_lo'], MR_hi=r['MR_hi']))
    for a in (1.1, 1.25, 1.6):                                           # per target attribute: smallest robust mask of each family
        for A in sorted({q['A'] for q in R}):
            Q = [q for q in R if q['A'] == A]; L0s = [mech.L0_from_alphaL(a, q['P']) for q in Q]
            byattr.append(dict(**base, attribute=A, alpha=a, requests=len(Q), min_mask=float(np.mean([q['nmin'] for q in Q])),
                               robust_exp=float(np.mean([q['fam']['Exp'][1][q['fam']['Exp'][2] <= l + TOL].min() for q, l in zip(Q, L0s)])),
                               robust_gum=float(np.mean([q['fam']['Gum'][1][q['fam']['Gum'][2] <= l + TOL].min() for q, l in zip(Q, L0s)]))))
    for a in sorted(set(AGRID) | set(ALPHAL)):
        L0s = [mech.L0_from_alphaL(a, q['P']) for q in R]
        va = [q['sz'][smallest(q['LDe'], q['sz'], l)] for q, l in zip(R, L0s)]; rb = [q['sz'][smallest(q['Lmax'], q['sz'], l)] for q, l in zip(R, L0s)]
        cv, cr = ci(va), ci(rb)
        ref.append(dict(**base, alpha_L=a, MR_value_adapted=MR(np.mean(va)), MR_robust=MR(np.mean(rb)), va_lo=cv['MR_lo'], va_hi=cv['MR_hi'], robust_lo=cr['MR_lo'], robust_hi=cr['MR_hi']))
    for a in AGRID:                                                      # lower bound for strict masking privacy; bootstrap intervals
        L0s = [mech.L0_from_alphaL(a, q['P']) for q in R]
        univ = np.array([q['sz'][smallest(q['Lmax'], q['sz'], l)] for q, l in zip(R, L0s)])
        row = dict(**base, alpha=a, requests=len(R), MR_univ=MR(univ.mean()))
        for k in (0, 4, 8):
            low = np.array([q['sz'][smallest(np.maximum(q['LDe'], np.minimum(np.asarray(q['Wall'], float)[:k], q['Lmax']).max(axis=0)) if k else q['LDe'], q['sz'], l)]
                            for q, l in zip(R, L0s)])
            assert (low <= univ + 1e-9).all()
            row.update({f'MR_bound_{k}': MR(low.mean()), f'at_bound_{k}': int((univ <= low + 1e-9).sum()), f'gap_cells_{k}': float((univ - low).mean())})
            if k == 8:
                cb = ci(low); row.update(bound_lo=cb['MR_lo'], bound_hi=cb['MR_hi'])
        optim.append(row)
        for lab, m, dl in (('Exp', 'Exp', DELTA), ('Gum', 'Gum', DELTA), ('Exp, delta = 5%', 'Exp', DEXT)):
            x = np.array([run(q, m, 0.0, l, dl)[0] for q, l in zip(R, L0s)]); bs = 100 * (1 - x[bidx].mean(1) / nm_[bidx].mean(1))
            inter.append(dict(**base, mech=lab, alpha=a, MR=MR(x.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
    # differences between settings on the same requests, averaged over alpha_L >= 1.1, with their 95% bootstrap intervals
    sz_ = {k: [] for k in ('va', 'exp0', 'expd', 'gum0')}
    for a in [x for x in ALPHAL if x >= 1.1]:
        L0s = [mech.L0_from_alphaL(a, q['P']) for q in R]
        sz_['va'].append(np.array([q['sz'][smallest(q['LDe'], q['sz'], l)] for q, l in zip(R, L0s)]))
        for k, (m, dl) in (('exp0', ('Exp', DELTA)), ('expd', ('Exp', DEXT)), ('gum0', ('Gum', DELTA))):
            sz_[k].append(np.array([run(q, m, 0.0, l, dl)[0] for q, l in zip(R, L0s)]))
    for lab, lo_, hi_ in (('price of masking privacy (value-adapted minus Exp)', 'exp0', 'va'), ('Exp, delta = 5% minus delta = 0', 'exp0', 'expd'), ('Exp minus Gum', 'gum0', 'exp0')):
        pt = float(np.mean([100 * (x.mean() - y.mean()) / nm_.mean() for x, y in zip(sz_[lo_], sz_[hi_])]))
        bs = np.mean([100 * (x[bidx].mean(1) - y[bidx].mean(1)) / nm_[bidx].mean(1) for x, y in zip(sz_[lo_], sz_[hi_])], axis=0)
        paired.append(dict(**base, quantity=lab, pp=pt, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
    for d in DELTAS:                                                       # failure budget (Exp. 4), eps_m = 0
        for aL in ALPHAL:
            for m in ('Exp', 'Gum'):
                abl.append(dict(**base, mech=m, delta=d, eps_m=0.0, alpha_L=aL, alpha=aL, **point(m, 0.0, aL, d)))
    for a in SPLIT_A:                                                      # budget split (Exp. 5): eps_m acts only through delta > 0
        for sh in CFG['split_shares']:
            for m in ('Exp', 'Gum'):
                st = np.array([run(q, m, *mech.split(a, sh, q['P'])[::2], DEXT) for q in R])
                split.append(dict(**base, mech=m, alpha=a, share=sh, delta=DEXT, eps_m=sh * float(np.log(a)), alpha_L=float(a * np.exp(-sh * np.log(a))),
                                  MR=MR(st[:, 0].mean()), fail_max=st[:, 1].max(), **ci(st[:, 0])))
    print('done', name, flush=True)
for k, v in [('pareto', pareto), ('ablation', abl), ('reference', ref), ('order', order), ('split', split), ('requests', reqs), ('by_attribute', byattr),
             ('optimality', optim), ('intervals', inter), ('paired', paired)]:
    pd.DataFrame(v).to_csv(f'{OUT}/{k}.csv', index=False)
A = pd.DataFrame(abl); print('largest failure probability on a request:', A.groupby('delta').fail_max.max().round(6).to_dict())
P = pd.DataFrame(pareto); print(P[P.alpha.isin([1.1, 1.25, 1.6])].pivot_table(index=['name'], columns=['mech', 'alpha'], values='MR', sort=False).round(1).to_string())
