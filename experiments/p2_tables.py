"""Derived data, LaTeX tables and number macros of the submission.
Reads   paper/sub/data/{pareto,ablation,reference,order,split,requests,optimality,intervals,priors}.csv   (p1_results.py, p0_datasets.py)
        results/final/online/<t>_req.csv, <t>_check.csv                      (e6_online.py)
        results/final/verify_<t>.csv, attack_<t>.csv                         (x_verify.py, x_attack.py)
        results/final/space_<t>.csv, binary_<t>.csv, logodds_<t>.csv         (x_space.py, x_binary.py, x_logodds.py)
        results/raw/<t>.pkl (counters of the leakage computation), paper/sub/data/datasets.csv, rdrs/ (p0_datasets.py)
Writes  paper/sub/data/{overhead,online_checks,verification,attacks,price,leakage_counters,binary}.csv
        paper/sub/tables/T2.tex, A_*.tex
        paper/sub/numbers.tex   (one macro \\ev<Name> per number that the text states), numbers.json
Statements of the text that depend on the data are guarded by assertions below.
Usage: python p2_tables.py"""
import json, math, os, pickle
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal.names import nice

D = path('paper', 'sub', 'data'); TEX = path('paper', 'sub', 'tables'); F = path('results', 'final')
SIX = [l.strip() for l in open(path('results', 'screen', 'six.txt')) if l.strip()]
NAMES = [nice(d) for d in SIX]; THREE = NAMES[:3]; L = dict(zip(THREE, ['Hi', 'Ps', 'Gv']))
rd = lambda f: pd.read_csv(f'{D}/{f}.csv')
PAR, ABL, REF, ORD, SPL, REQ = rd('pareto'), rd('ablation'), rd('reference'), rd('order'), rd('split'), rd('requests')
AL = [1.1, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6]; DELTAS = [0.0, 0.01, 0.05, 0.1]; DEXT = CFG['delta_ext']
assert CFG['delta_star'] == 0, 'the default setting of the paper is delta = 0'
NUM = {}


def put(name, value, fmt='{:.1f}'):
    s = fmt.format(value) if not isinstance(value, str) else value
    if s in ('-0.0', '-0', '-0.00'):
        s = s[1:]
    NUM[name] = s.replace(',', '{,}')


def tex(name, header, rows, align, size='\\footnotesize', pre=''):
    Ls = [size, pre, f'\\begin{{tabular}}{{{align}}}', '\\toprule', header if isinstance(header, str) else ' & '.join(header) + ' \\\\', '\\midrule']
    Ls += [r if isinstance(r, str) else ' & '.join(str(c) for c in r) + ' \\\\' for r in rows] + ['\\bottomrule', '\\end{tabular}']
    open(f'{TEX}/{name}.tex', 'w').write('\n'.join(x for x in Ls if x) + '\n')


ds = lambda n: n
f1 = lambda v: '0.0' if abs(v) < 0.05 else f'{v:.1f}'
f0 = lambda v: '0' if abs(v) < 0.5 else f'{v:.0f}'
par = lambda n, m, a, c='MR': float(PAR[(PAR.name == n) & (PAR.mech == m) & np.isclose(PAR.alpha, a)][c].iloc[0])
ab = lambda n, m, d: ABL[(ABL.name == n) & (ABL.mech == m) & np.isclose(ABL.delta, d) & ABL.alpha_L.isin(AL)]   # eps_m = 0
abm = lambda n, m, d: float(ab(n, m, d).MR.mean())                 # average over alpha_L >= 1.1
va = lambda n: float(REF[(REF.name == n) & REF.alpha_L.isin(AL)].MR_value_adapted.mean())

# ---------------------------------------------------------------- leakage counters, setup
rows = []
for d, n in zip(SIX, NAMES):
    st = pickle.load(open(path('results', 'raw', f'{d}.pkl'), 'rb'))['stats']
    rows.append(dict(name=n, enumerated=st.get('enumerated', 0), fallback=st.get('fallback', 0), lower_bound_cutoff=st.get('lb_hi', 0)))
LC = pd.DataFrame(rows); LC['fallback_pct'] = 100 * LC.fallback / LC.enumerated; LC.to_csv(f'{D}/leakage_counters.csv', index=False)
put('FbShareMax', LC.fallback_pct.max(), '{:.1f}'); put('FbShareMaxName', LC.name[LC.fallback_pct.idxmax()])
fb = LC[LC.fallback > 0]; put('FbTables', ', '.join(fb.name[:-1]) + ' and ' + fb.name.iloc[-1]); put('FbNone', ', '.join(LC[LC.fallback == 0].name[:-1]) + ' and ' + LC[LC.fallback == 0].name.iloc[-1])
put('Requests', int(REQ.requests.iloc[0]), '{:d}'); assert (REQ.requests == REQ.requests.iloc[0]).all()
T1D = rd('datasets')
put('DensMin', T1D.density.min()); put('DensMax', T1D.density.max())
assert abs(T1D.density[:3].min() - T1D.density.min()) < 0.05 and abs(T1D.density[:3].max() - T1D.density.max()) < 0.05, 'the three tables do not span the density range'
W = pd.concat([pd.read_csv(f'{D}/rdrs/{n}.csv') for n in NAMES]).weight
put('RdrN', len(W), '{:d}'); put('RdrBelowA', 100 * (W < 0.2).mean(), '{:.0f}'); put('RdrBelowB', 100 * (W < 0.5).mean(), '{:.0f}')
assert (W < 0.2).mean() >= 0.5
# numbers of the introduction: exact RDRs, size of Min's mask and number of attributes over the six tables
put('RdrExact', int((W >= 1 - 1e-9).sum()), '{:d}'); assert 0 < (W >= 1 - 1e-9).sum() < 0.05 * len(W)
# weights against the strength measures of the dependency-discovery literature (x_measures.py)
MS = rd('measures_summary'); MA = MS[MS.name == 'all'].iloc[0]; MT = MS[MS.name != 'all']; MR_ = rd('measures')
for k, nm in (('g3', 'G'), ('g3_norm', 'Gn'), ('gk_lambda', 'Lam'), ('tau', 'Tau'), ('mu_plus', 'Mu'), ('kappa', 'Kap')):
    put(f'MeasRho{nm}', MA[f'rho_{k}'], '{:.2f}')
put('MeasRhoMuLo', MT.rho_mu_plus.min(), '{:.2f}'); put('MeasRhoMuHi', MT.rho_mu_plus.max(), '{:.2f}'); put('MeasBelowMu', int(MA.below_mu_plus), '{:d}')
put('MeasKapDiffMed', MA.kappa_diff_median_uncond, '{:.4f}'); put('MeasKapDiffMax', MA.kappa_diff_max_uncond, '{:.2f}'); put('RdrUncond', int((MR_.condition.fillna('') == '').sum()), '{:d}')
assert MA.kappa_diff_median_uncond < 0.001
ex_w, ex_g = MR_.weight >= 1 - 1e-9, MR_.g3 >= 1 - 1e-9
assert int(MA.rdrs) == len(W) and (ex_w == ex_g).all() and ex_w.sum() == (W >= 1 - 1e-9).sum(), 'weights and measures disagree'
assert MA.rho_mu_plus >= max(MA.rho_g3, MA.rho_gk_lambda, MA.rho_tau) and MT.rho_mu_plus.min() > 0.8
tex('A_measures', ['Dataset', 'RDRs', '$g_3$', "$g_3'$", '$\\lambda$', '$\\tau$', '$\\mu^+$', '$\\kappa$'],
    [[('All' if r['name'] == 'all' else ds(r['name'])), int(r.rdrs)] + [f"{r[f'rho_{k}']:.2f}" for k in ('g3', 'g3_norm', 'gk_lambda', 'tau', 'mu_plus', 'kappa')] for _, r in MS.iterrows()], '@{}lrrrrrrr@{}')
put('MdetMin', T1D.min_mask.min()); put('MdetMax', T1D.min_mask.max()); put('AttrMin', int(T1D['attrs'].min()), '{:d}'); put('AttrMax', int(T1D['attrs'].max()), '{:d}')

# ---------------------------------------------------------------- Pareto
P1 = PAR[PAR.alpha >= 1.1]
for m in ('Exp', 'Gum'):
    put(f'ParOne{m}Max', PAR[(PAR.mech == m) & (PAR.alpha == 1.0)].MR.max())
    for a, k in ((1.1, 'A'), (1.25, 'B'), (1.6, 'C')):
        v = [par(n, m, a) for n in NAMES]; put(f'Par{m}{k}Lo', min(v), '{:.0f}'); put(f'Par{m}{k}Hi', max(v), '{:.0f}')
put('AllMin', REQ.all_pct_of_min.min(), '{:.0f}'); put('AllMax', REQ.all_pct_of_min.max(), '{:.0f}')
loss = {n: 100 * (1 - P1[(P1.name == n) & (P1.mech == 'Gum')].MR.mean() / P1[(P1.name == n) & (P1.mech == 'Exp')].MR.mean()) for n in NAMES}
put('GumLossMean', np.mean(list(loss.values()))); put('GumLossThreeMean', np.mean([loss[n] for n in THREE]))
put('GumLossMin', min(loss.values())); put('GumLossMinName', min(loss, key=loss.get)); put('GumLossMax', max(loss.values())); put('GumLossMaxName', max(loss, key=loss.get))
for n in THREE:
    put(f'Loss{L[n]}', loss[n])
put('LossThreeMin', min(loss[n] for n in THREE)); put('LossThreeMax', max(loss[n] for n in THREE))
pv = P1.pivot_table(index=['name', 'alpha'], columns='mech', values='MR'); gap = pv.Exp - pv.Gum
put('GumPtsN', len(gap), '{:d}'); put('GumSameN', int((gap.abs() <= 0.5).sum()), '{:d}'); put('GumAboveN', int((gap < -0.5).sum()), '{:d}')
put('GumGapMax', gap.max()); put('GumGapMaxName', gap.idxmax()[0]); put('GumGapMaxAlpha', gap.idxmax()[1], '{:g}')
g3 = gap[gap.index.get_level_values(0).isin(THREE)]; put('GumGapThreeMean', g3.mean()); put('GumGapThreeMax', g3.max())
pall = PAR.pivot_table(index=['name', 'alpha'], columns='mech', values='MR')
assert (pall.Exp - pall.Gum).min() > -0.5, 'Gum is above Exp by more than 0.5 somewhere: the text says it is not'
assert abs(par('PoliceShootings', 'Exp', 1.1) - par('PoliceShootings', 'Gum', 1.1)) <= 0.5
assert all(PAR[(PAR.mech == m)].MR.min() > -0.05 for m in ('Exp', 'Gum')), 'a mechanism deletes more than Min'
steps = P1[P1.mech == 'Exp'].sort_values(['name', 'alpha']).groupby('name').MR.diff().dropna()
assert (steps > -0.5).all(), 'MR of Exp is not monotone in alpha'

# ---------------------------------------------------------------- failure budget (Exp. 4): eps_m = 0, delta in DELTAS
for m in ('Exp', 'Gum'):
    put(f'DelGainZero{m}', max(abm(n, m, 0.1) - abm(n, m, 0.0) for n in THREE)); put(f'DelGainZeroSix{m}', max(abm(n, m, 0.1) - abm(n, m, 0.0) for n in NAMES))
    assert all(abm(n, m, d2) >= abm(n, m, d1) - 1e-9 for n in NAMES for d1, d2 in zip(DELTAS, DELTAS[1:])), 'MR is not monotone in delta'
    assert max(abs(abm(n, m, 0.0) - float(PAR[(PAR.name == n) & (PAR.mech == m) & PAR.alpha.isin(AL)].MR.mean())) for n in NAMES) < 1e-6, 'pareto.csv is not the delta = 0 setting'
assert float(NUM['DelGainZeroGum']) <= float(NUM['DelGainZeroExp']), 'the text states the gain of delta for Exp as the maximum of both mechanisms'
# delta = 5% against the default delta = 0 at the three bound factors of the text
dx = lambda n, a, m='Exp': float(ABL[(ABL.name == n) & (ABL.mech == m) & np.isclose(ABL.delta, DEXT) & np.isclose(ABL.alpha_L, a)].MR.iloc[0])
for a, k in [(1.1, 'A'), (1.25, 'B'), (1.6, 'C')]:
    v = [dx(n, a) for n in NAMES]; put(f'DextExp{k}Lo', min(v), '{:.0f}'); put(f'DextExp{k}Hi', max(v), '{:.0f}')
put('DeltaGainMax', max(dx(n, a) - par(n, 'Exp', a) for n in NAMES for a in (1.1, 1.25, 1.6)))
put('DeltaGainMaxGum', max(dx(n, a, 'Gum') - par(n, 'Gum', a) for n in NAMES for a in (1.1, 1.25, 1.6)))
assert all(dx(n, a, m) >= par(n, m, a) - 1e-6 for n in NAMES for a in (1.1, 1.25, 1.6) for m in ('Exp', 'Gum'))
O1 = ORD[ORD.alpha >= 1.1].groupby(['name', 'order']).MR.mean().unstack()
for n in THREE:
    for o, k in (('one-pass', 'One'), ('schema', 'Sch'), ('random', 'Rnd')):
        put(f'Ord{k}{L[n]}', O1.loc[n, o])
put('OrdAdvMin', min(O1.loc[n, 'one-pass'] - max(O1.loc[n, 'schema'], O1.loc[n, 'random']) for n in THREE))
put('OrdAdvSixMin', min(O1.loc[n, 'one-pass'] - max(O1.loc[n, 'schema'], O1.loc[n, 'random']) for n in NAMES))
ob = ORD.pivot_table(index=['name', 'alpha'], columns='order', values='MR'); worse = (ob['one-pass'] < ob[['schema', 'random']].max(axis=1) - 0.5)
put('OrdPtsN', len(ob), '{:d}'); put('OrdWorseN', int(worse.sum()), '{:d}')
put('OrdWorseMax', (ob[['schema', 'random']].max(axis=1) - ob['one-pass'])[worse].max()); put('OrdWorseAlpha', max(i[1] for i in ob[worse].index), '{:g}')

# ---------------------------------------------------------------- Exp versus Gum: overheads, fallback
R = pd.concat([pd.read_csv(f'{F}/online/{d}_req.csv').assign(name=n) for d, n in zip(SIX, NAMES)], ignore_index=True)
# reported time: without the instantiation of the request (t_inst: the same MySQL query for every mechanism, whose time
# depends on how long MySQL sat idle before it), and for ExpD also without the work on the K sampled databases (t_sampled)
R['t_rep'] = R.t_total - R.t_inst - np.where(R.mech == 'ExpD', R.t_sampled, 0.0)
g = R.groupby(['name', 'mech'], sort=False)
OV = pd.DataFrame(dict(requests=g.size(), z=g.z.mean(), time_ms=1000 * g.t_rep.mean(), time_p95_ms=1000 * g.t_rep.quantile(0.95), time_full_ms=1000 * g.t_total.mean(), instantiate_ms=1000 * g.t_inst.mean(),
                       candidates_ms=1000 * g.t_cand.mean(), sampled_ms=1000 * g.t_sampled.mean(), release_ms=1000 * g.t_release.mean(), update_ms=1000 * g.t_update.mean(),
                       offline_s_per_attribute=g.offline_s.mean(), evals_hmax=g.n_hmax.mean(), evals_sampled=g.n_sampled.mean(), evals_D=g.n_D.mean())).reset_index()
# memory per request (x_space.py): peak of the memory allocated while a request is answered; Exp also stores its offline table
SPC = pd.concat([pd.read_csv(f'{F}/space_{d}.csv').assign(name=n) for d, n in zip(SIX, NAMES)], ignore_index=True)
gs = SPC.groupby(['name', 'mech'], sort=False)
OV = OV.merge(pd.DataFrame(dict(space_kb=gs.peak_bytes.mean() / 1024, space_max_kb=gs.peak_bytes.max() / 1024, offline_table_kb=gs.offline_bytes.mean() / 1024)).reset_index(), on=['name', 'mech'])
OV.to_csv(f'{D}/overhead.csv', index=False)
ov = lambda n, m, c='time_ms': float(OV[(OV.name == n) & (OV.mech == m)][c].iloc[0])
ft = lambda v: f'{v:.0f}' if v >= 100 else f'{v:.1f}'
fk = lambda v: f'{v:,.0f}'.replace(',', '{,}') if v >= 100 else f'{v:.1f}'
for n in THREE:
    for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD'):
        put(f'Space{m}{L[n]}', fk(ov(n, m, 'space_kb')))
for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD'):
    v = [ov(n, m, 'space_kb') for n in THREE]; put(f'Space{m}Min', fk(min(v))); put(f'Space{m}Max', fk(max(v)))
    v = [ov(n, m, 'space_kb') for n in NAMES]; put(f'Space{m}SixMin', fk(min(v))); put(f'Space{m}SixMax', fk(max(v)))
put('OffTabMin', fk(min(ov(n, 'Exp', 'offline_table_kb') for n in THREE))); put('OffTabMax', fk(max(ov(n, 'Exp', 'offline_table_kb') for n in THREE)))
put('OffTabSixMin', fk(min(ov(n, 'Exp', 'offline_table_kb') for n in NAMES))); put('OffTabSixMax', fk(max(ov(n, 'Exp', 'offline_table_kb') for n in NAMES)))
put('SpaceAllSixMax', fk(max(ov(n, m, 'space_kb') for n in NAMES for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD'))))
for n in NAMES:                                              # text: in the strict setting every mechanism stays below 1 MB per request
    assert max(ov(n, m, 'space_kb') for m in ('Min', 'Exp', 'Gum')) < 1024
for n in THREE:
    for m in ('Min', 'Exp', 'Gum'):
        put(f'Time{m}{L[n]}', ft(ov(n, m)))
    put(f'Off{L[n]}', ov(n, 'Exp', 'offline_s_per_attribute'))
# default (delta = 0): Exp answers from its offline table, Gum computes z + 2 bounds online. delta > 0 (ExpD, GumD): both also
# evaluate their candidates on the K sampled databases.
for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD'):
    v = [ov(n, m) for n in NAMES]; put(f'{m}TimeSixMin', ft(min(v))); put(f'{m}TimeSixMax', ft(max(v)))
    v = [ov(n, m) for n in THREE]; put(f'{m}TimeMin', ft(min(v))); put(f'{m}TimeMax', ft(max(v)))
for n in NAMES:                                              # statements of the text
    assert max(ov(n, 'Exp'), ov(n, 'Gum')) < ov(n, 'GumD') and ov(n, 'Exp') < ov(n, 'ExpD')    # ExpD vs GumD not compared: ExpD's reported time excludes the sampled databases. Exp vs Min and Exp vs Gum (delta = 0) not asserted
put('OffSixMin', min(ov(n, 'Exp', 'offline_s_per_attribute') for n in NAMES)); put('OffSixMax', max(ov(n, 'Exp', 'offline_s_per_attribute') for n in NAMES))
sp = {n: ov(n, 'ExpD') / ov(n, 'GumD') for n in NAMES}       # delta > 0: Gum against Exp
put('SpeedMin', min(sp[n] for n in THREE), '{:.1f}'); put('SpeedMax', max(sp[n] for n in THREE), '{:.1f}'); put('SpeedSixMin', min(sp.values()), '{:.1f}'); put('SpeedSixMax', max(sp.values()), '{:.1f}')
put('GumOverMinMin', min(ov(n, 'Gum') / ov(n, 'Min') for n in NAMES), '{:.0f}'); put('GumOverMinMax', max(ov(n, 'Gum') / ov(n, 'Min') for n in NAMES), '{:.0f}')
put('OffAttrMax', R[R.mech == 'Exp'].offline_s.max()); put('OffAttrMin', R[R.mech == 'Exp'].offline_s.min())
put('GumEvalsMin', min(ov(n, 'Gum', 'evals_hmax') for n in NAMES), '{:.0f}'); put('GumEvalsMax', max(ov(n, 'Gum', 'evals_hmax') for n in NAMES), '{:.0f}')
put('GumSampledMin', min(ov(n, 'GumD', 'evals_sampled') for n in NAMES), '{:.0f}'); put('GumSampledMax', max(ov(n, 'GumD', 'evals_sampled') for n in NAMES), '{:.0f}')
put('ExpSampledMin', min(ov(n, 'ExpD', 'evals_sampled') for n in NAMES), '{:,.0f}'); put('ExpSampledMax', max(ov(n, 'ExpD', 'evals_sampled') for n in NAMES), '{:,.0f}')
put('ExpSampledShare', 100 * min(ov(n, 'ExpD', 'sampled_ms') / ov(n, 'ExpD', 'time_full_ms') for n in NAMES), '{:.0f}')   # share of ExpD's full time
for n in THREE:
    for m in ('Exp', 'Gum'):
        for a, k in ((1.1, 'A'), (1.25, 'B'), (1.6, 'C')):
            put(f'NoRed{m}{L[n]}{k}', 100 * par(n, m, a, 'no_reduction'), '{:.0f}')
BA0 = rd('by_attribute'); ba = BA0[(BA0.name == 'HealthIns') & np.isclose(BA0.alpha, 1.6)]; fbk = ba[ba.robust_gum >= ba.min_mask - 1e-9]
assert len(fbk) == 1, 'more than one attribute of HealthIns falls back at alpha = 1.6'
put('FbAttrHi', fbk.attribute.iloc[0]); put('FbAttrHiShare', 100 * fbk.requests.iloc[0] / ba.requests.sum(), '{:.0f}'); put('FbAttrHiExp', fbk.robust_exp.iloc[0], '{:.0f}'); put('FbAttrHiMin', fbk.min_mask.iloc[0], '{:.0f}')
assert abs(fbk.robust_exp.iloc[0] - round(fbk.robust_exp.iloc[0])) < 1e-9 and fbk.robust_exp.iloc[0] < fbk.min_mask.iloc[0]
CK = pd.concat([pd.read_csv(f'{F}/online/{d}_check.csv') for d in SIX], ignore_index=True); CK.to_csv(f'{D}/online_checks.csv', index=False)
put('ChkDist', int(CK.dist_tests.sum()), '{:,d}'); put('ChkWorlds', int(CK.worlds.sum()), '{:,d}'); put('ChkNb', int(CK.nb_tests.sum()), '{:d}')
assert CK.dist_differ.sum() == 0 and CK.worlds_differ.sum() == 0 and CK.nb_differ.sum() == 0, 'a check of the online algorithms fails'

# ---------------------------------------------------------------- budget: split of a fixed alpha, price of masking privacy
S0 = SPL.pivot_table(index=['name', 'mech', 'alpha'], columns='share', values='MR'); S3 = S0[S0.index.get_level_values(0).isin(THREE)]
best = S3.max(axis=1); put('BudCases', len(S3), '{:d}'); put('BudBestZero', int((best - S3[0.0] <= 0.1).sum()), '{:d}'); put('BudMaxGain', (best - S3[0.0]).max())
put('BudSixCases', len(S0), '{:d}'); put('BudSixMaxGain', (S0.max(axis=1) - S0[0.0]).max()); put('BudSixWorstMean', (S0[0.0] - S0[0.75]).mean()); put('BudSixWorstMax', (S0[0.0] - S0[0.75]).max())
put('BudWorstMean', (S3[0.0] - S3[0.75]).mean()); put('BudWorstMax', (S3[0.0] - S3[0.75]).max()); put('BudQuarterMean', (S3[0.0] - S3[0.25]).mean())
assert (S0.max(axis=1) - S0[0.0]).max() < 0.5, 'giving budget to the mask pattern helps somewhere by 0.5 or more'
put('BudFullMax', S0[1.0].max()); assert S0[1.0].max() < 5, 'with the whole budget on the mask pattern (L0 = 0) more than the failure budget is saved'
# Price of masking privacy (averages over alpha_L >= 1.1): the value-adapted mask (smallest mask certified on the actual
# database; no masking privacy) against Exp and Gum at the default setting (eps_m = 0, delta = 0). bound: the mask reduction
# that the lower bound for strict masking privacy with delta = 0 still admits (smallest mask certified on the database and
# on its 8 sampled databases, optimality.csv), so price - open = part of the price that no such mechanism avoids.
OPT = rd('optimality')
bnd = lambda n: float(OPT[(OPT.name == n) & OPT.alpha.isin(AL)].MR_bound_8.mean())
rows = []
for n in NAMES:
    for m in ('Exp', 'Gum'):
        r = dict(name=n, mech=m, value_adapted=va(n), bound=bnd(n), MR=abm(n, m, 0.0), MR_delta5=abm(n, m, DEXT))
        r['price'] = r['value_adapted'] - r['MR']; r['open'] = r['bound'] - r['MR']; r['inherent'] = r['value_adapted'] - r['bound']
        rows.append(r)
PR = pd.DataFrame(rows); PR.to_csv(f'{D}/price.csv', index=False)
pr = lambda n, m, c: float(PR[(PR.name == n) & (PR.mech == m)][c].iloc[0])
for n in THREE:
    put(f'Price{L[n]}', pr(n, 'Exp', 'price')); put(f'PriceGum{L[n]}', pr(n, 'Gum', 'price')); put(f'Va{L[n]}', pr(n, 'Exp', 'value_adapted')); put(f'ExpZero{L[n]}', pr(n, 'Exp', 'MR'))
    put(f'Open{L[n]}', pr(n, 'Exp', 'open'))
PE = PR[PR.mech == 'Exp'].set_index('name')
put('PriceSixMin', PE.price.min()); put('PriceSixMax', PE.price.max()); put('PriceSixMean', PE.price.mean())
put('PriceMin', PE.price[THREE].min()); put('PriceMax', PE.price[THREE].max())
_rest = PE.price.drop(['HealthIns', 'PoliceShootings'])                   # Exp. 2 names these two tables; the other four as a range
put('PriceRestLo', _rest.min()); put('PriceRestHi', _rest.max())
op = PE.open.sort_values(); put('OpenSixMaxName', op.index[-1]); put('OpenSixMax', op.iloc[-1]); put('OpenRestLo', op.iloc[0]); put('OpenRestHi', op.iloc[-2])
assert (PE.open > -1e-9).all() and (PE.inherent > 0).all(), 'the lower bound is not between Exp and the value-adapted mask'
# the price of masking privacy against the density of the dependencies (hyperedges per cell, datasets.csv)
dens = dict(zip(T1D.name, T1D.density)); pe = {n: pr(n, 'Exp', 'price') for n in NAMES}
assert dens['GSSvocab'] == max(dens[n] for n in THREE) and pe['GSSvocab'] < pe['PoliceShootings'] < pe['HealthIns'], 'text: the densest of the three tables pays least'
assert max(dens['HealthIns'], dens['PoliceShootings']) < dens['GSSvocab']
put('CeilMax', 100 * math.exp(math.log(1.6)) * DEXT, '{:.0f}'); put('EpsMax', math.log(1.6), '{:.2f}'); put('DeltaPct', 100 * DEXT, '{:.0f}')

# ---------------------------------------------------------------- pooling rule (Exp. 3): log-odds pooling instead of the noisy-OR (x_logodds.py)
LO = pd.concat([pd.read_csv(f'{F}/logodds_{d}.csv').assign(name=n) for d, n in zip(SIX, NAMES)], ignore_index=True)
for m_ in ('Exp', 'Gum'):
    LO = LO.merge(PAR[PAR.mech == m_][['name', 'alpha', 'MR']].rename(columns={'MR': f'MR_{m_.lower()}_noisyor'}), on=['name', 'alpha'])
LO[['name', 'alpha', 'min_mask', 'MR_exp_noisyor', 'MR_exp', 'MR_gum_noisyor', 'MR_gum', 'masks_evaluated', 'beyond_budget']].to_csv(f'{D}/logodds.csv', index=False)
assert len(LO) == len(SIX) * PAR.alpha.nunique() and LO.beyond_budget.max() == 0, 'log-odds run incomplete'
assert (LO.MR_exp <= LO.MR_exp_noisyor + 1e-6).all(), 'log-odds pooling saves more than the noisy-OR'   # 1e-6: mass e^{-20} on larger masks
_d = LO.MR_exp_noisyor - LO.MR_exp
put('LoPts', int((_d > 0.05).sum()), '{:.0f}'); put('LoPtsAll', len(LO), '{:.0f}'); put('LoLossPtMax', _d.max())
_l = (LO[LO.alpha.isin(AL)].assign(d=_d).groupby('name').d.mean())             # average over alpha >= 1.1, per table
put('LoLossMin', _l.min()); put('LoLossMax', _l.max())
for k_, a_ in (('A', 1.1), ('B', 1.25), ('C', 1.6)):
    b_ = LO[np.isclose(LO.alpha, a_)]; put(f'LoExp{k_}Lo', b_.MR_exp.min(), '{:.0f}'); put(f'LoExp{k_}Hi', b_.MR_exp.max(), '{:.0f}')

# ---------------------------------------------------------------- binary dependencies (x_binary.py)
# A threshold theta keeps the RDRs with weight >= theta as exact and ignores the others; Seal on the kept RDRs deletes the
# smallest mask that blocks them (theta = 0: Min). above_<alpha>: share of requests whose mask is not certified for alpha
# under all weighted RDRs (dependency leakage on the database above L0, eps_m = 0); alpha_needed: bound factor that the
# mask of a request would need, largest over the requests.
BR = pd.concat([pd.read_csv(f'{F}/binary_{d}.csv').assign(name=n) for d, n in zip(SIX, NAMES)], ignore_index=True)
BA_ = [1.1, 1.25, 1.6]
gb = BR.groupby(['name', 'theta'], sort=False)
BIN = pd.DataFrame(dict(MR=100 * (1 - gb['size'].mean() / gb.nmin.mean()), rules_kept_pct=100 * gb.rules_kept.mean() / gb.rules.mean(), leakage_mean=gb.leak.mean(),
                        alpha_needed_max=gb.alpha_req.max(), **{f'above_{a:g}': 100 * gb[f'unc_{a:g}'].mean() for a in BA_})).reset_index()
bci = []   # 95% bootstrap intervals over the requests of the two shares that the figure of the introduction plots
for (n_, th_), g_ in gb:
    bi = np.random.default_rng(20261123).integers(0, len(g_), (2000, len(g_))); sz_, nm2, un_ = g_['size'].values.astype(float), g_.nmin.values.astype(float), g_['unc_1.25'].values.astype(float)
    lo1, hi1 = np.percentile(100 * (1 - sz_[bi].mean(1) / nm2[bi].mean(1)), [2.5, 97.5]); lo2, hi2 = np.percentile(100 * un_[bi].mean(1), [2.5, 97.5])
    bci.append({'name': n_, 'theta': th_, 'MR_lo': lo1, 'MR_hi': hi1, 'above_1.25_lo': lo2, 'above_1.25_hi': hi2})
BIN = BIN.merge(pd.DataFrame(bci), on=['name', 'theta'], how='left', sort=False)
BIN.to_csv(f'{D}/binary.csv', index=False)
bn = lambda n, th, c='MR': float(BIN[(BIN.name == n) & np.isclose(BIN.theta, th)][c].iloc[0])
TH = [0.05, 0.1, 0.2, 0.5]; TS, TB = 0.05, 0.2            # TS: the largest threshold that stays near delta on every table; TB: a threshold that saves more than Exp
assert all(bn(n, 0.0) == 0 and bn(n, 0.0, 'above_1.25') == 0 for n in NAMES), 'theta = 0 is not Min'
put('BinSafeTheta', TS, '{:g}'); put('BinBigTheta', TB, '{:g}')
for k, th in (('Safe', TS), ('Big', TB)):
    for nm, grp in (('', THREE), ('Six', NAMES)):
        v = [bn(n, th) for n in grp]; put(f'Bin{k}{nm}MRLo', min(v), '{:.0f}'); put(f'Bin{k}{nm}MRHi', max(v), '{:.0f}')
        v = [bn(n, th, 'above_1.25') for n in grp]; put(f'Bin{k}{nm}AboveLo', min(v), '{:.0f}'); put(f'Bin{k}{nm}AboveHi', max(v), '{:.0f}')
        put(f'Bin{k}{nm}NeedMax', max(bn(n, th, 'alpha_needed_max') for n in grp), '{:.1f}')
v = [par(n, 'Exp', 1.25) for n in THREE]; put('BinExpLo', min(v), '{:.0f}'); put('BinExpHi', max(v), '{:.0f}')
put('BinHalfAboveLo', min(bn(n, 0.5, 'above_1.25') for n in THREE), '{:.0f}'); put('BinHalfAboveHi', max(bn(n, 0.5, 'above_1.25') for n in THREE), '{:.0f}')
put('BinBigName', min(THREE, key=lambda n: bn(n, TB, 'above_1.25'))); put('BinBigWorstName', max(THREE, key=lambda n: bn(n, TB, 'above_1.25')))
dl_ = 100 * DEXT                 # 'near 5%': the share that the text quotes for the safe threshold
assert all(bn(n, TS, 'above_1.25') <= dl_ + 1.0 for n in THREE), 'the safe threshold leaves more than delta + 1% of the requests above the bound on the three tables'
assert all(bn(n, TS) < par(n, 'Exp', 1.25) for n in NAMES), 'the safe threshold saves as much as Exp on some table'
assert all(max(bn(n, th, 'above_1.25') for n in THREE) > dl_ + 1.0 for th in TH if th > TS), 'a larger threshold is also safe on the three tables'
assert all(bn(n, TB) > par(n, 'Exp', 1.25) for n in THREE), 'the big threshold does not save more than Exp'
assert all(bn(n, t2_, 'above_1.25') >= bn(n, t1_, 'above_1.25') - 3 and bn(n, t2_) >= bn(n, t1_) - 1e-9 for n in NAMES for t1_, t2_ in zip(TH, TH[1:])), 'not monotone in theta'
assert THREE == ['HealthIns', 'PoliceShootings', 'GSSvocab']
TA = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
tex('A_binary', ' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{$\\theta = {th:g}$}}' for th in TA) + ' & \\multicolumn{3}{c}{MR of \\expalg{}} \\\\\n'
    + ''.join(f'\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}' for i in range(len(TA))) + f'\\cmidrule(l){{{2 + 4 * len(TA)}-{4 + 4 * len(TA)}}}\n'
    + 'Dataset' + ' & MR & 1.1 & 1.25 & 1.6' * len(TA) + ' & 1.1 & 1.25 & 1.6 \\\\',
    [[ds(n)] + [x for th in TA for x in (f0(bn(n, th)), f0(bn(n, th, 'above_1.1')), f0(bn(n, th, 'above_1.25')), f0(bn(n, th, 'above_1.6')))] + [f0(par(n, 'Exp', a)) for a in BA_] for n in NAMES],
    '@{}l' + 'r' * (4 * len(TA) + 3) + '@{}', pre='\\setlength{\\tabcolsep}{3.4pt}')
tex('A_binary_need', ['Dataset'] + [f'$\\theta = {th:g}$' for th in TA], [[ds(n)] + [f"{bn(n, th, 'alpha_needed_max'):.2f}" for th in TA] for n in NAMES], '@{}l' + 'r' * len(TA) + '@{}')

# ---------------------------------------------------------------- verification
V = {n: pd.read_csv(f'{F}/verify_{d}.csv', index_col=0).iloc[:, 0].astype(float) for d, n in zip(SIX, NAMES) if os.path.exists(f'{F}/verify_{d}.csv')}
if len(V) == len(SIX):
    pd.DataFrame(V).T.rename_axis('name').reset_index().to_csv(f'{D}/verification.csv', index=False)
    for nm, grp in (('Three', THREE), ('Six', NAMES)):
        tot = lambda k: sum(V[n][k] for n in grp)
        for k, key in (('Req', 'requests'), ('VOne', 'v1_n'), ('VTwo', 'v2_n'), ('VThree', 'v3_n'), ('VFive', 'v5_n')):
            put(f'Ver{nm}{k}', int(tot(key)), '{:,d}')
        put(f'Ver{nm}Bad', int(tot('v1_bad') + tot('v2_bad') + tot('v3_bad') + tot('v5_bad') + tot('v3_struct_bad') + tot('tv_bad')), '{:d}')
        put(f'Ver{nm}Gap', np.mean([V[n]['v1_gap'] for n in grp]), '{:.3f}'); put(f'Ver{nm}Ratio', max(V[n]['v3_max_ratio'] for n in grp), '{:.2f}')
        put(f'Ver{nm}Fail', 100 * max(V[n]['v5_max'] for n in grp), '{:.1f}'); put(f'Ver{nm}TV', 100 * max(V[n]['tv_max_valid'] for n in grp), '{:.1f}')
        put(f'Ver{nm}DiffMean', 100 * tot('v4_diff') / tot('v4_n'), '{:.0f}')
        put(f'Ver{nm}DiffMax', 100 * max(V[n]['v4_diff'] / V[n]['v4_n'] for n in grp), '{:.0f}')
        put(f'Ver{nm}Total', (tot('v1_n') + tot('v2_n') + tot('v3_n') + tot('v5_n')) / 1e6, '{:.1f}')
    assert NUM['VerSixBad'] == '0', 'a verification check fails'

# ---------------------------------------------------------------- attacks (Exp. 9; ten values of alpha, eps_m = 0, delta = 0)
# attack_<t>.csv has one row per request, release and released mask with its probability p (x_attack.py). The belief factor of
# a row is the attacker's belief in the deleted value divided by the baseline P of the target attribute; alpha-Seal bounds it
# by alpha. attacks.csv: one row per table, release and alpha with, per attacker (dep: adversary of the model, ml: learned
# imputer): share of the requests whose factor exceeds alpha (exceed), mean, median, 95th percentile and maximum of the factor,
# mean belief in the deleted value, success of the top guess (hit), mean belief in the guess (guess). One, Min and All release
# the same mask for every alpha. Intervals: 95% bootstrap over the requests (2,000 resamples).
def wquant(x, w, q):
    o = np.argsort(x, kind='stable'); c = np.cumsum(w[o])
    return float(x[o][min(len(x) - 1, int(np.searchsorted(c, q * c[-1] - 1e-12)))])


rows, calib = [], []
for d, n in zip(SIX, NAMES):
    f = f'{F}/attack_{d}.csv'
    if not os.path.exists(f):
        continue
    A = pd.read_csv(f)
    if 'p' not in A.columns:
        continue
    nreq = int(A.i.max()) + 1; cnt = np.stack([np.bincount(b, minlength=nreq) for b in np.random.default_rng(20261123).integers(0, nreq, (2000, nreq))]).astype(float)
    for a in sorted(A[A.mech == 'Exp'].alpha.unique()):
        for m in ('One', 'Min', 'All', 'Exp', 'Gum'):
            g_ = A[(A.mech == m) & np.isclose(A.alpha, a if m in ('Exp', 'Gum') else 1.0)]
            w = g_.p.values; W_ = cnt[:, g_.i.values] * w                  # weights of the rows in every resample
            r = dict(dataset=d, name=n, mech=m, alpha=a, n=nreq, size=float((w * g_['size']).sum() / nreq), P=float((w * g_.P).sum() / nreq),
                     MR=par(n, m, a) if m in ('Exp', 'Gum') else {'One': 100.0, 'Min': 0.0, 'All': 100 - float(REQ[REQ.name == n].all_pct_of_min.iloc[0])}[m])
            for k in ('dep', 'ml'):
                fac = (g_[f'{k}_b'] / g_.P).values; ex = (fac > a + 1e-9).astype(float); hit = g_[f'{k}_hit'].values.astype(float)
                r[f'{k}_exceed'] = float((w * ex).sum() / nreq); r[f'{k}_hit'] = float((w * hit).sum() / nreq); r[f'{k}_belief'] = float((w * g_[f'{k}_b']).sum() / nreq)
                r[f'{k}_guess'] = float((w * g_[f'{k}_g']).sum() / nreq); r[f'{k}_fac_mean'] = float((w * fac).sum() / nreq)
                r[f'{k}_q50'], r[f'{k}_q95'], r[f'{k}_max'] = wquant(fac, w, 0.5), wquant(fac, w, 0.95), float(fac.max())
                for c_, v_ in ((f'{k}_exceed', ex), (f'{k}_hit', hit)):
                    r[f'{c_}_lo'], r[f'{c_}_hi'] = (float(x) for x in np.percentile((W_ * v_).sum(1) / W_.sum(1), [2.5, 97.5]))
                o = np.argsort(fac, kind='stable'); cs = np.cumsum(W_[:, o], axis=1)
                qb = fac[o][np.minimum(len(fac) - 1, (cs < 0.95 * cs[:, -1:] - 1e-12).sum(1))]
                r[f'{k}_q95_lo'], r[f'{k}_q95_hi'] = (float(x) for x in np.percentile(qb, [2.5, 97.5]))
            rows.append(r)
    # reliability of the stated beliefs: mean belief in the guess against the success of the guess, and the expected
    # calibration error over ten bins of the belief (all releases of the table, weighted by their probability)
    for k in ('dep', 'ml'):
        g, h, w = A[f'{k}_g'].values, A[f'{k}_hit'].values.astype(float), A.p.values
        b = np.minimum(9, (10 * g).astype(int)); ece = sum(w[b == j].sum() * abs((w * g)[b == j].sum() / w[b == j].sum() - (w * h)[b == j].sum() / w[b == j].sum()) for j in range(10) if (b == j).any()) / w.sum()
        calib.append(dict(name=n, attacker=k, belief_in_guess=100 * float((w * g).sum() / w.sum()), guess_correct=100 * float((w * h).sum() / w.sum()), ece=100 * float(ece)))
ATT = pd.DataFrame(rows)
if len(ATT) and ATT.name.nunique() == len(SIX):
    ATT.to_csv(f'{D}/attacks.csv', index=False); CAL = pd.DataFrame(calib); CAL.to_csv(f'{D}/attack_calibration.csv', index=False)
    ATA = sorted(ATT.alpha.unique()); put('AttAlphaN', len(ATA), '{:d}'); put('AttReq', int(ATT.n.iloc[0]), '{:,d}'); put('AttReqSix', int(ATT.n.iloc[0]) * len(SIX), '{:,d}')
    assert (ATT.n == ATT.n.iloc[0]).all()
    at = lambda n, m, c, a=1.25, sc=100.0: sc * float(ATT[(ATT.name == n) & (ATT.mech == m) & np.isclose(ATT.alpha, a)][c].iloc[0])
    fa = lambda v: f'{v:.0f}' if abs(v - round(v)) < 0.05 else f'{v:.1f}'
    f2 = '{:.2f}'
    # --- adversary of the model: the expected behavior, on every request
    put('AttDepMinFacMax', max(at(n, 'Min', 'dep_max', sc=1) for n in NAMES), f2)
    assert all(at(n, m, 'dep_max', a, 1) <= 1 + 1e-9 for n in NAMES for m in ('Min', 'All') for a in ATA), 'the adversary of the model exceeds P after Seal'
    assert all(at(n, m, 'dep_max', a, 1) <= a + 1e-9 and at(n, m, 'dep_exceed', a) == 0 for n in NAMES for m in ('Exp', 'Gum') for a in ATA), 'the adversary of the model exceeds alpha * P'
    v = [at(n, 'One', 'dep_q95', sc=1) for n in NAMES]; put('AttDepOneQLo', min(v), f2); put('AttDepOneQHi', max(v), f2)
    v = [at(n, 'One', 'dep_max', sc=1) for n in NAMES]; put('AttDepOneFacMax', max(v), f2)
    for a, k in [(1.1, 'A'), (1.25, 'B'), (1.6, 'C')]:
        v = [at(n, 'Exp', 'dep_max', a, 1) for n in NAMES]; put(f'AttDepExpFacLo{k}', min(v), f2); put(f'AttDepExpFacHi{k}', max(v), f2)
        v = [at(n, 'Gum', 'dep_max', a, 1) for n in NAMES]; put(f'AttDepGumFacHi{k}', max(v), f2)
        v = [at(n, 'One', 'dep_exceed', a) for n in NAMES]; put(f'AttSixDepOne{k}Lo', min(v), '{:.0f}'); put(f'AttSixDepOne{k}Hi', max(v), '{:.0f}')
    put('BoundBPct', 25, '{:d}')
    # --- learned imputer (outside the model): Seal is the control
    v = [at(n, 'One', 'ml_q95', sc=1) for n in NAMES]; put('AttMlOneQLo', min(v), f2); put('AttMlOneQHi', max(v), f2)
    v = [at(n, 'Min', 'ml_q95', sc=1) for n in NAMES]; put('AttMlMinQLo', min(v), f2); put('AttMlMinQHi', max(v), f2)
    put('AttMlMinAboveN', sum(x > 1 + 1e-9 for x in v), '{:d}')
    for a, k in [(1.1, 'A'), (1.25, 'B'), (1.6, 'C')]:
        for m in ('Exp', 'Gum'):
            v = [at(n, m, 'ml_q95', a, 1) for n in NAMES]; put(f'AttMl{m}QLo{k}', min(v), f2); put(f'AttMl{m}QHi{k}', max(v), f2); put(f'AttMl{m}QBelowN{k}', sum(x <= a + 1e-9 for x in v), '{:d}')
        for m in ('One', 'Min', 'All', 'Exp', 'Gum'):
            v = [at(n, m, 'ml_exceed', a) for n in NAMES]; put(f'AttMl{m}ExcLo{k}', fa(min(v))); put(f'AttMl{m}ExcHi{k}', fa(max(v))); put(f'AttMl{m}ExcMean{k}', np.mean(v))
    # from which alpha on does the 95th percentile of the imputer stay within the bound on every table?
    okA = [a for a in ATA if all(at(n, m, 'ml_q95', a2, 1) <= a2 + 1e-9 for n in NAMES for m in ('Exp', 'Gum') for a2 in ATA if a2 >= a - 1e-9)]
    put('AttMlWithinFrom', min(okA) if okA else float('nan'), '{:g}')
    low = [a for a in ATA if 1 < a < (min(okA) if okA else 9) - 1e-9]
    put('AttMlLowExpMax', fa(max([at(n, m, 'ml_exceed', a) for n in NAMES for m in ('Exp', 'Gum') for a in low] or [0])))
    put('AttMlLowMinMax', fa(max([at(n, 'Min', 'ml_exceed', a) for n in NAMES for a in low] or [0])))
    small = [a for a in ATA if 1 < a <= 1.1 + 1e-9]
    put('AttMlSmallExpMax', fa(max(at(n, m, 'ml_exceed', a) for n in NAMES for m in ('Exp', 'Gum') for a in small))); put('AttMlSmallMinMax', fa(max(at(n, 'Min', 'ml_exceed', a) for n in NAMES for a in small)))
    put('AttMlLowOverQ', max([at(n, m, 'ml_q95', a, 1) - a for n in NAMES for m in ('Exp', 'Gum') for a in low] or [0]), f2)
    # success of the top guess at alpha = 1.25 and the level alpha * P that the bound admits
    for k, nm in (('dep', 'Dep'), ('ml', 'Ml')):
        for m in ('One', 'Min', 'All', 'Exp', 'Gum'):
            v = [at(n, m, f'{k}_hit') for n in NAMES]; put(f'Hit{nm}{m}Mean', np.mean(v), '{:.0f}'); put(f'Hit{nm}{m}Lo', min(v), '{:.0f}'); put(f'Hit{nm}{m}Hi', max(v), '{:.0f}')
    put('HitBoundMean', np.mean([1.25 * at(n, 'Exp', 'P') for n in NAMES]), '{:.0f}')
    assert all(at(n, m, 'ml_hit') <= 1.25 * at(n, m, 'P') for n in NAMES for m in ('Exp', 'Gum')), 'the imputer names the deleted value more often than alpha * P at alpha = 1.25'
    # calibration of the stated beliefs
    cm = CAL[CAL.attacker == 'ml']; cd = CAL[CAL.attacker == 'dep']
    put('CalMlEceMax', cm.ece.max()); put('CalMlGapMax', (cm.belief_in_guess - cm.guess_correct).abs().max()); put('CalDepOverMin', (cd.belief_in_guess - cd.guess_correct).min())
    tex('A_attack_calibration', ' & \\multicolumn{3}{c}{Adversary of the model} & \\multicolumn{3}{c}{Learned imputer} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n'
        'Dataset & Belief in guess & Guess correct & ECE & Belief in guess & Guess correct & ECE \\\\',
        [[ds(n)] + [f1(float(CAL[(CAL.name == n) & (CAL.attacker == k)][c].iloc[0])) for k in ('dep', 'ml') for c in ('belief_in_guess', 'guess_correct', 'ece')] for n in NAMES], '@{}lrrrrrr@{}',
        pre='\\setlength{\\tabcolsep}{6pt}')

# ---------------------------------------------------------------- tables of the paper
# Table 2 (revision of 2026-11-25): the columns "No reduction" are gone; at alpha = 1.25 the table also shows the lower bound
# for strict masking privacy (LB, smallest mask certified on the database and on 8 sampled databases) and the value-adapted
# mask (VA, no bound), and the time per request with delta = 5% (K = 8 sampled databases). E = Exp (EMask), G = Gum (GMask).
hdr = (' & \\multicolumn{2}{c}{Hypergraph} & \\multicolumn{8}{c}{Mask reduction MR (\\%)} & \\multicolumn{5}{c}{Time per request (ms)} & Offline & \\multicolumn{3}{c}{Memory (KB)} \\\\\n'
       '\\cmidrule(lr){2-3}\\cmidrule(lr){4-11}\\cmidrule(lr){12-16}\\cmidrule(lr){17-17}\\cmidrule(l){18-20}\n'
       ' & & & \\multicolumn{2}{c}{$\\alpha = 1.1$} & \\multicolumn{4}{c}{$\\alpha = 1.25$} & \\multicolumn{2}{c}{$\\alpha = 1.6$} & \\multicolumn{3}{c}{$\\delta = 0$} & \\multicolumn{2}{c}{$\\delta = 5\\%$} & (s) & & & \\\\\n'
       '\\cmidrule(lr){4-5}\\cmidrule(lr){6-9}\\cmidrule(lr){10-11}\\cmidrule(lr){12-14}\\cmidrule(lr){15-16}\n'
       'Dataset & $|V|$ & $|E|$ & E & G & E & G & LB & VA & E & G & Min & E & G & E & G & E & Min & E & G \\\\')

OPTD = rd('optimality')
vaa = lambda n, a: float(REF[(REF.name == n) & np.isclose(REF.alpha_L, a)].MR_value_adapted.iloc[0])
lba = lambda n, a: float(OPTD[(OPTD.name == n) & np.isclose(OPTD.alpha, a)].MR_bound_8.iloc[0])
gsz = lambda n, c: float(T1D[T1D.name == n][c].iloc[0])   # size of the maximum hypergraph of a request, average over the requests
put('GraphVMin', T1D.cells.min(), '{:.0f}'); put('GraphVMax', T1D.cells.max(), '{:.0f}'); put('GraphEMin', T1D.edges_max.min(), '{:.0f}'); put('GraphEMax', T1D.edges_max.max(), '{:.0f}')


def t2(names, name):
    rows = []
    for n in names:
        assert par(n, 'Exp', 1.25) <= lba(n, 1.25) + 1e-6 <= vaa(n, 1.25) + 2e-6, f'LB must lie between Exp and VA on {n}'
        rows.append([ds(n), f"{gsz(n, 'cells'):.0f}", f"{gsz(n, 'edges_max'):.0f}"]
                    + [f1(par(n, m, 1.1)) for m in ('Exp', 'Gum')] + [f1(par(n, m, 1.25)) for m in ('Exp', 'Gum')] + [f1(lba(n, 1.25)), f1(vaa(n, 1.25))]
                    + [f1(par(n, m, 1.6)) for m in ('Exp', 'Gum')]
                    + [ft(ov(n, m)) for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD')] + [f"{ov(n, 'Exp', 'offline_s_per_attribute'):.1f}"] + [fk(ov(n, m, 'space_kb')) for m in ('Min', 'Exp', 'Gum')])
    tex(name, hdr, rows, '@{}l' + 'r' * 19 + '@{}', pre='\\setlength{\\tabcolsep}{2.8pt}')


t2(NAMES, 'A_mechs')


# Cost of a request (revision of 2026-11-27): written as T2cost and merged into T2 by p2b_revision.py; the mask reductions are in Figs. 9 and 10a-c
# and, for every table, in A_mechs. One row per table; E = Exp (EMask), G = Gum (GMask); time and memory at alpha = 1.25.
def t2cost(names, name):
    short = {'PoliceShootings': 'PoliceSh.'}
    h = (' & \\multicolumn{2}{c}{Hypergr.} & \\multicolumn{5}{c}{Time per request (ms)} & Offline & \\multicolumn{3}{c}{Memory (KB)} \\\\\n'
         '\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}\\cmidrule(lr){9-9}\\cmidrule(l){10-12}\n'
         ' & & & \\multicolumn{3}{c}{$\\delta = 0$} & \\multicolumn{2}{c}{$\\delta = 5\\%$} & (s) & & & \\\\\n'
         '\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\n'
         ' & $|V|$ & $|E|$ & Min & E & G & E & G & E & Min & E & G \\\\')
    rows = [[short.get(n, n), f"{gsz(n, 'cells'):.0f}", f"{gsz(n, 'edges_max'):.0f}"]
            + [ft(ov(n, m)) for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD')] + [f"{ov(n, 'Exp', 'offline_s_per_attribute'):.1f}"]
            + [fk(ov(n, m, 'space_kb')) for m in ('Min', 'Exp', 'Gum')] for n in names]
    tex(name, h, rows, '@{}lrr@{\\hspace{6pt}}rrr@{\\hspace{6pt}}rr@{\\hspace{6pt}}r@{\\hspace{6pt}}rrr@{}', size='\\scriptsize', pre='\\setlength{\\tabcolsep}{2.4pt}')


t2cost(NAMES, 'T2cost')   # merged into T2 (Table 1 of the paper) by p2b_revision.py

# ---------------------------------------------------------------- Exp. 3: the threshold L0 and the cost of bounding the dependency leakage
# The value-adapted mask is the smallest mask whose leakage on the actual database is within L0. What it still deletes,
# 100 - MR in percent of Min's mask, is what the bound on the dependency leakage costs without masking privacy.
PRI = rd('priors'); PT = PRI[PRI.target].P
refv = lambda n, a, c='MR_value_adapted': float(REF[(REF.name == n) & np.isclose(REF.alpha_L, a)][c].iloc[0])
for a, k in [(1.0, 'Zero'), (1.1, 'A'), (1.25, 'B'), (1.6, 'C')]:
    v = [refv(n, a) for n in NAMES]
    put(f'BndVa{k}Lo', min(v), '{:.0f}'); put(f'BndVa{k}Hi', max(v), '{:.0f}')
    put(f'BndCost{k}Lo', 100 - max(v), '{:.0f}'); put(f'BndCost{k}Hi', 100 - min(v), '{:.0f}')
    put(f'BndLzero{k}Lo', ((a - 1) * PT / (1 - PT)).min(), '{:.2f}'); put(f'BndLzero{k}Hi', ((a - 1) * PT / (1 - PT)).max(), '{:.2f}')
half = [100 * (refv(n, 1.1) - refv(n, 1.0)) / (refv(n, 1.6) - refv(n, 1.0)) for n in NAMES]
put('BndEarlyLo', min(half), '{:.0f}'); put('BndEarlyHi', max(half), '{:.0f}')
for n in NAMES:  # statements of the text
    v = [refv(n, a) for a in sorted(REF.alpha_L.unique())]
    assert all(b >= a - 1e-9 for a, b in zip(v, v[1:])), f'{n}: the value-adapted mask grows with alpha_L'
    assert all(refv(n, a) >= par(n, 'Exp', a) - 1e-6 and abs(refv(n, a, 'MR_robust') - par(n, 'Exp', a)) < 1e-4 for a in sorted(PAR.alpha.unique())), f'{n}: Exp (delta = 0) is not the smallest universally certified mask'
ABG = [1.0, 1.01, 1.02, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6]
rows = []
for n in NAMES:
    rows.append([ds(n), 'value-adapted'] + [f0(refv(n, a)) for a in ABG])
    rows.append(['', 'lower bound (strict, $\\delta = 0$)'] + [f0(float(OPT[(OPT.name == n) & np.isclose(OPT.alpha, a)].MR_bound_8.iloc[0])) for a in ABG])
    rows.append(['', '\\expalg{}'] + [f0(par(n, 'Exp', a)) for a in ABG])
tex('A_bound', ['Dataset', 'Mask'] + [f'{a:g}' for a in ABG], rows, '@{}ll' + 'r' * len(ABG) + '@{}', pre='\\setlength{\\tabcolsep}{4pt}')

# ---------------------------------------------------------------- lower bound for strict masking privacy (delta = 0, the default)
# Prop. 5.2, consequence (b): with eps_m = 0 and delta = 0, a mechanism that certifies with the dependency leakage releases only masks certified on every database of C(D). The smallest mask that is
# certified on D and on its sampled databases is therefore a lower bound for every such mechanism; at_bound counts the requests
# on which Exp (delta = 0) attains it.
INT = rd('intervals')
PAIR = rd('paired'); pq = lambda n, key: PAIR[(PAIR.name == n) & PAIR.quantity.str.startswith(key)].iloc[0]
for n in THREE:   # price of masking privacy with the interval of the difference on the same requests
    r_ = pq(n, 'price'); assert abs(r_.pp - pr(n, 'Exp', 'price')) < 0.05, n
    put(f'PriceCi{L[n]}Lo', r_.lo); put(f'PriceCi{L[n]}Hi', r_.hi); assert r_.lo > 0
d5_ = [pq(n, 'Exp, delta = 5%') for n in NAMES]; put('DeltaPairLo', min(r_.lo for r_ in d5_)); put('DeltaPairHi', max(r_.hi for r_ in d5_))
tex('A_paired', ['Dataset', 'Price of masking privacy', '$\\delta = 5\\%$ against $\\delta = 0$ (\\expalg{})', '\\expalg{} against \\gumalg{}'],
    [[ds(n)] + [(lambda r_: f"{r_.pp:.1f} [{r_.lo:.1f}, {r_.hi:.1f}]")(pq(n, k)) for k in ('price', 'Exp, delta = 5%', 'Exp minus Gum')] for n in NAMES], '@{}lrrr@{}', pre='\\setlength{\\tabcolsep}{8pt}')
ob = lambda a, c: OPT[np.isclose(OPT.alpha, a)].set_index('name')[c]
for a, k in [(1.1, 'A'), (1.25, 'B'), (1.6, 'C')]:
    put(f'OptShare{k}', 100 * ob(a, 'at_bound_8').sum() / ob(a, 'requests').sum(), '{:.0f}')
sh = (100 * ob(1.25, 'at_bound_8') / ob(1.25, 'requests')).sort_values(); put('OptLowName', sh.index[0]); put('OptLow', sh.iloc[0], '{:.0f}')
put('OptRestLo', sh.iloc[1], '{:.0f}'); put('OptRestHi', sh.iloc[-1], '{:.0f}'); put('OptGapLo', ob(1.25, 'gap_cells_8').min()); put('OptGapHi', ob(1.25, 'gap_cells_8').max())
put('OptWorlds', 8, '{:d}'); put('OptReq', int(ob(1.25, 'requests').sum()), '{:d}')
for k in (4, 8):   # the bound tightens, and the share grows, with every sampled database
    assert (OPT[f'at_bound_{k}'] >= OPT[f'at_bound_{ {4: 0, 8: 4}[k]}']).all()
tex('A_optimality', ' & \\multicolumn{3}{c}{$\\alpha = 1.1$} & \\multicolumn{3}{c}{$\\alpha = 1.25$} & \\multicolumn{3}{c}{$\\alpha = 1.6$} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\n'
    'Dataset & \\expalg{} & bound & at bound & \\expalg{} & bound & at bound & \\expalg{} & bound & at bound \\\\',
    [[ds(n)] + sum([[f1(ob(a, 'MR_univ')[n]), f1(ob(a, 'MR_bound_8')[n]), f"{100 * ob(a, 'at_bound_8')[n] / ob(a, 'requests')[n]:.0f}\\%"] for a in (1.1, 1.25, 1.6)], []) for n in NAMES],
    '@{}lrrrrrrrrr@{}', pre='\\setlength{\\tabcolsep}{5pt}')
# 95% bootstrap intervals of the mask reduction over the requests
INT['half'] = (INT.hi - INT.lo) / 2; I3 = INT[INT.alpha.isin([1.1, 1.25, 1.6]) & INT.mech.isin(['Exp', 'Gum'])]
hw = I3.groupby('name').half.max().sort_values(); put('CiMaxName', hw.index[-1]); put('CiMax', hw.iloc[-1]); put('CiRestMax', hw.iloc[-2]); put('CiRestMin', hw.iloc[0])
iv = lambda n, m, a: (lambda r: f"{f0(r.MR)} [{f0(r.lo)}, {f0(r.hi)}]")(INT[(INT.name == n) & (INT.mech == m) & np.isclose(INT.alpha, a)].iloc[0])
tex('A_intervals', ' & \\multicolumn{2}{c}{$\\alpha = 1.1$} & \\multicolumn{2}{c}{$\\alpha = 1.25$} & \\multicolumn{2}{c}{$\\alpha = 1.6$} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}\n'
    'Dataset & \\expalg{} & \\gumalg{} & \\expalg{} & \\gumalg{} & \\expalg{} & \\gumalg{} \\\\',
    [[ds(n)] + [iv(n, m, a) for a in (1.1, 1.25, 1.6) for m in ('Exp', 'Gum')] for n in NAMES], '@{}lrrrrrr@{}', pre='\\setlength{\\tabcolsep}{6pt}')


tex('A_price', ['Dataset', 'Value-adapted', 'Lower bound', '\\expalg{}', '\\gumalg{}', 'Price', 'Open'],
    [[ds(n), f1(pr(n, 'Exp', 'value_adapted')), f1(pr(n, 'Exp', 'bound')), f1(pr(n, 'Exp', 'MR')), f1(pr(n, 'Gum', 'MR')), f1(pr(n, 'Exp', 'price')), f1(pr(n, 'Exp', 'open'))] for n in NAMES],
    '@{}lrrrrrr@{}', pre='\\setlength{\\tabcolsep}{6pt}')

# ---------------------------------------------------------------- per target attribute (eps_m = 0, delta = 0: the mask depends only on the attribute)
BA = rd('by_attribute').merge(PRI[['name', 'attribute', 'P']], on=['name', 'attribute'])
assert (BA[['min_mask', 'robust_exp', 'robust_gum']].round(9) % 1 == 0).all().all(), 'the mask size differs between requests on the same target attribute'
B25 = BA[np.isclose(BA.alpha, 1.25)].copy(); B25['save'] = 100 * (1 - B25.robust_exp / B25.min_mask)
put('TgtN', len(B25), '{:d}'); put('TgtSavedN', int((B25.save > 0).sum()), '{:d}'); put('TgtSaveMedian', B25.save.median(), '{:.0f}'); put('TgtSaveMax', B25.save.max(), '{:.0f}')
put('TgtNoneN', int((B25.robust_exp == 0).sum()), '{:d}')             # attributes for which no auxiliary cell is deleted at alpha = 1.25
wsave = lambda g: 100 * (1 - (g.robust_exp * g.requests).sum() / (g.min_mask * g.requests).sum())
put('TgtSaveLowP', wsave(B25[B25.P < 0.3]), '{:.0f}'); put('TgtSaveHighP', wsave(B25[B25.P >= 0.3]), '{:.0f}'); put('TgtLowPN', int((B25.P < 0.3).sum()), '{:d}')
bsz = lambda n, A_, a, c: float(BA[(BA.name == n) & (BA.attribute == A_) & np.isclose(BA.alpha, a)][c].iloc[0])
tex('A_by_attribute', ' & & & & \\multicolumn{3}{c}{\\expalg{}} & \\multicolumn{3}{c}{\\gumalg{}} \\\\\n\\cmidrule(lr){5-7}\\cmidrule(l){8-10}\nDataset & Target attribute & $P$ & $|\\Mdet|$ & 1.1 & 1.25 & 1.6 & 1.1 & 1.25 & 1.6 \\\\',
    [[ds(n) if j == 0 else '', A_.replace('_', '\\_'), f'{P_:.2f}', f'{bsz(n, A_, 1.25, "min_mask"):.0f}'] + [f'{bsz(n, A_, a, c):.0f}' for c in ('robust_exp', 'robust_gum') for a in (1.1, 1.25, 1.6)]
     for n in NAMES for j, (A_, P_) in enumerate(B25[B25.name == n].sort_values('P')[['attribute', 'P']].itertuples(index=False))], '@{}llrrrrrrrr@{}', pre='\\setlength{\\tabcolsep}{5pt}')

# ---------------------------------------------------------------- tables of the appendix (six tables)
AG = [1.0, 1.05, 1.1, 1.25, 1.4, 1.6]
tex('A_pareto', ['Dataset'] + [f'$\\alpha = {a:g}$' for a in AG] + ['\\allalg{}'],
    [[ds(n)] + [f"{f0(par(n, 'Exp', a))} / {f0(par(n, 'Gum', a))}" for a in AG] + [f"{float(REQ[REQ.name == n].all_pct_of_min.iloc[0]):.0f}"] for n in NAMES], '@{}l' + 'r' * (len(AG) + 1) + '@{}')
tex('A_delta', ' & \\multicolumn{4}{c}{\\expalg{}} & \\multicolumn{4}{c}{\\gumalg{}} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(l){6-9}\nDataset & ' + ' & '.join(f'{100 * d_:g}\\%' for d_ in DELTAS) + ' & ' + ' & '.join(f'{100 * d_:g}\\%' for d_ in DELTAS) + ' \\\\',
    [[ds(n)] + [f1(abm(n, m, d_)) for m in ('Exp', 'Gum') for d_ in DELTAS] for n in NAMES], '@{}l' + 'r' * 8 + '@{}', pre='\\setlength{\\tabcolsep}{6pt}')
tex('A_order', ['Dataset', 'One-pass (\\gumalg{})', 'Schema', 'Random'], [[ds(n)] + [f1(O1.loc[n, o]) for o in ('one-pass', 'schema', 'random')] for n in NAMES], '@{}lrrr@{}')
tex('A_overheads', ' & & & \\multicolumn{3}{c}{Time (ms), $\\delta = 0$} & \\multicolumn{2}{c}{Time (ms), $\\delta = 5\\%$} & \\multicolumn{3}{c}{Leakage computations} & \\multicolumn{3}{c}{Memory (KB), $\\delta = 0$} & \\multicolumn{2}{c}{Memory (KB), $\\delta = 5\\%$} & \\\\\n'
    '\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-11}\\cmidrule(lr){12-14}\\cmidrule(lr){15-16}\n'
    'Dataset & $z$ & Offline (s) & Min & E & G & E & G & $\\mathcal{H}_{\\max}$, G & Sampled, E & Sampled, G & Min & E & G & E & G & Offline table \\\\',   # E = Exp (EMask), G = Gum (GMask)
    [[ds(n), f"{ov(n, 'Gum', 'z'):.1f}", f"{ov(n, 'Exp', 'offline_s_per_attribute'):.2f}"] + [ft(ov(n, m)) for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD')]
     + [f"{ov(n, 'Gum', 'evals_hmax'):.0f}", f"{ov(n, 'ExpD', 'evals_sampled'):,.0f}".replace(',', '{,}'), f"{ov(n, 'GumD', 'evals_sampled'):.0f}"]
     + [fk(ov(n, m, 'space_kb')) for m in ('Min', 'Exp', 'Gum', 'ExpD', 'GumD')] + [fk(ov(n, 'Exp', 'offline_table_kb'))] for n in NAMES], '@{}l' + 'r' * 16 + '@{}', pre='\\setlength{\\tabcolsep}{2.7pt}')
tex('A_split', ' & & \\multicolumn{6}{c}{$\\alpha = 1.2$} & \\multicolumn{6}{c}{$\\alpha = 1.4$} & \\multicolumn{6}{c}{$\\alpha = 1.6$} \\\\\n\\cmidrule(lr){3-8}\\cmidrule(lr){9-14}\\cmidrule(l){15-20}\nDataset & ' + ' & 0 & 10 & 25 & 50 & 75 & 100' * 3 + ' \\\\',
    [[ds(n) if m == 'Exp' else '', f'\\{m.lower()}alg{{}}'] + [f0(S0.loc[(n, m, a), sh]) for a in (1.2, 1.4, 1.6) for sh in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)] for n in NAMES for m in ('Exp', 'Gum')],
    '@{}ll' + 'r' * 18 + '@{}', pre='\\setlength{\\tabcolsep}{3.2pt}')
if len(V) == len(SIX):
    c = lambda x: f'{int(x):,}'.replace(',', '{,}')
    tex('A_verify', ['Dataset', 'Req.', 'C1', 'C2', 'C3', 'C4', 'Viol.', 'Gap', 'Ratio', 'Fail (\\%)', 'Differs (\\%)', 'TV (\\%)'],
        [[ds(n), int(V[n]['requests']), c(V[n]['v1_n']), c(V[n]['v2_n']), c(V[n]['v3_n']), c(V[n]['v5_n']), int(V[n]['v1_bad'] + V[n]['v2_bad'] + V[n]['v3_bad'] + V[n]['v5_bad']),
          f"{V[n]['v1_gap']:.3f}", f"{V[n]['v3_max_ratio']:.2f}", f"{100 * V[n]['v5_max']:.1f}", f"{100 * V[n]['v4_diff'] / V[n]['v4_n']:.0f}", f"{100 * V[n]['tv_max_valid']:.1f}"] for n in NAMES], '@{}l' + 'r' * 11 + '@{}')
if len(ATT) and ATT.name.nunique() == len(SIX):
    AS = (1.1, 1.25, 1.6); MS = ('One', 'Min', 'Exp', 'Gum')
    hd = lambda what: (' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{$\\alpha = {a:g}$}}' for a in AS) + ' \\\\\n' + ''.join(f'\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}' for i in range(len(AS))) + '\n'
                       'Dataset' + ' & \\onealg{} & \\minalg{} & \\expalg{} & \\gumalg{}' * len(AS) + ' \\\\')
    for k in ('dep', 'ml'):   # 95th percentile of the belief factor; share of the requests above the bound
        tex(f'A_attack_{k}_factor', hd(k), [[ds(n)] + [f"{at(n, m, f'{k}_q95', a, 1):.2f}" for a in AS for m in MS] for n in NAMES], '@{}l' + 'r' * 12 + '@{}', pre='\\setlength{\\tabcolsep}{5pt}')
        tex(f'A_attack_{k}', hd(k), [[ds(n)] + [fa(at(n, m, f'{k}_exceed', a)) for a in AS for m in MS] for n in NAMES], '@{}l' + 'r' * 12 + '@{}', pre='\\setlength{\\tabcolsep}{5pt}')

# ---------------------------------------------------------------- statements of the text that rely on an order of the numbers
fl = lambda k: float(NUM[k].replace('{,}', ''))
assert fl('PriceGv') <= fl('PricePs') <= fl('PriceHi'), 'range "Gv to Hi" of the price is not min to max'
open(path('paper', 'sub', 'numbers.tex'), 'w').write('% generated by experiments/p2_tables.py - do not edit\n' + ''.join(f'\\newcommand{{\\ev{k}}}{{{v}}}\n' for k, v in sorted(NUM.items())))
json.dump(NUM, open(path('paper', 'sub', 'numbers.json'), 'w'), indent=1, sort_keys=True)
print(len(NUM), 'macros;', 'verification' if len(V) == len(SIX) else 'NO verification yet;', 'attacks' if len(ATT) and ATT.name.nunique() == len(SIX) else 'NO attacks yet')
for k in sorted(NUM):
    print(f'{k}={NUM[k]}', end='  ')
print()
