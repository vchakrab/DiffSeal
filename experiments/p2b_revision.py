"""Tables and number macros of the revision of 2026-11-25 (Exps. 5 and 11, App. E): eps_m alone and
stability to Sigma. Reads paper/sub/data/{epsm,sigma,sigma_cross_lhs2_vs_lhs3}.csv.
Writes paper/sub/tables/A_epsm.tex, A_sigma.tex and paper/sub/numbers_rev.tex (macros \\ev<Name>).
Usage: python p2b_revision.py"""
import json, os
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import path

D = path('paper', 'sub', 'data'); TEX = path('paper', 'sub', 'tables'); NUM = {}
rd = lambda f: pd.read_csv(f'{D}/{f}.csv')
f1 = lambda v: '0.0' if abs(v) < 0.05 else f'{v:.1f}'


def put(k, v, fmt='{:.1f}'):
    NUM[k] = v if isinstance(v, str) else fmt.format(v)


def tex(name, header, rows, align, pre='\\setlength{\\tabcolsep}{4pt}'):
    L = ['\\footnotesize', pre, f'\\begin{{tabular}}{{{align}}}', '\\toprule', header, '\\midrule'] + [' & '.join(map(str, r)) + ' \\\\' for r in rows] + ['\\bottomrule', '\\end{tabular}']
    open(f'{TEX}/{name}.tex', 'w').write('\n'.join(L) + '\n')


# ---- eps_m alone (alpha_L fixed, delta = delta_ext)
E = rd('epsm'); E['eps_r'] = E.eps_m.round(2)
mono = E.sort_values('eps_m').groupby(['name', 'mech', 'alpha_L']).MR.apply(lambda s: bool((np.diff(s.values) >= -1e-9).all()))
assert mono.all(), 'the mask reduction must not fall as eps_m grows'
put('EpsmCases', len(mono), '{:d}')
g = E.pivot_table(index=['name', 'mech', 'alpha_L'], columns='eps_r', values='MR')
put('EpsmGainLnMax', (g[0.47] - g[0.0]).max()); put('EpsmGainTwoMax', (g[2.0] - g[0.0]).max())
a = E[np.isclose(E.eps_m, 0)].pivot_table(index=['name', 'mech'], columns='alpha_L', values='MR')
put('EpsmAlphaGainMax', (a[1.25] - a[1.1]).max(), '{:.0f}')
EPS = sorted(E.eps_r.unique()); names = list(dict.fromkeys(E.name))
hdr = 'Dataset & Mech. & ' + ' & '.join(f'${e:g}$' if e != 0.47 else '$\\ln 1.6$' for e in EPS) + ' \\\\'
rows = [[n, {'Exp': '\\expalg{}', 'Gum': '\\gumalg{}'}[m]] + [f1(g.loc[(n, m, 1.25), e]) for e in EPS] for n in names for m in ('Exp', 'Gum')]
tex('A_epsm', ' & & \\multicolumn{%d}{c}{$\\varepsilon_m$} \\\\\n\\cmidrule(l){3-%d}\n' % (len(EPS), len(EPS) + 2) + hdr, rows, '@{}ll' + 'r' * len(EPS) + '@{}')

# ---- sensitivity to the RDRs (three focus tables)
S = rd('sigma'); X = rd('sigma_cross_lhs2_vs_lhs3')
lab = dict(lhs1='$|X|\\le1$, 95\\%', base='$|X|\\le2$, 95\\% (paper)', lhs3='$|X|\\le3$, 95\\%', zw0='$|X|\\le2$, point estimate', zw90='$|X|\\le2$, 90\\%', zw99='$|X|\\le2$, 99\\%')
T3 = list(dict.fromkeys(S.name)); base = S[S.tag == 'base'].set_index('name')
dev = max(abs(r['MR_Exp_1.25'] - base.loc[r['name'], 'MR_Exp_1.25']) for _, r in S.iterrows())
devg = max(abs(r['MR_Gum_1.25'] - base.loc[r['name'], 'MR_Gum_1.25']) for _, r in S.iterrows())
put('SigmaDevMax', max(dev, devg)); put('SigmaSettings', S.tag.nunique() - 1, '{:d}')
l3 = S[S.tag == 'lhs3'].set_index('name'); put('SigmaLhsThreeExtraMax', int((l3.rdrs - base.rdrs).max()), '{:d}')
put('SigmaLhsThreeTablesChanged', int(((l3.rdrs - base.rdrs) > 0).sum()), '{:d}')
put('SigmaCrossAboveMax', X[['above_Exp', 'above_Gum']].max().max())
assert X[['above_Exp', 'above_Gum']].max().max() < 1e-7, 'the text of Exp. 11 states that a released mask exceeds the bound under |X|<=3 with probability below 1e-9 (1e-7 percent)'
hdr = 'Setting & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{n}}}' for n in T3) + ' \\\\\n' + ''.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(len(T3))) + '\n' \
      + ' & ' + ' & '.join(['$|\\Sigma|$ & \\textsc{E} & \\textsc{G}'] * len(T3)) + ' \\\\'
rows = [[lab[t]] + sum([[int(S[(S.tag == t) & (S.name == n)].rdrs.iloc[0]), f1(S[(S.tag == t) & (S.name == n)]['MR_Exp_1.25'].iloc[0]), f1(S[(S.tag == t) & (S.name == n)]['MR_Gum_1.25'].iloc[0])] for n in T3], [])
        for t in ['lhs1', 'base', 'lhs3', 'zw0', 'zw90', 'zw99']]
tex('A_sigma', hdr, rows, '@{}l' + 'rrr' * len(T3) + '@{}')

# ---- HoloClean as a third attacker (Exp. 9; x_holoclean_eval.py)
if os.path.exists(f'{D}/holoclean.csv'):
    H = rd('holoclean'); Hc, Hr = H[H.calibrated], H[~H.calibrated]
    pct = lambda df, m: 100 * df[df.mech == m].exceed
    put('HcReq', int(H.requests.iloc[0]), '{:d}'); put('HcCal', int(H.calib_requests.iloc[0]), '{:d}'); put('HcTables', H.name.nunique(), '{:d}')
    put('HcOneLo', pct(Hc, 'One').min(), '{:.0f}'); put('HcOneHi', pct(Hc, 'One').max(), '{:.0f}')
    put('HcRawOneLo', pct(Hr, 'One').min(), '{:.0f}'); put('HcRawOneHi', pct(Hr, 'One').max(), '{:.0f}')
    put('HcMinMax', pct(Hc, 'Min').max(), '{:.0f}'); put('HcExpMax', pct(Hc, 'Exp').max(), '{:.0f}'); put('HcGumMax', pct(Hc, 'Gum').max(), '{:.0f}')
    put('HcMechMax', max(pct(Hc, 'Exp').max(), pct(Hc, 'Gum').max()), '{:.0f}')
    put('HcRawMechMax', max(pct(Hr, m).max() for m in ('Min', 'Exp', 'Gum')), '{:.0f}')
    put('HcMechFacMax', Hc[Hc.mech.isin(['Exp', 'Gum'])].max_factor.max(), '{:.2f}')
    put('HcMinFacMax', Hc[Hc.mech == 'Min'].max_factor.max(), '{:.2f}')
    put('HcRawMechFacMean', Hr[Hr.mech.isin(['Min', 'Exp', 'Gum'])].mean_factor.mean(), '{:.2f}')
    put('HcHitOne', 100 * Hc[Hc.mech == 'One'].hit.mean(), '{:.0f}'); put('HcHitExp', 100 * Hc[Hc.mech == 'Exp'].hit.mean(), '{:.0f}')
    nd = Hc.set_index(['name', 'mech']).no_distribution                 # text (App. E): requests without a distribution from HoloClean
    assert nd[('VietNamH', 'Min')] == Hc.requests.iloc[0] and set(nd[nd > 0].index) == {('VietNamH', 'Min'), ('GSSvocab', 'Min')}
    put('HcNoDistGv', int(nd[('GSSvocab', 'Min')]), '{:d}')
    put('HcHitMin', 100 * Hc[Hc.mech == 'Min'].hit.mean(), '{:.0f}')
    XL = dict(One='One', Min='\\minalg{}', Exp='\\expalg{}', Gum='\\gumalg{}')
    rows = []
    for n in dict.fromkeys(H.name):
        for j, m in enumerate(('One', 'Min', 'Exp', 'Gum')):
            r = Hr[(Hr.name == n) & (Hr.mech == m)].iloc[0]; c = Hc[(Hc.name == n) & (Hc.mech == m)].iloc[0]
            rows.append([n if j == 0 else '', XL[m], f'{r.mean_size:.1f}', f'{100 * r.exceed:.0f}', f'{100 * c.exceed:.0f}', f'{c.mean_factor:.2f}', f'{c.p95_factor:.2f}', f'{c.max_factor:.2f}', f'{100 * c.hit:.0f}'])
    tex('A_holoclean', ' & & & \\multicolumn{2}{c}{Above (\\%)} & \\multicolumn{3}{c}{Belief factor (cal.)} & \\\\\n\\cmidrule(lr){4-5}\\cmidrule(lr){6-8}\n'
        'Dataset & Release & $|M|$ & raw & cal. & mean & 95\\% & max & Hit (\\%) \\\\', rows, '@{}llrrrrrrr@{}', pre='\\setlength{\\tabcolsep}{3.5pt}')
# ---- Exp. 9: comparison between the deletion methods (x_attack_paired.py)
if os.path.exists(f'{D}/attack_paired.csv'):
    Q = rd('attack_paired'); I, Hh = Q[Q.attacker == 'imputer'], Q[Q.attacker == 'HoloClean']
    put('PairImpMax', 100 * I['diff'].max()); put('PairImpMin', 100 * I['diff'].min())
    put('PairImpOneLo', 100 * I.one_minus_min.min(), '{:.0f}'); put('PairImpOneHi', 100 * I.one_minus_min.max(), '{:.0f}')
    put('GapImpLo', 100 * I.gap_closed.min(), '{:.0f}'); put('GapImpHi', 100 * I.gap_closed.max(), '{:.0f}')
    assert (I.diff_lo > -0.01).all(), 'the text does not claim that EMask or GMask leak less than Min to the imputer'
    ns = Hh.groupby('name').diff_lo.max() <= 0                    # HoloClean: no significant increase over Min for EMask and GMask
    put('HcPairNsN', int(ns.sum()), '{:d}'); put('HcPairTablesN', len(ns), '{:d}')
    sig = list(ns[~ns].index); put('HcPairSigNames', ' and '.join(sig) if sig else 'none')
    put('HcPairSigMax', 100 * Hh[Hh.name.isin(sig)]['diff'].max() if sig else 0.0, '{:.0f}')
    put('HcPairOneLo', 100 * Hh[Hh.one_minus_min > 0].one_minus_min.min(), '{:.0f}'); put('HcPairOneHi', 100 * Hh.one_minus_min.max(), '{:.0f}')
    for att, X_, k in (('imputer', I, 'Imp'), ('HoloClean', Hh, 'Hc')):
        mo = X_.groupby('name').min_own.first(); me = X_.groupby('name').mech_own.max()
        fo = '{:.1f}' if k == 'Imp' else '{:.0f}'                  # the imputer attacks 1,000 requests per table, HoloClean 100
        put(f'Own{k}MinLo', 100 * mo.min(), fo); put(f'Own{k}MinHi', 100 * mo.max(), fo)
        put(f'Own{k}MechLo', 100 * me.min(), fo); put(f'Own{k}MechHi', 100 * me.max(), fo)
        put(f'Own{k}BetterN', int((me < mo).sum()), '{:d}')
    f0_ = lambda v: f'{100 * v:.1f}' if 100 * v < 10 else f'{100 * v:.0f}'
    ci_ = lambda r: f"{100 * r['diff']:+.1f} [{100 * r.diff_lo:+.1f}, {100 * r.diff_hi:+.1f}]".replace('+0.0', '0.0').replace('-0.0', '0.0')
    gc_ = lambda r: '--' if pd.isna(r.gap_closed) else f'{100 * r.gap_closed:.0f}'
    rows = []
    for n in dict.fromkeys(Q.name):
        for j, att in enumerate(('imputer', 'HoloClean')):
            e = Q[(Q.name == n) & (Q.attacker == att) & (Q.mech == 'Exp')].iloc[0]; g = Q[(Q.name == n) & (Q.attacker == att) & (Q.mech == 'Gum')].iloc[0]
            rows.append([n if j == 0 else '', att, f0_(e.one), f0_(e['min']), f0_(e.mech_rate), ci_(e), gc_(e), f0_(g.mech_rate), ci_(g), gc_(g),
                         f0_(e.min_own), f0_(e.mech_own), f0_(g.mech_own)])
    tex('A_attack_paired', ' & & & & \\multicolumn{3}{c}{\\expalg{}} & \\multicolumn{3}{c}{\\gumalg{}} & \\multicolumn{3}{c}{Own bound} \\\\\n'
        '\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-13}\n'
        'Dataset & Attacker & One & \\minalg{} & Rate & $\\Delta$ to \\minalg{} [95\\%] & Gap & Rate & $\\Delta$ to \\minalg{} [95\\%] & Gap & \\minalg{} & E & G \\\\',
        rows, '@{}llrrrlrrlrrrr@{}', pre='\\setlength{\\tabcolsep}{3pt}')
# ---- Table of the attacks (Sec. 6, Exp. 9; replaces the figure attacks.pdf): share (%) of the requests above 1.25 P.
# One column: one row per table; the adversary of the model with the releases One and Min/E/G (one column: it never
# exceeds the bound after Min, E or G, by Thm. 4.2; asserted below, the column shows the largest of the three), the learned imputer and HoloClean with the releases One, Min, E (EMask), G (GMask).
# Shaded cells: darker = more requests above the bound. ATT_CMAP selects the matplotlib colormap of the shading.
ATT_CMAP = os.environ.get('ATT_CMAP', 'Greys')
if os.path.exists(f'{D}/attacks.csv') and os.path.exists(f'{D}/holoclean.csv'):
    import matplotlib; matplotlib.use('Agg')
    AT_, HC_ = rd('attacks'), rd('holoclean'); RD = matplotlib.colormaps[ATT_CMAP]; VMAX = 50.0
    NM = list(dict.fromkeys(AT_.name)); MS_ = ('One', 'Min', 'Exp', 'Gum')
    SHORT_ = {'PoliceShootings': 'PoliceSh.'}
    def cell(v, whole=False):
        if v < 0.05:
            return '0'
        x = 0.05 + 0.6 * min(v, VMAX) / VMAX
        r, g, b_ = (int(round(255 * c)) for c in RD(x)[:3])
        txt = f'{v:.1f}' if v < 10 and not whole else f'{v:.0f}'
        dark = 0.299 * r + 0.587 * g + 0.114 * b_ < 140
        return f'\\cellcolor[RGB]{{{r},{g},{b_}}}' + (f'\\textcolor{{white}}{{{txt}}}' if dark else txt)
    def val(n, m, k):
        if k == 'hc':
            return 100 * float(HC_[(HC_.name == n) & (HC_.mech == m) & HC_.calibrated].exceed.iloc[0])
        x = AT_[(AT_.name == n) & (AT_.mech == m) & np.isclose(AT_.alpha, 1.25)].iloc[0]; return 100 * float(x[f'{k}_exceed'])
    for n in NM:                                                    # the adversary of the model never exceeds the bound after a mask
        assert all(val(n, m, 'dep') < 0.05 for m in ('Min', 'Exp', 'Gum')), n
    body = [SHORT_.get(n, n) + ' & ' + cell(val(n, 'One', 'dep')) + ' & ' + cell(max(val(n, m, 'dep') for m in ('Min', 'Exp', 'Gum')))
            + ''.join(' & ' + cell(val(n, m, k), whole=k == 'hc') for k in ('ml', 'hc') for m in MS_) + ' \\\\' for n in NM]
    T_ = ['\\scriptsize', '\\setlength{\\tabcolsep}{2.4pt}',
          '\\begin{tabular}{@{}l@{\\hspace{4pt}}rc@{\\hspace{6pt}}rrrr@{\\hspace{6pt}}rrrr@{}}', '\\toprule',
          ' & \\multicolumn{2}{c}{Model} & \\multicolumn{4}{c}{Imputer} & \\multicolumn{4}{c}{HoloClean} \\\\',
          '\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(l){8-11}',
          ' & One & Min/E/G & One & Min & E & G & One & Min & E & G \\\\', '\\midrule'] + body + ['\\bottomrule', '\\end{tabular}']
    open(f'{TEX}/T_attacks.tex', 'w').write('\n'.join(T_) + '\n')

# ---- Table 1 of the paper (T2.tex, revision of 2026-11-27): the datasets (T1s), the cost of a request (T2cost) and the
# attacks (T_attacks) side by side, one row per table. Bold rules separate the three blocks, every second row is shaded.
# The cells are copied from the three generated tables, so the numbers are those of p0_datasets.py, p2_tables.py and above.
def _rows(name):
    L = open(f'{TEX}/{name}.tex').read().split('\n'); i = L.index('\\midrule'); j = L.index('\\bottomrule')
    return [[c.strip() for c in l.rstrip().rstrip('\\').rstrip().split(' & ')] for l in L[i + 1:j]]
if all(os.path.exists(f'{TEX}/{n}.tex') for n in ('T1s', 'T2cost', 'T_attacks')):
    R1, R2, R3 = _rows('T1s'), _rows('T2cost'), _rows('T_attacks')
    assert len(R1) == len(R2) == len(R3) and all(len(r) == 9 for r in R1) and all(len(r) == 12 for r in R2) and all(len(r) == 11 for r in R3)
    V = '!{\\vrule width 0.9pt}'
    hd = ['\\toprule',
          ' & \\multicolumn{8}{c' + V + '}{Dataset} & \\multicolumn{11}{c' + V + '}{Overheads of a request} & \\multicolumn{10}{c}{Requests (\\%) above $\\alpha P$} \\\\',
          '\\cmidrule(lr){2-9}\\cmidrule(lr){10-20}\\cmidrule(l){21-30}',
          ' & & & & & & & & & \\multicolumn{2}{c}{Hypergr.} & \\multicolumn{5}{c}{Time (ms)} & Offl. & \\multicolumn{3}{c' + V + '}{Memory (KB)} & '
          '\\multicolumn{2}{c}{Model} & \\multicolumn{4}{c}{Imputer} & \\multicolumn{4}{c}{HoloClean} \\\\',
          '\\cmidrule(lr){10-11}\\cmidrule(lr){12-16}\\cmidrule(lr){17-17}\\cmidrule(lr){18-20}\\cmidrule(lr){21-22}\\cmidrule(lr){23-26}\\cmidrule(l){27-30}',
          '\\rule{0pt}{8pt} & Content & Tuples & Attr. & $|\\Sigma|$ & Tgt. & $P$ & Dens. & $|\\Mdet|$ & $|V|$ & $|E|$ & Min & E & G & E$_\\delta$ & G$_\\delta$ & E (s) & Min & E & G & '
          'One & Min/E/G & One & Min & E & G & One & Min & E & G \\\\', '\\midrule']
    body = []
    for k, (a, b, c) in enumerate(zip(R1, R2, R3)):
        assert a[0].startswith(b[0].rstrip('.')) and b[0] == c[0], (a[0], b[0], c[0])   # same table in the same row
        body.append(('\\rowcolor{zebrablue}' if k % 2 == 1 else '') + ' & '.join(a + b[1:] + c[1:]) + ' \\\\')
    T_ = ['\\definecolor{zebrablue}{RGB}{234,240,248}', '\\scriptsize',
          '\\setlength{\\tabcolsep}{2.2pt}\\setlength{\\aboverulesep}{0pt}\\setlength{\\belowrulesep}{0pt}\\setlength{\\extrarowheight}{2.4pt}',
          '\\begin{tabular}{@{}ll' + 'rrrrcrr' + V + 'rrrrrrrrrrr' + V + 'rcrrrrrrrr@{}}'] + hd + body + ['\\bottomrule', '\\end{tabular}']
    open(f'{TEX}/T2.tex', 'w').write('\n'.join(T_) + '\n')
# ---- RQ1 headline: share of the saving at alpha = 1.6 that EMask already reaches at alpha = 1.25 (pareto.csv)
PA = rd('pareto'); PE = PA[PA.mech == 'Exp'].pivot_table(index='name', columns='alpha', values='MR')
sh = 100 * PE[1.25] / PE[1.6]
put('ParShareBLo', sh.min(), '{:.0f}'); put('ParShareBHi', sh.max(), '{:.0f}')
open(path('paper', 'sub', 'numbers_rev.tex'), 'w').write('% generated by p2b_revision.py; do not edit by hand\n' + ''.join(f'\\newcommand{{\\ev{k}}}{{{v}}}\n' for k, v in NUM.items()))
print(NUM)
