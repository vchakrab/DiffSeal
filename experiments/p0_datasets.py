"""Dataset facts and RDR lists of the six tables (independent of the mechanisms).
Reads   deps/<t>/card.json, baseline_P.csv, rdr_catalog.csv (e0_catalogs.py); results/raw/<t>.pkl (e1_requests.py)
Writes  paper/sub/data/datasets.csv, priors.csv, rdrs/<table>.csv (+ README.txt)
        paper/sub/tables/T1s.tex (table of the paper), A_datasets_c.tex, A_rdrs_c.tex, A_catalog.tex (appendix)
Usage: python p0_datasets.py"""
import json, os, pickle
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import path
from dseal.names import nice

SIX = [l.strip() for l in open(path('results', 'screen', 'six.txt')) if l.strip()]
D = path('paper', 'sub', 'data'); TEX = path('paper', 'sub', 'tables'); os.makedirs(f'{D}/rdrs', exist_ok=True); os.makedirs(TEX, exist_ok=True)
DOM = {'HealthIns': 'Health insurance survey', 'PoliceShootings': 'Fatal police shootings', 'GSSvocab': 'General Social Survey',
       'Comics': 'Comic characters', 'GSS7402': 'Women in the GSS', 'VietNamH': 'Household survey', 'Ohlsson': 'Motorcycle insurance'}
SRC = {'HealthIns': 'AER', 'PoliceShootings': 'crimedatasets', 'GSSvocab': 'carData', 'Comics': 'openintro', 'GSS7402': 'AER', 'VietNamH': 'Ecdat', 'Ohlsson': 'insuranceData'}
esc = lambda s: str(s).replace('\\', '').replace('_', '\\_').replace('&', '\\&').replace('%', '\\%').replace('#', '\\#').replace('$', '\\$')
ds = lambda n: n


def tex(name, header, rows, align):
    Ls = ['\\footnotesize', f'\\begin{{tabular}}{{{align}}}', '\\toprule', ' & '.join(header) + ' \\\\', '\\midrule'] + [' & '.join(str(c) for c in r) + ' \\\\' for r in rows] + ['\\bottomrule', '\\end{tabular}']
    open(f'{TEX}/{name}.tex', 'w').write('\n'.join(Ls) + '\n')


t1, pri, cat, lines = [], [], {}, []
for d in SIX:
    n = nice(d); T = pickle.load(open(path('results', 'raw', f'{d}.pkl'), 'rb')); R = T['reqs']
    card = json.load(open(path('deps', d, 'card.json'))); bp = pd.read_csv(path('deps', d, 'baseline_P.csv'))
    for r in bp.itertuples():
        pri.append(dict(name=n, attribute=r.attribute, P=r.P, distinct=r.distinct, target=r.attribute in T['attrs']))
    t1.append(dict(dataset=d, name=n, content=DOM[n], package=SRC[n], rows=card['rows'], attrs=card['attributes'], rdrs=card['rdrs'], conditional=card['conditional'],
                   targets=len(T['attrs']), density=float(np.mean([q['nE_D'] / (q['z'] + 1) for q in R])), zone=float(np.mean([q['z'] for q in R])), min_mask=float(np.mean([q['nmin'] for q in R])),
                   cells=float(np.mean([q['z'] + 1 for q in R])), edges_max=float(np.mean([q['nE_max'] for q in R])), edges_D=float(np.mean([q['nE_D'] for q in R]))))
    c = pd.read_csv(path('deps', d, 'rdr_catalog.csv'), dtype={'cond_value': str}).sort_values(['rhs', 'w'], ascending=[True, False]); c['lhs'] = c.lhs.fillna('')
    out = pd.DataFrame(dict(premise=c.lhs.str.replace('|', ', ', regex=False), head=c.rhs, condition=[f'{a} = {v}' if isinstance(a, str) and a else '' for a, v in zip(c.cond_attr, c.cond_value)],
                            weight=c.w.round(4), support=c.nE, accuracy=c.p1.round(4), base_rate=c.p0.round(4)))
    out.to_csv(f'{D}/rdrs/{n}.csv', index=False); cat[n] = c
    lines.append(f'\\medskip\\noindent\\textbf{{{ds(n)}}} ({len(out)} RDRs)\\nopagebreak\\vspace{{-4pt}}\n\\begin{{multicols}}{{3}}\\scriptsize\\raggedright\n' +
                 '\n'.join(f"\\noindent {esc(r.premise) or '$\\\\emptyset$'}" + (f" [{esc(r.condition)}]" if r.condition else '') + f" $\\to$ {esc(r.head)} \\hfill {r.weight:.2f}\\par" for r in out.itertuples()) + '\n\\end{multicols}\n')
T1 = pd.DataFrame(t1); PR = pd.DataFrame(pri); T1.to_csv(f'{D}/datasets.csv', index=False); PR.to_csv(f'{D}/priors.csv', index=False)
open(f'{TEX}/A_catalog.tex', 'w').write('\n'.join(lines))
open(f'{D}/rdrs/README.txt', 'w').write(
    'One CSV per table: the weighted RDRs used in every experiment.\npremise: attributes X of the rule X -> head (the rule predicts the head of a tuple as the most frequent value among the other tuples that agree with it on X)\n'
    'condition: for a conditional RDR, the rule is restricted to the tuples with this attribute value\nweight: w = (UCB(accuracy) - LCB(base_rate)) / (1 - LCB(base_rate)), 95% Wilson bounds\n'
    'support: tuples for which a prediction is made; accuracy: leave-one-out accuracy p1 of the prediction; base_rate: chance level p0, the accuracy of the same predictions if the premise carried no information\n')
tgt = lambda n: ', '.join(f"{esc(r.attribute)} {r.P:.2f}".replace(' 0.', ' .') for r in PR[(PR.name == n) & PR.target].itertuples())
prange = lambda n: (lambda v: f"{v.min():.2f}--{v.max():.2f}".replace('0.', '.'))(PR[(PR.name == n) & PR.target].P)
SHORT = {'HealthIns': 'Health insurance', 'PoliceShootings': 'Police shootings', 'GSSvocab': 'Social survey', 'Comics': 'Comic characters', 'GSS7402': 'Women (GSS)', 'VietNamH': 'Households', 'Ohlsson': 'Motor insurance'}
open(f'{TEX}/T1s.tex', 'w').write('\\footnotesize\\setlength{\\tabcolsep}{1.7pt}\n\\begin{tabular}{@{}llrrrrcrr@{}}\n\\toprule\nDataset & Content & Tuples & Attr. & $|\\Sigma|$ & Tgt. & Baseline $P$ & Dens. & $|\\Mdet|$ \\\\\n\\midrule\n' +
    ''.join(f"{r.name} & {SHORT[r.name]} & {int(r.rows):,} & {r.attrs} & {r.rdrs} & {r.targets} & {prange(r.name)} & {r.density:.1f} & {r.min_mask:.1f} \\\\\n".replace(',', '{,}') for r in T1.itertuples()) + '\\bottomrule\n\\end{tabular}\n')
tex('A_datasets_c', ['Dataset', 'R package', 'Tuples', 'Attr.', '$|\\Sigma|$', 'Zone', '$|V|$', '$|E_{\\max}|$', '$|E_D|$', '$|\\Mdet|$', 'Density', 'Baseline $P$ per attribute (* = target attribute of the workload)'],
    [[ds(r.name), r.package, f'{int(r.rows):,}'.replace(',', '{,}'), r.attrs, r.rdrs, f'{r.zone:.1f}', f'{r.cells:.1f}', f'{r.edges_max:.1f}', f'{r.edges_D:.1f}', f'{r.min_mask:.1f}', f'{r.density:.1f}',
      ', '.join(f"{esc(p.attribute)} {p.P:.2f}" + ('*' if p.target else '') for p in PR[PR.name == r.name].itertuples())] for r in T1.itertuples()], 'llrrrrrrrrrp{0.31\\linewidth}')
tex('A_rdrs_c', ['Dataset', '$|\\Sigma|$', 'Heads', 'min $w$', 'med.\\ $w$', 'max $w$', '$w{=}1$', '$w{<}0.1$', 'support'],
    [[ds(n), len(c), c.rhs.nunique(), f'{c.w.min():.2f}', f'{c.w.median():.2f}', f'{c.w.max():.2f}', int((c.w >= 0.999).sum()), int((c.w < 0.1).sum()), int(c.nE.median())] for n, c in cat.items()], 'lrrrrrrrr')
print(T1[['name', 'rows', 'attrs', 'rdrs', 'density', 'zone', 'min_mask']].round(2).to_string(index=False))
