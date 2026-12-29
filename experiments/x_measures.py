"""Weights against the strength measures of approximate dependencies from the dependency-discovery literature (Sec. 6.1, App. E.1).

For every weighted RDR of the six catalogs (deps/<d>/rdr_catalog.csv), compute on the tuples that the rule covers
(non-null X and A; for a conditional rule (B = b, X -> A) the tuples with B = b) the measures compared by
Parciak et al. (ICDE 2024, VLDB Journal 2025), with n tuples, d_X distinct values of X, n_x tuples with X = x,
n_xa tuples with X = x and A = a, n_a tuples with A = a:

  g3      = sum_x max_a n_xa / n                                   largest share of tuples that satisfies X -> A
                                                                   (Kivinen and Mannila 1995; the measure of TANE)
  g3'     = (sum_x max_a n_xa - d_X) / (n - d_X)                   g3 without one tuple per value of X
                                                                   (Giannella and Robertson 2004)
  lambda  = (sum_x max_a n_xa - max_a n_a) / (n - max_a n_a)       proportional reduction in the error of guessing A
                                                                   (Goodman and Kruskal 1954)
  pdep(X -> A) = sum_x sum_a n_xa^2 / (n_x n),  pdep(A) = sum_a (n_a / n)^2
  tau     = (pdep(X -> A) - pdep(A)) / (1 - pdep(A))               (Piatetsky-Shapiro and Matheus 1993)
  mu+     = max(0, 1 - (1 - pdep(X -> A)) / (1 - pdep(A)) * (n - 1) / (n - d_X))   tau corrected for d_X (ibid.)

and compare them with the weight of the catalog: w_point = (p1 - p0) / (1 - p0) and the conservative w (Wilson bounds).
p1 is the leave-one-out counterpart of g3 over the tuples with a partner, so p1 <= g3.

The weight is Cohen's kappa (Cohen 1960), (p_o - p_e) / (1 - p_e), of the rule's prediction: p_o = p1 is the observed
agreement between the predicted and the actual value, and p_e = p0 the agreement expected by chance, with the frequencies
of the actual values taken from the whole column. The column `kappa` recomputes kappa from scratch on the tuples with a
partner (leave-one-out predictions, ties split evenly, frequencies of the actual values on these tuples), so that
kappa = w_point up to the reference frequencies; for a conditional rule these are the frequencies inside the slice
B = b for kappa and those of the whole table for the weight, which is the baseline the adversary has.

Output: paper/sub/data/measures.csv (one row per RDR) and measures_summary.csv (rank correlations per table and pooled).
Usage: python x_measures.py
"""
import numpy as np, pandas as pd
import _common  # noqa: F401
from scipy.stats import spearmanr
from dseal.config import path
from dseal import data
from dseal.names import nice

SIX = [l.strip() for l in open(path('results', 'screen', 'six.txt')) if l.strip()]
MEAS = ['g3', 'g3_norm', 'gk_lambda', 'tau', 'mu_plus', 'kappa']
rows = []
for d in SIX:
    df = data.load(d)
    cat = pd.read_csv(path('deps', d, 'rdr_catalog.csv')).fillna('')
    for r in cat.itertuples():
        X, A = r.lhs.split('|'), r.rhs
        sub = df
        if r.cond_attr:
            codes, _ = pd.factorize(df[r.cond_attr], use_na_sentinel=True)
            sub = df[codes == int(r.cond_code)]
        sub = sub[X + [A]].dropna()
        n = len(sub)
        c = sub.groupby(X + [A], observed=True).size().rename('c').reset_index()
        nx = c.groupby(X, observed=True)['c'].transform('sum')
        mx = c.groupby(X, observed=True)['c'].max()
        na = c.groupby(A, observed=True)['c'].sum()
        dX, smax, amax = len(mx), int(mx.sum()), int(na.max())
        pXA, pA = float((c.c ** 2 / nx).sum() / n), float(((na / n) ** 2).sum())
        mu = 1 - (1 - pXA) / (1 - pA) * (n - 1) / (n - dX) if pA < 1 and n > dX else np.nan
        po, pred, act, m = 0.0, {}, {}, 0                 # Cohen's kappa of the leave-one-out prediction
        for _, g in c.groupby(X, observed=True):
            if g.c.sum() < 2:
                continue
            vals, cnt = g[A].values, g.c.values
            for a, ca in zip(vals, cnt):
                rest = cnt - (vals == a); win = vals[rest == rest.max()]
                for v in win:
                    pred[v] = pred.get(v, 0.0) + ca / len(win)
                    po += ca / len(win) if v == a else 0.0
                act[a] = act.get(a, 0) + ca; m += ca
        po /= m; pe = sum(pred.get(k, 0.0) * act.get(k, 0) for k in pred) / m ** 2
        assert abs(po - r.p1) < 1e-9 and m == r.nE
        rows.append(dict(name=nice(d), premise=r.lhs, head=A, condition=(f'{r.cond_attr} = {r.cond_value}' if r.cond_attr else ''),
                         tuples=n, distinct_X=dX, support=int(r.nE), p1=r.p1, p0=r.p0,
                         weight_point=max(0.0, (r.p1 - r.p0) / (1 - r.p0)) if r.p0 < 1 else np.nan, weight=r.w,
                         g3=smax / n, g3_norm=(smax - dX) / (n - dX) if n > dX else np.nan,
                         gk_lambda=(smax - amax) / (n - amax) if n > amax else np.nan,
                         tau=(pXA - pA) / (1 - pA) if pA < 1 else np.nan, mu_plus=max(mu, 0.0) if mu == mu else np.nan,
                         kappa=(po - pe) / (1 - pe) if pe < 1 else 1.0))
M = pd.DataFrame(rows)
assert M[MEAS].notna().all().all() and (M.p1 <= M.g3 + 1e-9).all()
D = path('paper', 'sub', 'data')
M.round(6).to_csv(f'{D}/measures.csv', index=False)
rho = lambda G, a, b: float(spearmanr(G[a], G[b])[0])
S = [dict(name=n, rdrs=len(G), **{f'rho_{k}': rho(G, 'weight', k) for k in MEAS}, **{f'rho_point_{k}': rho(G, 'weight_point', k) for k in MEAS},
          below_mu_plus=int((G.weight < G.mu_plus - 1e-9).sum()),
          kappa_diff_median_uncond=float((G.kappa - G.weight_point)[G.condition == ''].abs().median()),
          kappa_diff_max_uncond=float((G.kappa - G.weight_point)[G.condition == ''].abs().max())) for n, G in list(M.groupby('name', sort=False)) + [('all', M)]]
S = pd.DataFrame(S); S.round(4).to_csv(f'{D}/measures_summary.csv', index=False)
print(S[['name', 'rdrs'] + [f'rho_{k}' for k in MEAS] + ['below_mu_plus']].round(2).to_string(index=False))
