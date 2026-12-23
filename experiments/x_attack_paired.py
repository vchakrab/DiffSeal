"""Exp. 9, comparison between the deletion methods (revision of 2026-11-25). For the attackers outside the model (learned
imputer, HoloClean) and alpha = 1.25, per table:
  * paired difference to Min: on the same requests, the share of requests above 1.25 P under EMask (Exp) or GMask (Gum)
    minus the share under Min, with its 95% bootstrap interval over the requests (2,000 resamples);
  * gap closed: (One - mechanism) / (One - Min), the part of the gap between deleting only c* and Min that the mechanism
    closes (undefined if One and Min tie);
  * each release against its own bound: Min promises a belief of at most P, EMask and GMask at most 1.25 P; the share of
    the requests on which the attacker breaks the promise.
Reads results/final/attack_<table>.csv (imputer: ml_b; Exp and Gum weighted by the probability of each released mask)
and results/holoclean/holoclean_requests.csv (calibrated belief). Writes paper/sub/data/attack_paired.csv.
Usage: python x_attack_paired.py"""
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import path
from dseal.names import nice

AL, NB = 1.25, 2000
TABLES = [l.strip() for l in open(path('results', 'screen', 'six.txt')) if l.strip()]
HQ = pd.read_csv(path('results', 'holoclean', 'holoclean_requests.csv'))


def rates_imputer(t):
    d = pd.read_csv(path('results', 'final', f'attack_{t}.csv')); out = {}
    for m, a in (('One', 1.0), ('Min', 1.0), ('Exp', AL), ('Gum', AL)):
        x = d[(d.mech == m) & np.isclose(d.alpha, a)].copy()
        for k, thr in (('', AL), ('_own', 1.0 if m == 'Min' else AL)):
            x['e'] = (x.ml_b > thr * x.P + 1e-12) * x.p
            out[m + k] = (x.groupby('i').e.sum() / x.groupby('i').p.sum()).sort_index().values
    return out


def rates_holoclean(n):
    out = {}
    for m in ('One', 'Min', 'Exp', 'Gum'):
        x = HQ[(HQ.name == n) & (HQ.mech == m)].sort_values('j')
        out[m] = (x.b_cal > AL * x.P + 1e-12).values.astype(float)
        out[m + '_own'] = (x.b_cal > (1.0 if m == 'Min' else AL) * x.P + 1e-12).values.astype(float)
    return out


rows = []
for t in TABLES:
    n = nice(t)
    for att, R in (('imputer', rates_imputer(t)), ('HoloClean', rates_holoclean(n))):
        for m in ('Exp', 'Gum'):
            df = R[m] - R['Min']; bs = np.random.default_rng(0).integers(len(df), size=(NB, len(df))); lo, hi = np.quantile(df[bs].mean(1), [0.025, 0.975])
            one, mn, me = R['One'].mean(), R['Min'].mean(), R[m].mean()
            rows.append(dict(attacker=att, name=n, mech=m, requests=len(df), one=one, min=mn, mech_rate=me, diff=df.mean(), diff_lo=lo, diff_hi=hi,
                             one_minus_min=one - mn, gap_closed=(one - me) / (one - mn) if abs(one - mn) > 1e-12 else np.nan,
                             min_own=R['Min_own'].mean(), mech_own=R[m + '_own'].mean()))
D = pd.DataFrame(rows); D.to_csv(path('paper', 'sub', 'data', 'attack_paired.csv'), index=False)
pd.set_option('display.width', 200); print(D.round(3).to_string(index=False))
