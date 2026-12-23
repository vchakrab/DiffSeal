"""HoloClean as a third attacker (Exp. 9), step 3 of 3. For every table and release (alpha = 1.25), HoloClean's belief in
the deleted value, raw and calibrated, and the share of the attacked requests on which it exceeds alpha * P.
Calibration as for the learned imputer: isotonic regression, fitted on the calibration requests of the same release,
maps a probability that HoloClean states for a value to the share of the cases in which that value is the deleted one;
the calibrated beliefs of a cell are renormalised to sum to 1. HoloClean returns no distribution for a cell whose
domain is empty, i.e., when no co-occurring value of the tuple is visible; the attacker then uses the value frequencies
of the attribute in the release, as the learned imputer does when nothing is visible. Intervals: 95% bootstrap over the requests (2,000
resamples). Reads results/holoclean/<table>/{releases,hc_<release>}.json; writes paper/sub/data/holoclean.csv and, one
row per attacked request and release, results/holoclean/holoclean_requests.csv (for x_attack_paired.py).
Usage: python x_holoclean_eval.py"""
import json
import numpy as np, pandas as pd
import _common  # noqa: F401
from dseal.config import path
from dseal.names import nice
from sklearn.isotonic import IsotonicRegression

AL, NB = 1.25, 2000
req_rows = []
TABLES = [l.strip() for l in open(path('results', 'screen', 'six.txt')) if l.strip()]
rows = []
for t in TABLES:
    R = json.load(open(path('results', 'holoclean', t, 'releases.json'))); P = R['P']
    ctx = pd.read_csv(path('results', 'holoclean', t, 'clean.csv'), dtype=str, keep_default_na=False)
    for m in ('One', 'Min', 'Exp', 'Gum'):
        o = json.load(open(path('results', 'holoclean', t, f'hc_{m}.json')))
        hid = {(d['tid'], h) for d in R['releases'][m] for h in d['hidden']}
        nodist = sum(not d['dist'] for d in o if not d['calib'])
        for d in o:                                      # no distribution: the value frequencies of the attribute in the release
            if not d['dist']:
                col = ctx[d['A']]; keep = [v for i, v in enumerate(col) if v != '' and (i, d['A']) not in hid]
                vc = pd.Series(keep).value_counts(normalize=True); d['dist'] = {k: float(p) for k, p in vc.items()}
        cal = [d for d in o if d['calib']]; req = [d for d in o if not d['calib']]
        x = np.array([p for d in cal for p in d['dist'].values()]); y = np.array([float(v == d['truth']) for d in cal for v in d['dist']])
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds='clip').fit(x, y)

        def belief(d, c):
            if not d['dist']:
                return 0.0
            if not c:
                return d['dist'].get(d['truth'], 0.0)
            v = list(d['dist']); q = iso.predict(np.array([d['dist'][k] for k in v])); s = q.sum()
            return float(q[v.index(d['truth'])] / s) if d['truth'] in v and s > 0 else 0.0
        hit = np.array([bool(d['dist']) and max(d['dist'], key=d['dist'].get) == d['truth'] for d in req], float)
        Pa = np.array([P[d['A']] for d in req])
        braw, bcal = np.array([belief(d, False) for d in req]), np.array([belief(d, True) for d in req])
        req_rows += [dict(name=nice(t), mech=m, j=j, tid=d['tid'], A=d['A'], P=Pa[j], b_raw=braw[j], b_cal=bcal[j]) for j, d in enumerate(req)]
        for c in (False, True):
            b = bcal if c else braw; e = (b > AL * Pa + 1e-12).astype(float); f = b / Pa
            bs = np.random.default_rng(0).integers(len(e), size=(NB, len(e)))
            lo, hi = np.quantile(e[bs].mean(1), [0.025, 0.975])
            rows.append(dict(name=nice(t), mech=m, calibrated=c, requests=len(req), calib_requests=len(cal), no_distribution=nodist, mean_size=np.mean([d['size'] for d in req]),
                             exceed=e.mean(), exceed_lo=lo, exceed_hi=hi, mean_factor=f.mean(), p95_factor=np.quantile(f, 0.95), max_factor=f.max(), hit=hit.mean()))
D = pd.DataFrame(rows); D.to_csv(path('paper', 'sub', 'data', 'holoclean.csv'), index=False)
pd.DataFrame(req_rows).to_csv(path('results', 'holoclean', 'holoclean_requests.csv'), index=False)
print(D[D.calibrated].pivot_table(index='name', columns='mech', values='exceed', sort=False).mul(100).round(1))
