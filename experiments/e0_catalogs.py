"""Step 0: data download/verification, RDR discovery and weights, baseline P.
Outputs per dataset (deps/<name>/):
  rdr_catalog.csv  retained weighted RDRs (the dependencies used in every experiment)
  candidates.csv   every candidate with its statistics and the retention decision
  baseline_P.csv   P per attribute (UCB of the modal frequency)
  card.json        provenance and size
"""
import json, os, sys, time
import pandas as pd
import _common  # noqa: F401
from dseal.config import CFG, path
from dseal import data, weights

names = sys.argv[1:] or list(CFG['datasets'])
# retention margin: per-dataset value of config.yaml (base table name), default 0
GAM = lambda n: CFG['datasets'].get(n, CFG['datasets'].get(n.rstrip('+'), {'gamma_frac': 0.0}))['gamma_frac']
for name in names:
    t = time.time()
    df = data.load(name)
    g = data.gold(name, df.columns)
    fr = CFG['weights'].get('sample_frac', 1.0)           # sensitivity (revision of 2026-11-25): estimate Sigma on a sample
    if fr < 1.0:
        df = df.sample(frac=fr, random_state=CFG['weights'].get('sample_seed', 0)).reset_index(drop=True)
    cat, C = weights.build_catalog(df, g, GAM(name))
    cat['cond_attr'], cat['cond_code'] = '', -1
    if name.endswith('+'):                                  # Sigma+ = Sigma + conditional RDRs (same estimator)
        cond = weights.build_conditional(C, cat, GAM(name))
        if len(cond):
            cond['cond_value'] = [pd.factorize(df[b], use_na_sentinel=True)[1][k] for b, k in zip(cond.cond_attr, cond.cond_code)]
            cat = pd.concat([cat, cond], ignore_index=True)
    if 'cond_value' not in cat:
        cat['cond_value'] = ''
    out = path('deps', name); os.makedirs(out, exist_ok=True)
    cat = cat.assign(lhs=cat.lhs.apply(lambda x: '|'.join(x)))
    cols = ['lhs', 'rhs', 'cond_attr', 'cond_code', 'cond_value', 'nE', 'p1', 'p0', 'w', 'retained', 'source']
    cat[cols].sort_values(['rhs', 'w'], ascending=[True, False]).to_csv(f'{out}/candidates.csv', index=False)
    ret = cat[cat.retained][cols].sort_values(['rhs', 'w'], ascending=[True, False])
    ret.to_csv(f'{out}/rdr_catalog.csv', index=False)
    pd.DataFrame([dict(attribute=a, P=C.P(a), distinct=int(df[a].nunique())) for a in C.cols]).to_csv(f'{out}/baseline_P.csv', index=False)
    e = data.REGISTRY[name.rstrip('+')]
    card = dict(name=name, source=e['source'], cite=e['cite'], url=e['url'], sha256=e['sha256'], rows=len(df),
                attributes=df.shape[1], cells=int(df.size), rdrs=int(len(ret)), conditional=int((ret.source == 'conditional').sum()),
                rdr_source=('published AFDs (Parciak et al., ICDE 2024) + discovered' if g else 'discovered (exhaustive, |LHS|<=2)'),
                gold=len(g), gold_retained=int(ret.source.str.contains('gold').sum()),
                gamma_frac=GAM(name), columns=list(df.columns))
    json.dump(card, open(f'{out}/card.json', 'w'), indent=1)
    print(f"{name}: rows={len(df)} attrs={df.shape[1]} RDRs={len(ret)} (gold {card['gold_retained']}/{len(g)}) "
          f"w median={ret.w.median():.2f} [{time.time()-t:.0f}s]", flush=True)
