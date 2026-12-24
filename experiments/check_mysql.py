"""Cross-check: H_D instantiated on MySQL (EXISTS queries) equals H_D from the in-memory indexes, for every request
of the stored workload (results/raw/<table>.pkl). Usage: python check_mysql.py [table ...]"""
import sys, pickle
import _common  # noqa: F401
from dseal.config import path
from dseal.model import Ctx, Request

names = sys.argv[1:] or open(path('results', 'screen', 'six.txt')).read().split()
bad_all = 0
for n in names:
    T = pickle.load(open(path('results', 'raw', f'{n}.pkl'), 'rb'))
    cs, cm = Ctx(n, instantiate='sql'), Ctx(n, instantiate='memory')
    bad = checked = 0
    for q in T['reqs']:
        a, b = Request(cs, q['r'], q['A']), Request(cm, q['r'], q['A'])
        checked += len(a.deps)
        bad += (a.HD.edges != b.HD.edges) + sum(x != y for x, y in zip(cs.instantiated(q['r'], a.deps), cm.instantiated(q['r'], a.deps)))
    print(f'{n}: {len(T["reqs"])} requests, {checked} RDR instantiations, mismatches {bad}', flush=True)
    bad_all += bad
print('MySQL == memory on every request' if bad_all == 0 else f'MISMATCHES: {bad_all}')
sys.exit(1 if bad_all else 0)
