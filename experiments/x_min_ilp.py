"""Min: exhaustive search (min_mask_enum) vs the Gurobi ILP (min_mask_ilp) on H_max of every stored request.
Reports, per table, the mask size of each solver, whether the masks are identical, and the solve time (ms).
Writes results/min_ilp.csv (per request) and prints the per-table summary."""
import os, sys, pickle, glob, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import numpy as np, pandas as pd
from dseal.hypergraph import Hyper
from dseal import mechanisms as mech
from dseal.config import path

REP = 5   # each solve is timed REP times; the median is kept


def timed(f, H, z):
    ts, M = [], None
    for _ in range(REP):
        t = time.perf_counter(); M = f(H, z); ts.append(time.perf_counter() - t)
    return M, 1000 * float(np.median(ts))


mech.min_mask_ilp(Hyper(2, [(1, 1, 1.0)], 1), 1)   # start the Gurobi environment outside the timed region
rows = []
for f in sorted(glob.glob(path('results', 'raw', '*.pkl'))):
    T = pickle.load(open(f, 'rb'))
    for i, q in enumerate(T['reqs']):
        A, zone, edges = q['key']; z = len(zone); H = Hyper(z + 1, list(edges), z); full = (1 << z) - 1
        Me, te = timed(mech.min_mask_enum, H, z); Mi, ti = timed(mech.min_mask_ilp, H, z)
        rows.append(dict(dataset=T['name'], i=i, attr=A, z=z, edges=len(edges), stored_nmin=q['nmin'],
                         size_enum=bin(Me).count('1'), size_ilp=bin(Mi).count('1'), same_mask=Me == Mi,
                         ilp_blocks=H.blocks(full & ~Mi), ms_enum=te, ms_ilp=ti))
D = pd.DataFrame(rows); D.to_csv(path('results', 'min_ilp.csv'), index=False)
g = D.groupby('dataset')
S = pd.DataFrame(dict(requests=g.size(), zone=g.z.mean(), zone_max=g.z.max(), edges=g.edges.mean(),
                      size_enum=g.size_enum.mean(), size_ilp=g.size_ilp.mean(), same_mask=100 * g.same_mask.mean(),
                      ms_enum=g.ms_enum.mean(), ms_enum_max=g.ms_enum.max(), ms_ilp=g.ms_ilp.mean(), ms_ilp_max=g.ms_ilp.max()))
S.loc['all'] = [len(D), D.z.mean(), D.z.max(), D.edges.mean(), D.size_enum.mean(), D.size_ilp.mean(), 100 * D.same_mask.mean(),
                D.ms_enum.mean(), D.ms_enum.max(), D.ms_ilp.mean(), D.ms_ilp.max()]
print(S.round(2).to_string())
print('ILP mask blocks c* on every request:', bool(D.ilp_blocks.all()), '| sizes equal stored nmin:', bool((D.size_ilp == D.stored_nmin).all()))
