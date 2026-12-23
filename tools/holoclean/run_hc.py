"""HoloClean as a third attacker (Exp. 9), step 2 of 3. Runs HoloClean (github.com/HoloClean/holoclean, commit d4f5929)
on each release written by experiments/x_holoclean.py: the hidden cells are the only cells to repair (detector Hidden);
features: co-occurrence (OccurAttrFeaturizer), value frequency (FreqFeaturizer) and the denial constraints from Sigma
(ConstraintFeaturizer); every attribute counts as correlated (cor_strength = 0), domains have at most HC_MAXDOM values
(default 50). HoloClean's model is trained and run as in HoloClean.repair_errors; its distribution for every hidden target
cell is written to hc_<release>.json. Environment: see tools/holoclean/setup.sh.
Usage: HC_MAXDOM=50 python run_hc.py results/holoclean/<table> [releases...]"""
import sys, json, time, logging
sys.path.insert(0, __import__('os').environ.get('HOLOCLEAN_DIR', 'holoclean'))
import pandas as pd
import holoclean
from detect.detector import Detector
from repair.featurize import OccurAttrFeaturizer, FreqFeaturizer, ConstraintFeaturizer, InitAttrFeaturizer

run = sys.argv[1]; R = json.load(open(f'{run}/releases.json'))
mechs = sys.argv[2:] or list(R['releases'])
clean = pd.read_csv(f'{run}/clean.csv', dtype=str, keep_default_na=False)


class Hidden(Detector):
    def __init__(self, cells):
        super(Hidden, self).__init__('Hidden'); self.cells = cells
    def setup(self, dataset, env):
        self.ds = dataset
    def detect_noisy_cells(self):
        return pd.DataFrame(self.cells, columns=['_tid_', 'attribute'])


for m in mechs:
    t0 = time.time(); rel = R['releases'][m]
    dirty = clean.copy(); cells = []
    for d in rel:
        for h in d['hidden']:
            dirty.at[d['tid'], h] = ''; cells.append((d['tid'], h))
    dirty.to_csv(f'{run}/dirty_{m}.csv', index=False)
    hc = holoclean.HoloClean(db_name='holo', domain_thresh_1=0, domain_thresh_2=0, weak_label_thresh=0.99, max_domain=int(__import__('os').environ.get('HC_MAXDOM', '50')),
                             cor_strength=0.0, nb_cor_strength=0.8, epochs=10, weight_decay=0.01, learning_rate=0.001, threads=1,
                             batch_size=1, verbose=False, timeout=3 * 60000, feature_norm=False, weight_norm=False, print_fw=False).session
    logging.getLogger().setLevel(logging.WARNING)
    tab = f"{R['name'].replace('+', 'p').replace('rd_', '')}_{m}".lower()
    hc.load_data(tab, f'{run}/dirty_{m}.csv')
    hc.load_dcs(f'{run}/dcs.txt'); hc.ds.set_constraints(hc.get_dcs())
    hc.detect_errors([Hidden(cells)])
    hc.setup_domain()
    re_ = hc.repair_engine                                 # repair_errors up to inference; the distributions stay in Python
    re_.setup_featurized_ds([OccurAttrFeaturizer(), FreqFeaturizer(), ConstraintFeaturizer()])
    re_.setup_repair_model(); re_.fit_repair_model()
    X, mk, idx = re_.feat_dataset.get_infer_data(); Y = re_.repair_model.infer_values(X, mk).data.numpy()
    q = hc.ds.engine.execute_query
    dom = {(int(t), a): int(v) for v, t, a in q('SELECT _vid_, _tid_, attribute FROM cell_domain')}
    vals = {}
    for v, i, val in q('SELECT _vid_, val_id-1, rv_val FROM pos_values'):
        vals.setdefault(int(v), {})[int(i)] = val
    dsz = re_.feat_dataset.var_to_domsize
    distr = {int(v): [float(p) for p in Y[j][:dsz[int(v)]]] for j, v in enumerate(idx.tolist())}
    out = []
    for d in rel:
        vid = dom.get((d['tid'], d['A']))
        if vid is None or vid not in distr:            # a domain of one value: HoloClean fixes the cell to it
            dist = {}
            if vid is not None and vid in vals:
                dist = {vals[vid][0]: 1.0}
        else:
            dist = {vals[vid][i]: p for i, p in enumerate(distr[vid])}
        out.append(dict(tid=d['tid'], A=d['A'], size=d['size'], calib=d['calib'], truth=d['truth'], dist=dist))
    json.dump(out, open(f'{run}/hc_{m}.json', 'w'))
    print(m, 'cells', len(cells), 'time', round(time.time() - t0), 's', flush=True)
