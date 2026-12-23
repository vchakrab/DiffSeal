"""Dataset registry: download location, checksum, provenance, schema cleaning.

Every dataset is fetched from the artifact of the publication listed in `source`, verified against a SHA-256
checksum, and cleaned with one uniform rule (see `load`). Nothing is hand-edited.
"""
import hashlib, os, urllib.request
import pandas as pd
from .config import path

GH = 'https://raw.githubusercontent.com'
LFS = 'https://media.githubusercontent.com/media'

REGISTRY = {
    'ncvoter': dict(
        url=f'{GH}/RangerShaw/FastADC/master/dataset/ncvoter.csv', file='ncvoter.csv', enc='latin-1',
        sha256='14f4a2ab3205a72dfb823d027b9d1ed4b629ca745c0f44039edf9de5203913ed',
        source='North Carolina voter registration; FD benchmark of Papenbrock et al. [PVLDB 8(10) 2015]; '
               'DC benchmark of DCFinder [PVLDB 13(3) 2019] and FastADC [PVLDB 16(2) 2022] (file from the FastADC artifact)',
        cite='papenbrock2015,pena2019,xiao2022',
        rename={'c1': 'county', 'c3': 'status_cd', 'c4': 'status', 'c41': 'race', 'c42': 'ethnic_cd',
                'c43': 'ethnicity', 'c44': 'party_cd', 'c45': 'party', 'c48': 'age', 'c50': 'reg_date',
                'c90': 'age_group'}),
    'claims': dict(
        url=f'{GH}/MarcelPa/AFD_comparative_study/main/data/rwd/claims.csv', file='claims.csv',
        sha256='8574e8050489937268e3b13edb4bd775e2955a1ccc477846133376d83c997a12',
        source='TSA claims; AFD benchmark of Parciak et al. [ICDE 2024] (file and annotated AFDs from its artifact)',
        cite='parciak2024', drop=['Claim Number']),
    'chess': dict(
        url=f'{LFS}/EpistasisLab/pmlb/master/datasets/krkopt/krkopt.tsv.gz', file='krkopt.tsv.gz', sep='\t',
        sha256='0d05767a4c118752a25c4632aeea3b71ffa1bfe122b6a2401f85d20541be19a4',
        source='UCI Chess (King-Rook vs. King, KRKOPT); FD benchmark of Papenbrock et al. [PVLDB 8(10) 2015] (file via PMLB)',
        cite='papenbrock2015',
        rename={'white-king-file': 'wk_file', 'whike-king-rank': 'wk_rank', 'white-rook-file': 'wr_file',
                'whike-rook-rank': 'wr_rank', 'black-king-file': 'bk_file', 'black-king-rank': 'bk_rank',
                'target': 'outcome'}),
    'airport': dict(
        url=f'{GH}/RangerShaw/FastADC/master/dataset/airport.csv', file='airport.csv', na_extra=False,
        sha256='e694fb942b65c552a57954844de78d4f215daa11767a06ce01c2dbdcfaa580d1',
        source='OurAirports; DC benchmark of Pena et al. [ICDE 2024] and FastADC [PVLDB 16(2) 2022] (file from the FastADC artifact)',
        cite='pena2024,xiao2022'),
    'nursery': dict(
        url=f'{LFS}/EpistasisLab/pmlb/master/datasets/nursery/nursery.tsv.gz', file='nursery.tsv.gz', sep='\t',
        sha256='5e56c09fc2c6a983c031879fe7de5fc945c44db2ca65f10fc5f5b6fc770489ff',
        source='UCI Nursery (applications to nursery schools); FD benchmark of Papenbrock et al. [PVLDB 8(10) 2015] (file via PMLB)',
        cite='papenbrock2015', rename={'target': 'class'}),
    'tictactoe': dict(
        url=f'{LFS}/EpistasisLab/pmlb/master/datasets/tic_tac_toe/tic_tac_toe.tsv.gz', file='tic_tac_toe.tsv.gz', sep='\t',
        sha256='d00d1522a06b5b67a0aea355c268ffe575e4a28651fa4fbf0e204705be3ce47b',
        source='UCI Tic-Tac-Toe Endgame (file via PMLB)', cite='uci',
        rename={'target': 'outcome'}),
    # ---- second batch of candidates (real, published files; checksums fixed on 2026-11-16) ----
    'inspection': dict(
        url='https://raw.githubusercontent.com/RangerShaw/FastADC/master/dataset/inspection.csv', file='fastadc_inspection.csv',
        sha256='59770a5cc2d9646ff640967113a7db7c77188fb3776222724cca713e5897fc59',
        source='Chicago food inspections; DC benchmark of DCFinder [PVLDB 13(3) 2019] and FastADC [PVLDB 16(2) 2022] (file from the FastADC artifact)', cite='pena2019,xiao2022'),
    'atom': dict(
        url='https://raw.githubusercontent.com/RangerShaw/FastADC/master/dataset/atom.csv', file='fastadc_atom.csv',
        sha256='3ba3f74b84336ba9e040ba530595a34a5deacb2c23bf3f238993160cf998b047',
        source='Protein Data Bank atom records; DC benchmark of DCFinder [PVLDB 13(3) 2019] and FastADC [PVLDB 16(2) 2022] (file from the FastADC artifact)', cite='pena2019,xiao2022'),
    'car': dict(
        url='https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/car_evaluation/car_evaluation.tsv.gz', file='car_evaluation.tsv.gz', sep='\t',
        sha256='9c18fe91ba5401cab754456a9bfbfe54a6c307b0d4b880259fb4218edef77998',
        source='UCI Car Evaluation (file via PMLB)', cite='uci'),
    'balance': dict(
        url='https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/balance_scale/balance_scale.tsv.gz', file='balance_scale.tsv.gz', sep='\t',
        sha256='8c87be0e86f362154b34bd608caf8c5804e357e437b7db91b14974b6afaffe32',
        source='UCI Balance Scale; FD benchmark of Papenbrock et al. [PVLDB 8(10) 2015] (file via PMLB)', cite='papenbrock2015'),
    'breast': dict(
        url='https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/breast_cancer/breast_cancer.tsv.gz', file='breast_cancer.tsv.gz', sep='\t',
        sha256='29e767fa6b55442918c0fc8e9bc5648ef071f4b76278f69a2f3dbbb8ca731a25',
        source='UCI Breast Cancer (Ljubljana) (file via PMLB)', cite='uci'),
    'titanic': dict(
        url='https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/titanic/titanic.tsv.gz', file='titanic.tsv.gz', sep='\t',
        sha256='5fa6a6badd6b4e35fa5320bf27d06248fa01b7732380950c0057d6cf72c73739',
        source='Titanic passengers (Dawson 1995) (file via PMLB)', cite='pmlb'),
    'irish': dict(
        url='https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/irish/irish.tsv.gz', file='irish.tsv.gz', sep='\t',
        sha256='b83ed3585be7a593faa1ae58d7021bed6ffa1af2e3d8298cdfb8f1bc2a0f2879',
        source='Irish educational transitions (Greaney and Kelleghan 1984) (file via PMLB)', cite='pmlb'),
    'dmft': dict(
        url='https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets/analcatdata_dmft/analcatdata_dmft.tsv.gz', file='analcatdata_dmft.tsv.gz', sep='\t',
        sha256='2bdda1022a866fd7fa6307e667173c821c206ae007308fb54cf580d668e01e6c',
        source='DMFT dental study (Agresti, analcatdata) (file via PMLB)', cite='pmlb'),
    # ---- candidates added for the extended evaluation (real, published files; checksums fixed on 2026-11-16) ----
    'hospital': dict(
        url=f'{GH}/MarcelPa/AFD_comparative_study/main/data/rwd/hospital.csv', file='afd_hospital.csv',
        sha256='91fad8dd026187f861ddd68e0a5ea7ffe961f996f2742bb4b0d0292394d59387',
        source='CMS Hospital Compare; AFD benchmark of Parciak et al. [ICDE 2024] (file and annotated AFDs from its artifact)',
        cite='Parciak2024'),
    'adult': dict(
        url=f'{GH}/MarcelPa/AFD_comparative_study/main/data/rwd/adult.csv', file='afd_adult.csv',
        sha256='8207249b44b94e01e961b0d064eecf95ef2e0f5dc5994e83352dbfe0119eb201',
        source='UCI Adult (Census Income); AFD benchmark of Parciak et al. [ICDE 2024] (file and annotated AFDs from its artifact)',
        cite='Parciak2024'),
    'dblp10k': dict(
        url=f'{GH}/MarcelPa/AFD_comparative_study/main/data/rwd/dblp10k.csv', file='afd_dblp10k.csv',
        sha256='30b72b2f4db712647eb2843b2506c4b1b84a16bc3a88d527939deeb48781f5c7',
        source='DBLP publication pairs (10k); AFD benchmark of Parciak et al. [ICDE 2024] (file and annotated AFDs from its artifact)',
        cite='Parciak2024'),
    'mushroom': dict(
        url=f'{LFS}/EpistasisLab/pmlb/master/datasets/mushroom/mushroom.tsv.gz', file='mushroom.tsv.gz', sep='\t',
        sha256='d8daa6822f14604f8567a5a8e5dfa93db6c383cf01aac01812c0ebdce3ab158a',
        source='UCI Mushroom (Agaricus-Lepiota) (file via PMLB)', cite='uci', rename={'target': 'class'}),
    'connect4': dict(
        url=f'{LFS}/EpistasisLab/pmlb/master/datasets/connect_4/connect_4.tsv.gz', file='connect_4.tsv.gz', sep='\t',
        sha256='e283074e1123d23361332bd83414c172640d2596fc076d1e20e8f4a64a658137',
        source='UCI Connect-4 (file via PMLB)', cite='uci', rename={'target': 'outcome'}),
    'krkp': dict(
        url=f'{LFS}/EpistasisLab/pmlb/master/datasets/kr_vs_kp/kr_vs_kp.tsv.gz', file='kr_vs_kp.tsv.gz', sep='\t',
        sha256='f1004d98e1ca1fcfd9809627e4a751c7acd821743a75e49c6f2a8853f32fb24f',
        source='UCI Chess (King-Rook vs. King-Pawn) (file via PMLB)', cite='uci', rename={'target': 'outcome'}),
    'flights': dict(
        url=f'{GH}/BigDaMa/raha/master/datasets/flights/clean.csv', file='raha_flights.csv',
        sha256='0acfcfd8985b06fdd363965c9e8d9522c43e7589a93d79ae7dc311e1c37fdf3b',
        source='Flight data of Li et al. [PVLDB 6(2) 2012]; clean version from the Raha benchmark [SIGMOD 2019]',
        cite='raha'),
    'beers': dict(
        url=f'{GH}/BigDaMa/raha/master/datasets/beers/clean.csv', file='raha_beers.csv',
        sha256='373227df59ad197e154dd5149125789e415019535c7223355e9486ee1b3b93de',
        source='Craft beers; clean version from the Raha benchmark [SIGMOD 2019]', cite='raha'),
    'movies': dict(
        url=f'{GH}/BigDaMa/raha/master/datasets/movies_1/clean.csv', file='raha_movies_1.csv',
        sha256='22a84e70d153d809341c55cf8e8154beebe1836456f617bf8277b953a762bfca',
        source='Movies; clean version from the Raha benchmark [SIGMOD 2019]', cite='raha'),
    'rayyan': dict(
        url=f'{GH}/BigDaMa/raha/master/datasets/rayyan/clean.csv', file='raha_rayyan.csv',
        sha256='23159f43c0706782388ed8957ad0c74eb7b88bc98f34d65bd49296e186d4673f',
        source='Rayyan bibliographic records; clean version from the Raha benchmark [SIGMOD 2019]', cite='raha'),
}
# further candidate tables are registered by tools/add_dataset.py (URL, checksum and provenance in a JSON file)
import json as _json
_extra = path('data', 'registry_extra.json')
if os.path.exists(_extra):
    REGISTRY.update(_json.load(open(_extra)))
GOLD = dict(url=f'{GH}/MarcelPa/AFD_comparative_study/main/data/ground_truth.csv', file='afd_ground_truth.csv',
            sha256='5917a0dbfbfb57a8fae6574ea9acd93c5994eedd93bebef4580db88da7c231a2')


def _sha(f):
    h = hashlib.sha256()
    with open(f, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def fetch(entry):
    f = path('data', 'raw', entry['file'])
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f), exist_ok=True)
        urllib.request.urlretrieve(entry['url'], f)
    got = _sha(f)
    if got != entry['sha256']:
        raise RuntimeError(f'checksum mismatch for {f}: {got}')
    return f


def _clean(c):
    for s in ['(String)', '(Integer)', '(Double)']:
        c = c.replace(s, '')
    return c.strip().replace(' ', '')


def load(name):
    """Load a dataset with the uniform schema rule:
    drop listed key columns, near-keys (distinct ratio > 0.5), mostly-null (> 50%) and constant columns."""
    e = REGISTRY[name.rstrip("+")]
    f = fetch(e)
    na = ['', '?', 'N/A', '-', 'nan', 'NaN'] + e.get('na', [])   # 'na': extra missing-value markers of the source
    df = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=na, sep=e.get('sep', ','),
                     encoding=e.get('enc', 'utf-8'), skipinitialspace=True)
    df.columns = [_clean(c) for c in df.columns]
    df = df.drop(columns=[_clean(c) for c in e.get('drop', []) if _clean(c) in df.columns])
    df = df.rename(columns=e.get('rename', {}))
    for c in df.columns:
        df[c] = df[c].str.strip()
    keep = [c for c in df.columns if df[c].nunique() / max(1, df[c].notna().sum()) <= 0.5
            and df[c].notna().mean() >= 0.5 and df[c].nunique() > 1]
    return df[keep].reset_index(drop=True)


def gold(name, cols):
    """Published (hand-annotated) dependencies of the AFD benchmark of Parciak et al., as (LHS tuple, RHS)."""
    table = {'claims': 'claims.csv', 'adult': 'adult.csv', 'hospital': 'hospital.csv', 'dblp10k': 'dblp10k.csv'}.get(name.rstrip('+'))
    if table is None:
        return []
    gt = pd.read_csv(fetch(GOLD))
    gt = gt[gt.table == table]
    key = lambda c: _clean(c).lower().replace('string', '').replace('-', '').replace('_', '')
    norm = {key(c): c for c in cols}
    out = []
    for r in gt.itertuples():
        l, rr = key(r.lhs), key(r.rhs)
        if l in norm and rr in norm:
            out.append(((norm[l],), norm[rr]))
    return sorted(set(out))
