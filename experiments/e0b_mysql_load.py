"""Load the cleaned tables into MySQL (D_<table>, config db:) and read each back to check it is identical.
Usage: python e0b_mysql_load.py [table ...]   (default: the seven tables of results/screen/six.txt)"""
import sys
import _common  # noqa: F401
from dseal import data, db
from dseal.config import path

names = sys.argv[1:] or open(path('results', 'screen', 'six.txt')).read().split()
for n in sorted({x.rstrip('+') for x in names}):
    df = data.load(n); db.store(n, df); back = db.fetch(n)
    assert list(back.columns) == list(df.columns) and back.equals(df), n
    print(f'{db.table(n)}: {len(df)} rows x {df.shape[1]} attributes, read back identical', flush=True)
