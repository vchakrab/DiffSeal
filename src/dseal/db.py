"""MySQL storage engine.

Each cleaned dataset is the InnoDB table `D_<name>` in database `db.database` (config.yaml): `rid` (row position,
primary key) plus one VARCHAR per attribute, NULL for missing values. Strings compare with the binary collation
utf8mb4_0900_bin (case- and accent-sensitive, no padding), so SQL equality matches the in-memory encoding exactly.

The server is the artifact's own mysqld (`tools/db.sh start`, data in .mysql/, port 3308, localhost only, no password;
same setup as dseal-eval, own port and data directory so both can run side by side).
To use another server, edit `db:`; a password is read from the env var named by `db.password_env`, never stored.
"""
import hashlib, os
import numpy as np
import pandas as pd
from .config import CFG

DB = CFG['db']
COLL = 'utf8mb4_0900_bin'
MAX_VARCHAR = 768        # 768 chars * 4 bytes = InnoDB's 3072-byte index key limit; longer columns become TEXT
PREFIX = 191             # index prefix for long columns (two of them still fit in one key)
MAX_INDEXES = 63         # InnoDB allows 64 indexes per table, one of which is the primary key


def connect(database=True):
    pw = ''
    if DB.get('password_env'):
        pw = os.environ.get(DB['password_env'])
        if pw is None:
            raise KeyError(f"environment variable {DB['password_env']} is not set (the MySQL password)")
    kw = dict(host=DB['host'], port=int(DB['port']), user=DB['user'], password=pw,
              charset='utf8mb4', collation=COLL, autocommit=False)
    if database:
        kw['database'] = DB['database']
    return mysql_connector().connect(**kw)


def mysql_connector():
    import mysql.connector
    return mysql.connector


def table(name):
    return f'D_{name}'


def q(c):
    """Quote an identifier."""
    return '`' + c.replace('`', '``') + '`'


def store(name, df, chunk=5000):
    """(Re)create D_<name> from a cleaned frame (string columns, NaN = NULL), preserving row order as rid."""
    con = connect(database=False)
    cur = con.cursor()
    cur.execute(f"CREATE DATABASE IF NOT EXISTS {q(DB['database'])} CHARACTER SET utf8mb4 COLLATE {COLL}")
    cur.execute(f"USE {q(DB['database'])}")
    t = q(table(name))
    cur.execute(f'DROP TABLE IF EXISTS {t}')
    defs = []
    for c in df.columns:
        L = int(df[c].dropna().str.len().max()) if df[c].notna().any() else 1
        typ = f'VARCHAR({max(1, L)})' if L <= MAX_VARCHAR else 'TEXT'
        defs.append(f'{q(c)} {typ} COLLATE {COLL} NULL')
    cur.execute(f'CREATE TABLE {t} (rid INT NOT NULL PRIMARY KEY, {", ".join(defs)}) '
                f'ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE={COLL}')
    sql = f'INSERT INTO {t} (rid, {", ".join(q(c) for c in df.columns)}) VALUES ({", ".join(["%s"] * (df.shape[1] + 1))})'
    vals = df.astype(object).where(df.notna(), None).values.tolist()
    for i in range(0, len(vals), chunk):
        cur.executemany(sql, [(i + j, *row) for j, row in enumerate(vals[i:i + chunk])])
    con.commit()
    cur.close(); con.close()


def fetch(name, con=None):
    """Read D_<name> back as a frame of strings (NaN = NULL) in rid order, with the stored column order."""
    own = con is None
    con = con or connect()
    cur = con.cursor()
    cur.execute(f'SELECT * FROM {q(table(name))} ORDER BY rid')
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    cur.close()
    if own:
        con.close()
    df = pd.DataFrame(rows, columns=cols, dtype=object)
    if not np.array_equal(df['rid'].to_numpy(dtype=np.int64), np.arange(len(df))):
        raise RuntimeError(f'{table(name)}: rid is not 0..n-1')
    df = df.drop(columns='rid')
    return df.astype('str').where(df.notna(), np.nan) if len(df) else df


def ensure_indexes(con, name, lhs_sets):
    """One secondary index per distinct RDR premise X (columns of X), created if missing; idempotent."""
    t = table(name)
    cur = con.cursor()
    cur.execute('SELECT COLUMN_NAME, DATA_TYPE FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s',
                (DB['database'], t))
    longcol = {c for c, ty in cur.fetchall() if (ty.decode() if isinstance(ty, bytes) else ty).lower() == 'text'}
    cur.execute('SELECT DISTINCT INDEX_NAME FROM information_schema.STATISTICS WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s',
                (DB['database'], t))
    have = {r[0] for r in cur.fetchall()}
    skipped = 0
    for X in sorted(set(X for X in lhs_sets if X)):
        ix = 'ix_' + hashlib.sha1('|'.join(X).encode()).hexdigest()[:16]
        if ix in have:
            continue
        if len(have - {'PRIMARY'}) >= MAX_INDEXES:
            skipped += 1                                   # still correct, only slower (scan instead of seek)
            continue
        parts = ', '.join(f'{q(c)}({PREFIX})' if c in longcol else q(c) for c in X)
        cur.execute(f'CREATE INDEX {q(ix)} ON {q(t)} ({parts})')
        have.add(ix)
    con.commit()
    cur.close()
    if skipped:
        print(f'warning: {t}: {skipped} premises left unindexed (InnoDB index limit)', flush=True)


def instantiated(con, name, r, deps):
    """H_D instantiation on MySQL. For each RDR (B = b,) X -> A in deps: does it hold on tuple r in D, i.e. r.B = b
    (conditional RDR) and some tuple s != r has s.B = b, s.A non-null and s.X = r.X? One round-trip: a correlated
    EXISTS per RDR on the indexed premise columns. NULLs never match (s.x = NULL is not true), as in memory.
    deps carry 'X' (premise attributes), 'rhs' and 'cond' = (B, value string) or None."""
    if not deps:
        return []
    t = q(table(name))
    sub, args = [], []
    for d in deps:
        cond = []
        if d['cond']:
            cond = [f's.{q(d["cond"][0])} = %s']
        eq = [f's.{q(a)} = t.{q(a)}' for a in d['X']]
        e = ' AND '.join(eq + cond + ['s.rid <> t.rid', f's.{q(d["rhs"])} IS NOT NULL'])
        if d['cond']:
            sub.append(f'(t.{q(d["cond"][0])} = %s AND EXISTS (SELECT 1 FROM {t} s WHERE {e}))')
            args += [d['cond'][1], d['cond'][1]]
        else:
            sub.append(f'EXISTS (SELECT 1 FROM {t} s WHERE {e})')
    cur = con.cursor()
    cur.execute(f'SELECT {", ".join(sub)} FROM {t} t WHERE t.rid = %s', (*args, int(r)))
    row = cur.fetchone()
    cur.close()
    return [bool(v) for v in row]


def timed_update(con, name, r, cells):
    """Delete cells of tuple r (set to NULL) and roll back; returns the elapsed time of UPDATE + ROLLBACK."""
    import time
    t0 = time.perf_counter()
    cur = con.cursor()
    cur.execute(f'UPDATE {q(table(name))} SET {", ".join(f"{q(c)} = NULL" for c in cells)} WHERE rid = %s', (int(r),))
    con.rollback()
    cur.close()
    return time.perf_counter() - t0
