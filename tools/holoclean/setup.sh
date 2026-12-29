#!/bin/bash
# Environment for tools/holoclean/run_hc.py (Exp. 9, third attacker). HoloClean needs Python 3.8 or older, PyTorch and
# PostgreSQL. Its pinned versions (Python 3.6, torch 1.0.1) are no longer installable; these work and are what we used:
#   Python 3.8, numpy 1.18.5, pandas 0.25.3, scikit-learn 0.22.2, scipy 1.4.1, sqlalchemy 1.3.24, psycopg2-binary 2.8.6,
#   torch 1.4.0, pyitlib 0.2.3 (installed without dependencies), python-Levenshtein, tqdm; PostgreSQL 16.
# Two shims (stubs/): gensim is imported only by HoloClean's language-model featurizer, which we do not use, and
# time.clock, removed in Python 3.8, is mapped to time.perf_counter.
# Usage: tools/holoclean/setup.sh <work directory>; then, per table,
#   python experiments/x_holoclean.py <table>
#   HOLOCLEAN_DIR=<work>/holoclean PYTHONPATH=<work>/stubs <work>/venv38/bin/python tools/holoclean/run_hc.py results/holoclean/<table>
#   python experiments/x_holoclean_eval.py
set -e
w="$1"; mkdir -p "$w" && cd "$w"
git clone https://github.com/HoloClean/holoclean.git && (cd holoclean && git checkout d4f5929a8e4d92d4f41eb058c04c96cdcb0af767)
uv venv -p 3.8 venv38
VIRTUAL_ENV=$PWD/venv38 uv pip install numpy==1.18.5 pandas==0.25.3 psycopg2-binary==2.8.6 scikit-learn==0.22.2 scipy==1.4.1 \
  sqlalchemy==1.3.24 tqdm python-Levenshtein torch==1.4.0 setuptools'<70'
VIRTUAL_ENV=$PWD/venv38 uv pip install --no-deps pyitlib==0.2.3 future
mkdir -p stubs/gensim && printf 'class FastText:\n    pass\n' > stubs/gensim/models.py && touch stubs/gensim/__init__.py
printf 'import time\nif not hasattr(time, "clock"):\n    time.clock = time.perf_counter\n' > stubs/sitecustomize.py
# PostgreSQL: HoloClean connects to database holo on localhost as holocleanuser / abcd1234 (its defaults).
#   initdb -D pgdata -A trust; pg_ctl -D pgdata start
#   psql -h localhost -U postgres -c "CREATE USER holocleanuser WITH PASSWORD 'abcd1234' SUPERUSER;"
#   psql -h localhost -U postgres -c "CREATE DATABASE holo OWNER holocleanuser;"
