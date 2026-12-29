# DiffSeal Evaluation

## Layout

| Path | What it holds |
|---|---|
| `config.yaml` | every parameter: α grids, δ (0 and 5%), seeds, number of requests, λ, MySQL port |
| `data/raw/rd_*.csv` | the seven input tables (Rdatasets, unchanged); `results/screen/six.txt` lists them |
| `src/dseal/` | the library: model, leakage, mechanisms (Min, Exp, Gum), sampled databases, MySQL instantiation |
| `experiments/` | one script per experiment (`e*`, `x_*`) and per output step (`p0`–`p2b`) |
| `figures/p3_figures.py` | every figure |
| `deps/` | weighted RDR catalogs per table (output of `e0_catalogs.py`) |
| `results/` | stored outputs: `raw/`, `worlds/`, `final/`, `holoclean/`, `sigma_variants/`, `logs/runlog.csv` |
| `paper/sub/` | generated `numbers.tex`, `numbers_rev.tex` (one `\ev<Name>` macro per number), `tables/`, `figures/`, `data/` |
| `tools/` | MySQL server, step logger, export to the paper, HoloClean setup |
| `tests/` | unit tests of the Min ILP |

## Setup

Python 3.13 (the stored results were produced with 3.13.9 and the versions in `requirements.txt`):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`gurobipy` needs a Gurobi licence; the size-limited licence that ships with the pip package is enough for our datasets. Keep the venv active when running the scripts below.

## A. Rebuild the paper outputs from the stored results (a few minutes)

```bash
tools/reproduce_from_results.sh
```

Reads `results/` and rewrites `paper/sub/{numbers.tex, numbers_rev.tex, tables/, figures/, data/}`. No database is
needed.

## B. Rerun the experiments

Needs, in addition, macOS with Homebrew MySQL 9.7 (`brew install mysql@9.7`). `tools/db.sh start` runs a private server
on 127.0.0.1:3308 with its data in `.mysql/` (`tools/db.sh stop`, `tools/db.sh reset`).

```bash
./reproduce.sh            # everything, from the input tables (RDR discovery included)
./reproduce.sh results    # skip the rebuild of the base tables (about 15 minutes) and start from results/raw
```

The timing step (`e6_online.py`) should run with nothing else using the machine. Every step goes through
`tools/run_logged.sh`, which writes `results/logs/<step>_<table>.log` and one line per step to
`results/logs/runlog.csv`; a non-zero `exit` there marks a failed step (124 = time limit).

`./run_from_worlds.sh` is the script of the stored results.

## C. Full rerun, including HoloClean and the rediscovery of Σ (several hours)

```bash
tools/holoclean/setup.sh hc_work    # Python 3.8 x86_64 venv (needs uv; Rosetta on Apple silicon), see the script for PostgreSQL
./run_all_final.sh
```

`run_all_final.sh` runs `./reproduce.sh`, HoloClean on every table, `tools/revision.sh` (Σ rediscovered for each
variant, into `variants/`) and then rebuilds every table, number and figure from the fresh outputs.
`./finish_with_stored_sigma.sh` (started alongside) replaces the rediscovery of Σ by the stored variants in
`results/sigma_variants/`.

## Local state

`.mysql/`, `hc_work/`, `variants/` and `legacy/` are not tracked: the scripts above rebuild the first three, and
`legacy/` holds earlier code and runs (`legacy/MOVE_LOG.tsv` records how they were moved there).
