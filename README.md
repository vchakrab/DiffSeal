# DiffSeal Evaluation
**[Star this repository]([https://](https://github.com/vchakrab/DiffSeal))** if you find this research useful!
**The evaluation artifact of DiffSeal.**

[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![MySQL 9.7](https://img.shields.io/badge/MySQL-9.7-orange.svg)](https://formulae.brew.sh/formula/mysql@9.7)
[![Gurobi 13](https://img.shields.io/badge/Gurobi-13.0-red.svg)](https://www.gurobi.com/)

---

**The main paper (12 pages + references) is available at:** *link to be added*

**The appendix is available at:** *link to be added*

The baseline Min used in this project is described in [this paper](https://www.vldb.org/pvldb/vol18/p3435-chakraborty.pdf).
The codebase of that project is available [here](https://github.com/HPI-Information-Systems/P2E2-Erasure).

---

## Overview

A deletion request asks to remove one cell. Rules that hold on the data (weighted relaxed denial rules, RDRs) can still
infer the deleted value from the cells that remain, so a mechanism also hides a few cells around it (a *mask*). This
repository evaluates three mechanisms on seven tables:

| Mechanism | What it does |
|---|---|
| **Min** | smallest mask that blocks every inference path to the deleted cell (Gurobi ILP) |
| **Exp** (E) | exponential mechanism over all masks of the inference zone, scored by a stored leakage table |
| **Gum** (G) | Gumbel-max over the prefixes of a one-pass order and Min's mask |

E and G are evaluated with a failure budget δ = 0 and δ = 5% (E<sub>δ</sub>, G<sub>δ</sub>). With δ > 0 they also look
at K = 8 databases sampled from the data.

## Figures, Tables and Numbers Used in the Paper

Everything the paper shows is already generated and stored in the repository:

| Folder | What it holds |
|---|---|
| **`paper/sub/figures/`** | every figure (PDF and PNG) |
| **`paper/sub/tables/`** | every table (LaTeX) |
| **`paper/sub/numbers.tex`**, **`numbers_rev.tex`** | every number of the text, one macro `\ev<Name>` per number |
| **`paper/sub/data/`** | the data behind the tables and figures (CSV) |
| **`results/`** | the raw experiment outputs these are computed from |

---

## Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                       Evaluation pipeline                       │
├─────────────────────────────────────────────────────────────────┤
│ 1. Inputs                                                       │
│  ├─ seven tables (data/raw/), parameters (config.yaml)          │
│  └─ weighted RDR catalog per table (deps/)                      │
├─────────────────────────────────────────────────────────────────┤
│ 2. Requests                                                     │
│  ├─ 100 deletion requests per table, leakage of every mask      │
│  └─ K = 8 sampled databases per request                         │
├─────────────────────────────────────────────────────────────────┤
│ 3. Experiments                                                  │
│  ├─ Min, Exp, Gum run from scratch: time and checks             │
│  └─ memory, theorem checks, attackers, HoloClean, Σ variants    │
├─────────────────────────────────────────────────────────────────┤
│ 4. Outputs                                                      │
│  ├─ exact results for every setting                             │
│  └─ tables, numbers and figures (paper/sub/)                    │
└─────────────────────────────────────────────────────────────────┘
```

## Datasets

Seven tables from [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/), unchanged (`data/raw/rd_*.csv`):

| Table | Content | Tuples | Attributes | RDRs (\|Σ\|) | Target attributes |
|---|---|---:|---:|---:|---:|
| HealthIns | Health insurance | 8,802 | 11 | 41 | 3 |
| PoliceShootings | Police shootings | 6,421 | 12 | 38 | 2 |
| GSSvocab | Social survey | 28,867 | 8 | 103 | 6 |
| Comics | Comic characters | 21,821 | 8 | 59 | 4 |
| GSS7402 | Women (GSS) | 9,120 | 9 | 21 | 4 |
| VietNamH | Households | 5,999 | 9 | 46 | 4 |
| Ohlsson | Motor insurance | 64,548 | 9 | 47 | 4 |

---

## Quick Start

1. **Clone the repository** to your machine.

2. **Create a virtual environment and install the requirements:**
   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Rebuild every table, number and figure from the stored results** (a few minutes, no database needed):
   ```bash
   tools/reproduce_from_results.sh
   ```
   This rewrites `paper/sub/`. To rerun the experiments themselves, see [Running](#running).

Activate the virtual environment (`source .venv/bin/activate`) in every new terminal before running a script.

## Requirements

| Requirement | Needed for | Notes |
|---|---|---|
| **Python 3.13** | everything | packages pinned in `requirements.txt` |
| **Gurobi** (v13.0) | the Min baseline | `gurobipy`; the size-limited licence that ships with the pip package is enough for our datasets |
| **MySQL 9.7** | rerunning the experiments | macOS with Homebrew: `brew install mysql@9.7`; `tools/db.sh` runs a private server |
| **uv**, **PostgreSQL** | rerunning HoloClean | see `tools/holoclean/setup.sh` (Python 3.8 x86_64; Rosetta on Apple silicon) |

Python packages (installed by `pip install -r requirements.txt`):
- `numpy`, `pandas`, `scipy`, `scikit-learn`: data processing and the learned attackers
- `matplotlib`: figures
- `gurobipy`: Gurobi Python bindings
- `mysql-connector-python`: MySQL driver
- `PyYAML`: reads `config.yaml`
- `pytest`: unit tests of the Min ILP

---

## Running

| Command | What it does |
|---|---|
| `tools/reproduce_from_results.sh` | rebuilds `paper/sub/` from the stored results (a few minutes) |
| `./reproduce.sh results` | reruns every experiment, starting from the stored base tables in `results/raw` |
| `./reproduce.sh` | as above, but also rebuilds the base tables (RDR discovery included) |
| `./run_all_final.sh` | everything, including HoloClean and the rediscovery of Σ for each variant (several hours) |

`./reproduce.sh` does the following in order:

1. Starts the private MySQL server (`tools/db.sh start`: 127.0.0.1:3308, data in `.mysql/`) and loads the tables
2. Runs the unit tests of the Min ILP
3. Builds the requests and the sampled databases (skipped with `results`)
4. Times Min, Exp and Gum on every request (`e6_online.py`)
5. Measures memory, checks the theorems and runs the attackers
6. Writes the tables, numbers and figures into `paper/sub/`

Run it with nothing else using the machine, so that the times are accurate. Every step is logged:
`results/logs/<step>_<table>.log` holds its output and `results/logs/runlog.csv` one line per step. A non-zero
`exit` there marks a failed step (124 = time limit).

`./run_from_worlds.sh` is the script of the stored results: it keeps the stored catalogs and requests, starts from the
sampled databases and also reruns HoloClean.

### Full rerun, including HoloClean and Σ

```bash
tools/holoclean/setup.sh hc_work    # Python 3.8 x86_64 venv (needs uv); see the script for PostgreSQL
./run_all_final.sh
```

`run_all_final.sh` runs `./reproduce.sh`, HoloClean on every table, `tools/revision.sh` (Σ rediscovered for each
variant, into `variants/`) and then rebuilds every table, number and figure. `./finish_with_stored_sigma.sh` (started
alongside) uses the stored Σ variants in `results/sigma_variants/` instead of rediscovering them.

### Default parameters (in `config.yaml`):
```yaml
workload:
  requests: 100          # deletion requests per table
alpha_grid: [1.0, 1.01, 1.02, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6]
shares:     [0.0, 0.1, 0.25, 0.5, 0.75]   # fraction of ln(alpha) given to eps_m
delta_star: 0.0          # default failure budget
delta_ext:  0.05         # failure budget of the settings with delta > 0
```

### Copying the outputs into the paper

```bash
tools/export_to_paper.sh <paper directory> --figures
```

This copies the numbers, tables and figures into the LaTeX sources of the paper; the text is not touched.

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'mysql'` (or another package)**

The virtual environment is not active, or the requirements are not installed:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

**`MySQL did not start`**

Check the server's log in `.mysql/mysqld.err`. If another program uses port 3308, stop it, or change `port` in both
`config.yaml` and `tools/db.sh`. To start from an empty server:
```bash
tools/db.sh reset
tools/db.sh start
```

**A step fails in `results/logs/runlog.csv`**

Its output is in `results/logs/<step>_<table>.log`. Exit code 124 means the step hit its time limit; the limit is the
number after the step's name in `reproduce.sh`.

**Times differ from the stored results, or a long run stops making progress**

The machine went to sleep or was busy. On macOS, keep it on the charger and prevent sleep for the whole run:
```bash
caffeinate -i -s ./reproduce.sh results
```

---

## Reproducibility Artifacts

The stored outputs are included, so the full run can be skipped:

- **`results/`**: raw experiment outputs (`raw/`, `worlds/`, `final/`, `holoclean/`, `sigma_variants/`)
- **`results/logs/runlog.csv`**: every step of the run that produced them, with its exit code and duration
- **`paper/sub/`**: the tables, numbers and figures as they appear in the paper

`.mysql/`, `hc_work/`, `variants/` and `legacy/` are not tracked: the scripts above rebuild the first three, and
`legacy/` holds earlier code and runs.

## Dependency Weight Artifacts

The weighted RDR catalogs are in **`deps/<table>/rdr_catalog.csv`**, computed by **`experiments/e0_catalogs.py`**.
`experiments/x_measures.py` compares the weights against the measures of the literature (g3, λ, τ, μ+).

---

## Project Structure

```
DiffSeal/
├── config.yaml                    # every parameter
├── reproduce.sh                   # entry point: rerun the experiments
├── run_all_final.sh               # full rerun, including HoloClean and Σ
├── requirements.txt               # Python packages
│
├── src/dseal/                     # the library
│   ├── model.py                   # requests, inference zone, hypergraphs
│   ├── mechanisms.py              # Min, Exp, Gum
│   ├── online.py                  # the mechanisms as run per request
│   ├── worlds.py                  # sampled databases
│   ├── weights.py                 # RDR weights
│   └── db.py                      # MySQL instantiation
│
├── experiments/                   # one script per experiment (e*, x_*) and output step (p0–p2b)
├── figures/p3_figures.py          # every figure
├── tools/                         # MySQL server, step logger, export, HoloClean setup
├── tests/                         # unit tests of the Min ILP
│
├── data/raw/                      # the seven input tables
├── deps/                          # weighted RDR catalogs per table
├── results/                       # stored experiment outputs and logs
└── paper/sub/                     # generated tables, numbers and figures
```

## Acknowledgements

*Built with ❤️ for privacy protection research*

Experiment scripts were generated with the help of Claude.
