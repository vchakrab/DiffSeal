# What the evaluation generates for the paper

| File | Role |
|---|---|
| `numbers.tex`, `numbers.json`, `numbers_rev.tex` | one macro `\\ev<Name>` per number that the text states (written by `experiments/p2_tables.py`; do not edit) |
| `tables/T1s.tex`, `T2.tex`, `T_attacks.tex` | tables of Sec. 6: datasets, Exp versus Gum (reductions, times, memory), attacks at alpha = 1.25 |
| `tables/A_*.tex` | tables of App. E (all seven tables) |
| `figures/` | figure of the introduction (`binary`: weights and thresholds, data of Exp. 8), figures of Sec. 6 (`pareto`, `ablation`, `order`, `shapes`) and of App. E (`app_*`) |
| `data/` | raw files behind every figure and table (see `data/README.md`) |

`tools/export_to_paper.sh <paper directory>` copies `numbers.tex` to `content/eval_numbers.tex` and the tables to
`tables/eval` and `tables/eval_full` of the paper; with `--figures` it also copies the figures. The text of Sec. 6 and of
App. E is part of the paper sources (`content/evaluation.tex`, `content/appendix_eval.tex`); every number in it is one of
the macros of `numbers.tex`, and assertions in `p2_tables.py` stop the run if a statement of the text no longer holds.

Terms: a mask is *certified* on a database if its dependency leakage there is at most L0; it is *universally certified*
if it is certified on every possible database; *value-oblivious* = reads neither c* nor a cell of its inference zone.
