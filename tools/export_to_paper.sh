#!/bin/bash
# usage: tools/export_to_paper.sh <paper directory> [--figures]
# Copies what the evaluation generates into the LaTeX sources of the paper:
#   paper/sub/numbers.tex        -> content/eval_numbers.tex   (one macro \ev<Name> per number of the text)
#   paper/sub/numbers_rev.tex    -> content/eval_numbers_rev.tex (numbers of the revision, p2b_revision.py)
#   paper/sub/tables/T*.tex      -> tables/eval/               (tables of Sec. 6)
#   paper/sub/tables/A_*.tex     -> tables/eval_full/          (tables of App. E)
# and, with --figures,
#   paper/sub/figures/app_*.pdf  -> figures/eval_full/         (figures of App. E)
#   other paper/sub/figures/*.pdf -> figures/eval/             (figures of Sec. 6)
# The text of the paper is not touched.
set -e
root="$(cd "$(dirname "$0")/.." && pwd)"; dst="$1"
[ -d "$dst/content" ] || { echo "not a paper directory: $dst"; exit 1; }
mkdir -p "$dst/tables/eval" "$dst/tables/eval_full" "$dst/figures/eval" "$dst/figures/eval_full"
cp "$root/paper/sub/numbers.tex" "$dst/content/eval_numbers.tex"
[ -f "$root/paper/sub/numbers_rev.tex" ] && cp "$root/paper/sub/numbers_rev.tex" "$dst/content/eval_numbers_rev.tex"
cp "$root"/paper/sub/tables/T*.tex "$dst/tables/eval/"
cp "$root"/paper/sub/tables/A_*.tex "$dst/tables/eval_full/"
if [ "$2" = "--figures" ]; then
  for f in "$root"/paper/sub/figures/*.pdf; do
    case "$(basename "$f")" in app_*) cp "$f" "$dst/figures/eval_full/";; *) cp "$f" "$dst/figures/eval/";; esac
  done
fi
echo "exported to $dst"
