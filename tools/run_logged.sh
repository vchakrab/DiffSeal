#!/bin/bash
# usage: tools/run_logged.sh <dataset> <step> <timeout_s> <command...>
# Runs the command from experiments/, writes stdout+stderr to results/logs/<step>_<dataset>.log and appends one line
# (UTC start, dataset, step, exit code, seconds, command) to results/logs/runlog.csv. Exit code 124 = time limit hit.
root="$(cd "$(dirname "$0")/.." && pwd)"
d="$1"; step="$2"; lim="$3"; shift 3
log="$root/results/logs/runlog.csv"
[ -f "$log" ] || echo "utc_start,dataset,step,exit,seconds,command" > "$log"
t0=$(date +%s); ts=$(date -u +%FT%TZ)
if command -v timeout >/dev/null; then TO=(timeout "$lim"); else TO=(perl -e 'alarm shift; exec @ARGV or exit 127' "$lim"); fi   # macOS has no timeout
( cd "$root/experiments" && "${TO[@]}" "$@" ) > "$root/results/logs/${step}_${d}.log" 2>&1
rc=$?
echo "$ts,$d,$step,$rc,$(( $(date +%s) - t0 )),\"$*\"" >> "$log"
exit $rc
