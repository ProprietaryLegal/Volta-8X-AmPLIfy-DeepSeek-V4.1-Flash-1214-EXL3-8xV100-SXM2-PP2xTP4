#!/usr/bin/env bash
# install.sh [--convert]: everything from a fresh clone to an answering server, one step after the other. Stop it at any time; started again it goes on.
# --convert: make the dense weights, the drafter and the Engram tables from the original weights instead of downloading them ready. The files are the same.
cd "$(dirname "$0")"
case "$*" in '') model=model.sh ;; --convert) model="weights.sh convert.sh model.sh" ;; *) echo "install.sh: unknown word $*; the only one is --convert" >&2; exit 1 ;; esac
run() { echo; echo "==== scripts/$*"; bash "./$@" || { echo "install.sh: stopped at scripts/$1" >&2; exit 1; }; }
run check.sh "$@"; run toolchain.sh; run build.sh; run check.sh "$@"
for step in $model start.sh smoke.sh; do run $step; done
