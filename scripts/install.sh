#!/usr/bin/env bash
# install.sh: everything from a fresh clone to an answering server, one step after the other. Stop it at any time; started again it goes on.
cd "$(dirname "$0")"
for step in check toolchain build check weights convert start smoke; do echo; echo "==== scripts/$step.sh"; bash "./$step.sh" || { echo "install.sh: stopped at scripts/$step.sh" >&2; exit 1; }; done
