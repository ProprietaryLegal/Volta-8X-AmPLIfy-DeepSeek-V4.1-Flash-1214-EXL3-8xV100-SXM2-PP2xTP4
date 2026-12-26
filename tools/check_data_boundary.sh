#!/usr/bin/env bash
# Data-boundary scan (CONTRIBUTING.md). Refuses weights and archives, corpora (*.jsonl), private directories,
# files over 1 MiB and credential patterns.
#   --tree REF   scan every file in a commit (default HEAD)
#   --staged     scan the index (pre-commit)
set -euo pipefail
mode=${1:---tree}
ref=${2:-HEAD}
max=$((1024 * 1024))
cd "$(git rev-parse --show-toplevel)"

case "$mode" in
  --tree)   files=$(git ls-tree -r --name-only "$ref"); at="$ref:"; where=("$ref") ;;
  --staged) files=$(git diff --cached --name-only --diff-filter=ACMR); at=":"; where=(--cached) ;;
  *) echo "usage: $0 --tree [REF] | --staged" >&2; exit 2 ;;
esac

problems=0
flag() { echo "REFUSED: $1: $2" >&2; problems=$((problems + 1)); }
# One git process for all sizes and one for all contents: the engine alone is over 4,000 files.
secrets='(hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9]{32,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16})'
declare -A leaks=()
found=$(git grep -I -l -E -e "$secrets" "${where[@]}") || [ $? = 1 ]
while IFS= read -r f; do [[ -z "$f" ]] || leaks["${f#"$ref:"}"]=1; done <<< "$found"
while IFS=$'\t' read -r size f; do
  [[ -z "$f" ]] && continue
  case "$f" in
    *.safetensors|*.bin|*.gguf|*.pt|*.pth|*.whl|*.tar|*.tar.gz|*.tgz|*.zip|*.so|*.npy) flag "$f" "weight/binary/archive extension" ;;
    engine/src/tools/sm70/flash_v100_trace_cases.jsonl) ;;  # upstream's list of test switches, no text
    engine/src/vllm/triton_utils/v41_forms_seed.jsonl) ;;  # argument forms of our Triton programs, no text
    *.jsonl) flag "$f" "jsonl corpus or generated text" ;;
    generations/*|captures/*|private/*|data/*|logs/*|*/generations/*|*/captures/*|*/private/*) flag "$f" "private directory" ;;
  esac
  # A page file of the upstream engine is larger than what we would add ourselves.
  [[ "$f" == engine/src/vllm/entrypoints/serve/instrumentator/static/swagger-ui-bundle.js ]] || (( size <= max )) || flag "$f" "size $size > $max"
  [[ -z "${leaks[$f]:-}" ]] || flag "$f" "credential pattern"
done < <([[ -z "$files" ]] || paste <(sed "s|^|$at|" <<< "$files" | git cat-file --batch-check='%(objectsize)') <(cat <<< "$files"))

if (( problems )); then
  echo "data-boundary: $problems problem(s)" >&2
  exit 1
fi
echo "data-boundary: OK ($(wc -l <<< "$files") files, $mode $ref)"
