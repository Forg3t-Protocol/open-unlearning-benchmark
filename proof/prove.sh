#!/usr/bin/env bash
# Prove every shard in DIR (from inputs.py) and keep compressed proofs in OUT. Needs scarb 2.22.0 and about 25 GB of RAM.
set -euo pipefail
ARGS=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); cd "$(dirname "$0")"
scarb build
for f in "$ARGS"/*.json; do
  n=$(basename "$f" .json); [ -s "$OUT/$n.json.xz" ] && continue
  s=$(date +%s)
  scarb prove --execute --no-build --executable-name main --arguments-file "$f" > "$OUT/last.log" 2>&1
  p=$(sed -n 's/^ *Saving proof to: //p' "$OUT/last.log")
  scarb verify --proof-file "$p" >> "$OUT/last.log" 2>&1
  xz -T0 -6 -c "$p" > "$OUT/$n.tmp" && mv "$OUT/$n.tmp" "$OUT/$n.json.xz"
  echo "$n $(( $(date +%s) - s ))s" >> "$OUT/times.txt"
done
echo done >> "$OUT/times.txt"
