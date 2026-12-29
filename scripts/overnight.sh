#!/usr/bin/env bash
# Trains until done. Waits while the laptop is on battery or another job uses the graphics
# card, and continues from the last checkpoint after any interruption.
# Usage: scripts/overnight.sh NAME [options of scripts.train]
set -u
export OMP_NUM_THREADS=2
cd "$(dirname "$0")/.."
name=$1; shift
mkdir -p "runs/$name"
echo $$ > "runs/$name/pid"
child=
trap 'echo "$(date +%T) asked to stop"; [ -n "$child" ] && kill "$child" 2>/dev/null && wait "$child"; exit 143' TERM INT
started=$(date +%s)
failures=0
while [ "$failures" -lt 5 ]; do
  .venv/bin/python -m scripts.wait_for_gpu & child=$!; wait "$child"
  nice -n 5 .venv/bin/python -m scripts.train board --name "$name" --started "$started" "$@" & child=$!
  wait "$child"; code=$?
  case $code in
    0) echo "$(date +%T) done"; exit 0 ;;
    75) echo "$(date +%T) paused: on battery or the graphics card is needed elsewhere" ;;
    *) failures=$((failures + 1)); echo "$(date +%T) stopped with code $code, failure $failures of 5"; sleep 30 & child=$!; wait "$child" ;;
  esac
done
echo "$(date +%T) gave up after $failures failures"; exit 1
