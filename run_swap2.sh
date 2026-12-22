#!/usr/bin/env bash
# Harder swap: train a second story model from a different random start, then run swap2.py. Log in out/swap2.log.
cd "$(dirname "$0")"; . ./env.sh
{ nvidia-run $PY -u train.py --name tiny2 --seed 2 --batch 32 --compile --steps 13000 --minutes 90 --eval-every 250 \
  && nvidia-run $PY -u swap2.py teach fit test; } 2>&1 | grep --line-buffered -vE 'Loading|falling back|longer than|Writing model shards' >> out/swap2.log
echo "finished, exit ${PIPESTATUS[0]}" >> out/swap2.log
