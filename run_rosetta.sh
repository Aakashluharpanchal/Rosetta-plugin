#!/usr/bin/env bash
# Runs rosetta.py on the NVIDIA card; log in out/rosetta.log.   run_rosetta.sh teach fit practice test
cd "$(dirname "$0")"; . ./env.sh
nvidia-run $PY -u rosetta.py "$@" 2>&1 | grep --line-buffered -vE 'Loading|falling back|longer than' >> out/rosetta.log
echo "finished, exit ${PIPESTATUS[0]}" >> out/rosetta.log
