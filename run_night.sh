#!/usr/bin/env bash
# Plugin test through the fixed socket. Each argument is one quoted command for socket_night.py, run in order; log in out/night.log.
#   run_night.sh "teach3 B" "practise3 B" "newtest B seed=50"
# The laptop is kept awake while it runs. Stops at the first command that fails.
cd "$(dirname "$0")"; . ./env.sh
for c in "$@"; do
  systemd-inhibit --what=sleep:idle --who=tiny-open-model --why="plugin test" \
    nvidia-run $PY -u socket_night.py $c 2>&1 | grep --line-buffered -vE 'Loading|falling back|longer than' >> out/night.log
  s=${PIPESTATUS[0]}; echo "finished: $c, exit $s" >> out/night.log; [ "$s" = 0 ] || exit "$s"
done
