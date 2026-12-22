#!/usr/bin/env bash
# Fixed socket: change the expert, never the adapter. Log in out/socket.log.   run_socket.sh [commands, default: targets fit test]
cd "$(dirname "$0")"; . ./env.sh
nvidia-run $PY -u socket_fit.py ${@:-targets fit test} 2>&1 | grep --line-buffered -vE 'Loading|falling back|longer than' >> out/socket.log
echo "finished, exit ${PIPESTATUS[0]}" >> out/socket.log
