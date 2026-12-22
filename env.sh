# Sourced by the run_*.sh scripts. Uses ./.venv if there is one, else the python3 on the PATH.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -x "$here/.venv/bin/python" ]; then PY="$here/.venv/bin/python"; else PY=python3; fi
export TOKENIZERS_PARALLELISM=true HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=0  # never download and run speed-up code from the internet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# nvidia-run puts a program on the NVIDIA card of a hybrid-graphics laptop; elsewhere it just runs it.
command -v nvidia-run > /dev/null || nvidia-run() { "$@"; }
