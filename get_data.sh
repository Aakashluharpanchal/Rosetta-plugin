#!/usr/bin/env bash
# Downloads what the experiments read, pinned where possible. Safe to re-run.
#   TinyStories V2 (CDLA-Sharing-1.0)        -> data/            (the expert's stories, about 2 GB)
#   databricks-dolly-15k (CC BY-SA 3.0)      -> data/dolly/      (ordinary text for the Rosetta fit)
#   Qwen3.5-0.8B (Apache 2.0)                -> models/          (the main model, never changed)
set -euo pipefail
cd "$(dirname "$0")"; mkdir -p data/dolly models/Qwen3.5-0.8B
get() { [ -f "$2" ] && return; curl -fL -C - --retry 5 -sS "$1" -o "$2.part"; mv "$2.part" "$2"; echo "$2 done"; }
REV=f54c09fd23315a6f9c86f9dc80f725de7d8f9c64
for f in TinyStoriesV2-GPT4-valid.txt TinyStoriesV2-GPT4-train.txt; do
  get "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/$REV/$f" "data/$f"
done
get https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl data/dolly/dolly.jsonl
for f in config.json model.safetensors-00001-of-00001.safetensors model.safetensors.index.json \
         tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja LICENSE; do
  get "https://huggingface.co/Qwen/Qwen3.5-0.8B/resolve/main/$f" "models/Qwen3.5-0.8B/$f"
done
