#!/bin/bash
# @file    build_onnx.sh
#          Turn the trained adapter into the model the swarm runs: merge it into Qwen3-0.6B, build an int4 ONNX
#          (onnxruntime-genai; the CPU graph also runs on the WebGPU execution provider), score it on 300 held-out
#          notes, and publish it in 10 MiB pieces under work/serve/model-ft/.
#          Usage: build/build_onnx.sh work/adapters/round-3.json
# @author  Dan Desjardins
# @date    2026-12-04
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
$PY build/merge_adapter.py "$1" --out work/merged
rm -rf work/onnx
$PY -m onnxruntime_genai.models.builder -i work/merged -o work/onnx -p int4 -e cpu \
  --extra_options op_types_to_quantize=MatMul/Gather > work/onnx-build.log 2>&1 \
  || { echo "ONNX build failed; end of work/onnx-build.log:" >&2; tail -20 work/onnx-build.log >&2; exit 1; }
$PY build/eval_labels.py work/onnx --split test --n 300
rm -rf work/serve/model-ft
$PY lib/pieces.py work/onnx/model.onnx.data work/serve/model-ft
cp work/onnx/model.onnx work/onnx/genai_config.json work/serve/model-ft/
