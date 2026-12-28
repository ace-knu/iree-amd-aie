#!/usr/bin/env bash
# [host] Compile and run BERT-base / ViT-B/16 on CPU + NPU at the fastest known
# settings: root placement, 1-column designs merged into one PDI, hardware
# context reuse. Get the models first with models/fetch.sh.
#   ./scripts/docker/run-model.sh <bert_int8|vit_int8|bert_bf16|vit_bf16> [e2e|compile|run] [args...]
# `e2e` (default) compiles and runs; `run` runs again without compiling. The
# remaining args go to scripts/onnx/<step>.py. Output: build/onnx/<name>.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
cd "$root"

name="${1:-}"
int8=(--ukernel all --vectorize on --extra-flag=--iree-amdaie-vectorize-requantization)
bf16=(--numeric bf16)
case "$name" in
  bert_int8) onnx=bert_base/bert_int8 input=bert_base/input_ids
    flags=("${int8[@]}" --extra-flag=--iree-amdaie-vectorize-float-epilogues
           --extra-flag=--iree-amdaie-dynamic-buffer-select) ;;
  vit_int8) onnx=vit_base/vit_int8 input=vit_base/image
    flags=("${int8[@]}") ;;
  bert_bf16) onnx=bert_base/bert_fp32 input=bert_base/input_ids
    flags=("${bf16[@]}") ;;
  vit_bf16) onnx=vit_base/vit_fp32 input=vit_base/image
    # demote-convolutions: workaround for a stride bug in the bf16 demotion.
    flags=("${bf16[@]}" --extra-flag=--iree-amdaie-demote-convolutions=false
           --extra-flag=--iree-amdaie-vectorize-float-epilogues) ;;
  *) echo "usage: $0 <bert_int8|vit_int8|bert_bf16|vit_bf16> [e2e|compile|run] [args...]" >&2; exit 2 ;;
esac
shift
step=e2e
case "${1:-}" in e2e|compile|run) step="$1"; shift ;; esac
[ -f "models/$onnx.onnx" ] || { echo "models/$onnx.onnx not found; run ./models/fetch.sh ${onnx##*/}" >&2; exit 1; }

# Measured NPU run times per column count, read by the column planner.
t=/workspace/scripts/onnx/cost_tables
compile_args=("models/$onnx.onnx" --outdir "build/onnx/$name" --epilogue elementwise
  "${flags[@]}"
  --extra-flag=--iree-amdaie-enable-infinite-loop-around-core-block=true
  --extra-flag=--iree-amdaie-num-cols=1
  --extra-flag=--iree-amdaie-merge-pdis
  --extra-flag=--iree-amdaie-merge-pdis-auto
  --extra-flag=--iree-amdaie-lift-core-constants
  "--extra-flag=--iree-amdaie-cost-table=$t/bert_bf16.json,$t/vgg_bf16_a.json,$t/vgg_bf16_b.json")
run_args=(--input "models/$input.npy" --run-flag=--amdxdna_context_reuse=8 --benchmark 10)
case "$step" in
  compile) args=("${compile_args[@]}") ;;
  run) args=("build/onnx/$name" "${run_args[@]}") ;;
  e2e) args=("${compile_args[@]}" "${run_args[@]}") ;;
esac
exec "$here/run-onnx.sh" "$step" "${args[@]}" "$@"
