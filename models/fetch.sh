#!/usr/bin/env bash
# [host] Download the BERT/ViT ONNX models (too large for git) from the GitHub
# release and check their SHA-256. Files already present and correct are kept.
#   ./models/fetch.sh                      int8 models (~260 MB)
#   ./models/fetch.sh bert_fp32 vit_fp32   the models of the bf16 runs (~750 MB)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODELS_URL="${MODELS_URL:-https://github.com/ace-knu/iree-amd-aie/releases/download/models-v1}"
[ $# -gt 0 ] || set -- bert_int8 vit_int8
for name in "$@"; do
  line="$(grep "/$name\.onnx\$" SHA256SUMS)" || { echo "unknown model '$name'" >&2; exit 2; }
  file="${line#*  }"
  if [ -f "$file" ] && echo "$line" | sha256sum -c --status; then
    echo "$file: present"
    continue
  fi
  curl -fL --retry 3 -o "$file.part" "$MODELS_URL/$name.onnx"
  echo "${line%% *}  $file.part" | sha256sum -c --quiet
  mv "$file.part" "$file"
  echo "$file: downloaded"
done
