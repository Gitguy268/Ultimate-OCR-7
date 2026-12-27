#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
# build.sh BASE RUN [OUT] [ADAPTER] [STRENGTH]; set NO_MTP=1 when the base has no extra prediction layer (LightOnOCR)
name=Ultimate-OCR-7
base=${1:?Folder of the exact base model}
run=${2:?Folder with adapter.safetensors and training.json}
out=${3:-build}
adapter=${4:-adapter.safetensors}
strength=${5:-1}
dir="$out/$name"
converter=${LLAMA_CPP:?Set LLAMA_CPP to llama.cpp checkout}/convert_hf_to_gguf.py
python merge.py "$name" --base "$base" --run "$run" --adapter "$adapter" --strength "$strength" --output "$out"
tmp="$dir/decoder-bf16.gguf"
"${CONVERT_PYTHON:-python}" "$converter" "$dir" --outtype bf16 ${NO_MTP:+--no-mtp} --outfile "$tmp"
"${CONVERT_PYTHON:-python}" "$converter" "$dir" --mmproj --outtype bf16 --outfile "$dir/mmproj.gguf"
for q in Q5_K_M Q8_0; do
    fused="$dir/fused-$q.gguf"
    llama-quantize "$tmp" "$fused" "$q" 4
    "${CONVERT_PYTHON:-python}" webia_gguf.py "$fused" "$dir/$name-$q.gguf"
    rm "$fused"
done
rm "$tmp"
(cd "$dir" && shasum -a 256 ./* | sed 's|  ./|  |' > ../"$name".sha && mv ../"$name".sha SHA256SUMS)
