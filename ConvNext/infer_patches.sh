#!/bin/bash

remote_dir="/local/s3255522/FMSynth-API/ConvNext"

shopt -s nullglob
set -e

for model_file in ./*.pt; do
    filename="${model_file##*/}"
    patch_file="${model_file%.pt}.sysex"

    inference_script="inference.py"

    uv run "$inference_script" $1 "$model_file" "$patch_file"
done
