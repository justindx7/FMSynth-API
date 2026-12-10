#!/bin/bash

remote_dir="/local/s3255522/FMSynth-API/ConvNext"

shopt -s nullglob

for model_file in ./*.pt; do
    filename="${model_file##*/}"
    patch_file="${model_file%.pt}.sysex"

    # Use new_inference.py for model files ending in _j.pt or _k.pt.
    if [[ "$filename" == *_j.pt || "$filename" == *_k.pt ]]; then
        inference_script="new_inference.py"
    else
        inference_script="inference.py"
    fi

    uv run "$inference_script" flute.wav "$model_file" "$patch_file"
done
