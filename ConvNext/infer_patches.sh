#!/bin/bash

remote_dir="/local/s3255522/FMSynth-API/ConvNext"

for model_file in "*.pt"; do

    # if suffix == "j.pt" or "k.pt" use new_inference.py instead
    # patch_file should be model_file with .sysex extension instead of .pt
    uv run inference.py flute.wav ${model_file} ${patch_file}
done