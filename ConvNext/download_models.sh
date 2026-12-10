#!/bin/bash

remote_dir="/local/s3255522/FMSynth-API/ConvNext"

for suffix in {a..j}; do
    host="dm009${suffix}"

    scp "${host}:${remote_dir}/best_accuracy.pt" "best_accuracy_${suffix}.pt"
    scp "${host}:${remote_dir}/best_loss.pt" "best_loss_${suffix}.pt"
done