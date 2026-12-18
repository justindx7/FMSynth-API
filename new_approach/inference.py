"""DX7 Patch Generation using a trained PatchGenerator model"""

import sys
from sys import argv
from os.path import isfile
from typing import NoReturn

import torch
import torchaudio

# CHANGED THIS TO USE A OTHER MODEL ARCHITECTURE TEMPORARY
# from model import PatchGenerator, Audio2Spectrogram, KEEP_INDICES
from model import Model, KEEP_INDICES
from libpatch import save_patch

# Training constants

SAMPLE_RATE = 16000  # sample rate
VALID_NOTES = (60,)
VALID_VELOCITIES = (100,)
NOTE_ON_LEN = SAMPLE_RATE
NOTE_OFF_LEN = SAMPLE_RATE
SUBSAMPLE_RATIO = 0.1
RANDOM_SEED = 1234

# Setup torch accelerator device
# Put a bit weirdly in an if statement because otherwise it makes my IDE/language server freak out
device: torch.device = torch.device("cpu")
if torch.accelerator.is_available():
    acc = torch.accelerator.current_accelerator()
    if acc is not None:
        device = acc
print("Using device", device)

USE_AMP = device.type == "cuda" and torch.cuda.is_bf16_supported(
    including_emulation=False
)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True  # the input size never changes
    torch.set_float32_matmul_precision("high")  # TF32 for any remaining float32 matmuls

# torch.Size([1, 1, 255478])
# torch.Size([64, 1, 32000])


# Inference functions


# cite{https://homepages.abdn.ac.uk/d.j.benson/pages/dx7/sysex-format.txt}
# Note that there are actually 156 parameters listed here, one more than in
# a single voice dump. The OPERATOR ON/OFF parameter is not stored with the
# voice, and is only transmitted or received while editing a voice. So it
# only shows up in parameter change SYS-EX's.
def convert_to_full_patch(pred_vector: list) -> list:
    """Add patch configurations that were not predicted by the model"""
    # while the total number of parameters is 156 we only return 155 because
    # we convert this to a dx7 sysex single voice dump later,
    # and since OPERATOR ON/OFF is the last value anyways we just omit it
    total_n_of_params: int = 145  # we also omit names
    output: list = [0] * total_n_of_params
    output[126:134] = [99, 99, 99, 99, 50, 50, 50, 50]  # pitch EG: flat
    output[136] = 1  # osc key sync
    output[144] = 24  # transpose C3

    j: int = 0
    for i in range(total_n_of_params):
        if j < len(KEEP_INDICES) and i == KEEP_INDICES[j]:
            output[i] = pred_vector[j]
            j += 1

    return output


def perform_inference(model: Model, audio: torch.Tensor) -> list:
    """Evaluate the current model on the validation set"""
    model.eval()
    with torch.no_grad():
        # input conversion to spectrogram
        x = audio.to(device).unsqueeze(0)  # make it batched
        # predict
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP
        ):
            preds = [pred.float() for pred in model(x)]
        # convert to configuration classes
        return [pred.argmax(dim=1).item() for pred in preds]


# Main inference interface
def print_usage_and_exit() -> NoReturn:
    print(
        "Usage:",
        sys.argv[0],
        "<path/to/c3_or_a2_sample.wav> <path/to/model.pt> <path/to/outfile.sysex>",
        file=sys.stderr,
    )
    sys.exit(1)


def load_audio(path: str) -> torch.Tensor:
    audio, sample_rate = torchaudio.load(path)

    # Convert to mono
    audio = audio.mean(dim=0)

    # Resample if the file uses a different sample rate.
    if sample_rate != SAMPLE_RATE:
        audio = torchaudio.functional.resample(
            audio,
            orig_freq=sample_rate,
            new_freq=SAMPLE_RATE,
        )

    # keep only the first two seconds
    return audio[: 2 * SAMPLE_RATE].unsqueeze(0)  # make the input batched


def main():
    # We expect a filepath as argument
    if len(argv) != 4:
        print_usage_and_exit()

    if not isfile(argv[1]):
        print(
            f"'{argv[1]}' is not a file",
            file=sys.stderr,
        )
        print_usage_and_exit()

    if not isfile(argv[2]):
        print(
            f"'{argv[2]}' model weights not found.\nGenerate this file using `uv run train.py`",
            file=sys.stderr,
        )
        sys.exit(1)

    # Load models onto the accelerator device
    model = Model().to(device)

    # Load model weights from .pt file
    model.load_state_dict(torch.load(argv[2], weights_only=True, map_location=device))

    # Load the input audio sample
<<<<<<< HEAD
    audio = load_audio(sys.argv[1]).to(device)  # keep only first two seconds
=======
    audio = load_audio(sys.argv[1]).to(device)[:,:2*SAMPLE_RATE]
>>>>>>> 572992fb199daf4ccdbd47aa429d04244ccf3872

    # Perform inference
    predictions = perform_inference(model, audio)

    # Generate full patch vector
    patch = convert_to_full_patch(predictions)
    print("Output patch:")
    print(patch)

    # TODO: Save patch vector as .sysex file (1 voice dump??)
    # tensor_to_bulk_patches(patch, "KEETJESOES", argv[3])
    save_patch(patch, argv[3])


if __name__ == "__main__":
    main()
