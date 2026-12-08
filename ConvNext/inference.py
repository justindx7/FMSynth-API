"""DX7 Patch Generation using a trained PatchGenerator model"""

import sys
from typing import NoReturn

import torch
import torchaudio

from model import PatchGenerator, Audio2Spectrogram

# Training constants

SAMPLE_RATE = 16000  # sample rate
VALID_NOTES = (60,)
VALID_VELOCITIES = (100,)
NOTE_ON_LEN = SAMPLE_RATE
NOTE_OFF_LEN = SAMPLE_RATE
SUBSAMPLE_RATIO = 0.1
RANDOM_SEED = 1234

# Setup torch accelerator device
device = (
    torch.accelerator.current_accelerator()
    if torch.accelerator.is_available()
    else torch.device("cpu")
)

# Inference functions


def convert_to_full_patch(pred_vector: list) -> list:
    """Add patch configurations that were not predicted by the model"""
    # TODO: find suitable default values
    return pred_vector


def perform_inference(model: PatchGenerator, converter: Audio2Spectrogram, audio: torch.Tensor) -> list:
    """Evaluate the current model on the validation set"""
    model.eval()
    with torch.no_grad():
        # input conversion to spectrogram
        x = converter.forward(audio.to(device)).unsqueeze(0) #make it batched
        # predict
        preds = model.forward(x)
        # convert to configuration classes
        return [p.argmax(dim=1).item() for p in preds]
        # TODO: show loss of configuration compared to original sample


# Main inference interface


def print_usage_and_exit() -> NoReturn:
    print("Usage:", sys.argv[0], "<path/to/c3_or_a2_sample.wav>", file=sys.stderr)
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

    return audio.unsqueeze(0) # make the input batched


def main():
    # We expect a filepath as argument
    if len(sys.argv) < 2:
        print_usage_and_exit()

    # Load models onto the accelerator device
    audio_to_spec = Audio2Spectrogram().to(device)
    model = PatchGenerator().to(device)

    # Load model weights from .pt file
    model.load_state_dict(torch.load("best_model.pt", weights_only=True))

    # Load the input audio sample
    audio = load_audio(sys.argv[1]).to(device)

    # Perform inference
    predictions = perform_inference(model, audio_to_spec, audio)

    # Generate full patch vector
    patch = convert_to_full_patch(predictions)
    print("Output patch:")
    print(patch)

    # TODO: Save patch vector to json or something more fitting

if __name__ == "__main__":
    main()
