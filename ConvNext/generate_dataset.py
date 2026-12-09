from pathlib import Path

from dx7pytorch import DXDataset
from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio
from torch.utils.data import DataLoader
import numpy as np
import hashlib

COLLECTION = "./dataset/collection.bin"
OUT_FOLDER = Path("./dataset/rendered")

SAMPLE_RATE = 16000  # 16kHz
VALID_NOTES = (60,)
VALID_VELOCITIES = (100,)

NOTE_ON_LEN = SAMPLE_RATE
NOTE_OFF_LEN = SAMPLE_RATE
AUDIO_LEN = NOTE_ON_LEN + NOTE_OFF_LEN

BATCH_SIZE = 8
N_WORKERS = BATCH_SIZE // 2

def decide_split(patch):
    # decide split by hasing the vector of parameter values and then using the generated number as a value to decide in what split the patch goes
    output =  hashlib.sha256(patch.tobytes()).digest()[0] / 256
    if (output < 0.8):
        return 0
    elif (output < 0.9):
        return 1
    else:
        return 2


def render(dataset, audio):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=N_WORKERS)
    peaks = np.empty(len(dataset), dtype=np.float32)
    i:int = 0
    for data in loader:
        # get batch_size amount of audio sampel buffers
        batch = data["audio"][:,0].numpy()
        audio[i : (i + len(batch))] = batch
        # get the max abslute values from the audio buffer = peaks
        peaks[i : (i + len(batch))] = np.abs(batch).max(axis=1)
        i += len(batch)
    audio.flush()
    return peaks

def main():
    OUT_FOLDER.mkdir(parents=True, exist_ok=True)
    dataset = DXDataset(
        SAMPLE_RATE,
        COLLECTION,
        valid_notes=VALID_NOTES,
        valid_velocities=VALID_VELOCITIES,
        note_on_len=NOTE_ON_LEN,
        note_off_len=NOTE_OFF_LEN,
        # only patches that use only the ratio setting
        filter_function=all_ratio,
        # only single notes are produced
        mode_probabilities=[1.0, 0.0, 0.0],
    )

    


if __name__ == "__main__":
    main()
