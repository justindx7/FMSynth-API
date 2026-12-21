from pathlib import Path

from dx7pytorch import DXDataset
from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio
from torch.utils.data import DataLoader, Dataset
import numpy as np
import hashlib
import torch

from model import KEEP_INDICES
import torch.nn.functional as F


COLLECTION = "./dataset/collection.bin"
OUT_FOLDER = Path("./dataset/rendered")

SAMPLE_RATE = 16000  # 16kHz
VALID_NOTES = (36, 48, 60, 72, 84)
VALID_VELOCITIES = (100,)

NOTE_ON_LEN = SAMPLE_RATE
NOTE_OFF_LEN = SAMPLE_RATE
AUDIO_LEN = NOTE_ON_LEN + NOTE_OFF_LEN

BATCH_SIZE = 8
N_WORKERS = BATCH_SIZE // 2

SILENCE = 1e-3

def decide_split(patch):
    # decide split by hasing the vector of parameter values and then using the generated number as a value to decide in what split the patch goes
    output =  hashlib.sha256(patch.tobytes()).digest()[0] / 256
    if (output < 0.8):
        return 0
    elif (output < 0.9):
        return 1
    else:
        return 2

def render(dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=N_WORKERS)
    audio = np.empty((len(dataset), AUDIO_LEN), dtype=np.float32)
    peaks = np.empty(len(dataset), dtype=np.float32)
    i:int = 0
    for data in loader:
        # get batch_size amount of audio sampel buffers
        batch = data["audio"][:,0].numpy()
        audio[i : (i + len(batch))] = batch
        # get the max abslute values from the audio buffer = peaks
        peaks[i : (i + len(batch))] = np.abs(batch).max(axis=1)
        i += len(batch)
    return audio, peaks

def remove_duplicates(dataset):
    unpacked = np.stack([np.array(dataset.unpack_packed_patch(p)[:145], dtype=np.uint8) for p in dataset.patches])
    # all indexes with unique patches for the parameters we are prediciting
    _, keep = np.unique(unpacked[:,KEEP_INDICES], axis=0, return_index=True)
    indexes_to_keep  = np.sort(keep)
    # also change the dataset patches so we don't render the audio clips anymore
    dataset.patches = dataset.patches[indexes_to_keep]
    return unpacked[indexes_to_keep]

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

    patches = remove_duplicates(dataset)
    # array with what patch belongs in what split
    split = np.array([decide_split(p[KEEP_INDICES]) for p in patches], dtype=np.uint8)

    audio, peaks = render(dataset)
    quietest_note = peaks.reshape(-1, len(VALID_NOTES)).min(axis=1)
    split[(quietest_note <= SILENCE)] = 3 # 3 for patches we don't want to save in our dataset because they dont make any sound
    
    print(f'{int((split == 3).sum())} silent dropped')
    np.save(OUT_FOLDER / "audio.npy", audio)
    np.save(OUT_FOLDER / "patches.npy", patches)
    np.save(OUT_FOLDER / "split.npy", split)

class DX7Dataset(Dataset):
    def __init__(self, folder, split=None):
        folder = Path(folder)

        self.audio = np.load(folder / "audio.npy", mmap_mode="r")
        self.patches = np.load(folder / "patches.npy")
        self.splits = np.load(folder / "split.npy")

        self.samples_per_patch = len(self.audio) // len(self.patches)

        patch_indices = (
            np.where(self.splits == split)[0]
            if split is not None
            else np.where(self.splits != 3)[0]
        )

        self.indices = (
            patch_indices[:, None] * self.samples_per_patch
            + np.arange(self.samples_per_patch)
        ).flatten()

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        audio_idx = self.indices[idx]
        patch_idx = audio_idx // self.samples_per_patch

        audio = torch.from_numpy(self.audio[audio_idx].copy()).unsqueeze(0)
        patch = torch.from_numpy(self.patches[patch_idx].copy()).long()
        return {
            "audio": audio,
            "patch": patch
        }

if __name__ == "__main__":
    main()
