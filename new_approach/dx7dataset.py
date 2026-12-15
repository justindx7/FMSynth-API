import torch
from torch import Tensor
from torch.utils.data import Dataset
import numpy as np
from libpatch import PatchInterface
from dx7pytorch import DXSynth
import time
import multiprocessing

multiprocessing.set_start_method("fork")

class RandPatchDataset(Dataset):
    def __init__(self, npatches: int, dataset_dir: str, sample_rate: int):
        self.patchgen: PatchInterface = PatchInterface(dataset_dir)
        self.synth = DXSynth(sample_rate)
        self.sample_rate = sample_rate
        
        self.npatches: int  = npatches
        self.ppatches: Tensor = torch.zeros((npatches, self.patchgen.PATCH_NBYTES))
        self.upatches: Tensor = torch.zeros((npatches, self.patchgen.NPARAMS))
        
        for i in range(npatches):
            ppatch, upatch = self.patchgen.randpatch()
            self.ppatches[i] = torch.from_numpy(ppatch)
            self.upatches[i] = torch.from_numpy(upatch)
    
    def __len__(self) -> int:
        return self.npatches
    
    def __getitem__(self, index) -> tuple[Tensor, Tensor]:
        MIDI_NOTE = 60
        VELOCITY = 100
        NOTE_ON_LEN = self.sample_rate
        NOTE_OFF_LEN = self.sample_rate
        note_audio = self.synth.synthesize(self.ppatches[index], MIDI_NOTE, VELOCITY, NOTE_ON_LEN, NOTE_OFF_LEN)
        return torch.from_numpy(note_audio), self.upatches[index]

start = time.time()
print("Starting     \t\t", time.time()-start)
dataset = RandPatchDataset(10000, "dataset", 16000)
print("Generated data\t\t", time.time()-start)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False, num_workers=16)
print("Made data loader\t", time.time()-start)
features, labels = next(iter(dataloader))
print("Got batch       \t", time.time()-start)