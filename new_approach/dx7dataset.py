import torch
from torch import Tensor
from torch.utils.data import Dataset
import numpy as np
from libpatch import PatchInterface
from dx7pytorch import DXSynth
import time
import multiprocessing

multiprocessing.set_start_method("fork")

class RandDX7Dataset(Dataset):
    def __init__(self, 
        npatches: int, 
        sample_rate: int,
        dataset_dir: str,
        midi_note: int,
        velocity: int,
        note_on_len: int,
        note_off_len: int,
    ):
        """
        A dataset of DX7 patches. Extracts data from existing patches and used
        that to generate an arbitrary amount of new patches, which can be used 
        for training. Also synthesizes the patches into audio on the fly.
        - npatches: the number of patches to generate
        - dataset_dir: path to a directory containing many DX7 sysex files
        - sample_rate: the sample rate of the output audio
        - midi_note: the midi note to generate output audio of
        - velocity: the velocity of the output audio
        - note_on_len/note_off_len: not sure tbh what these do but the synth needs them
        
        """
        
        self.npatches: int  = npatches
        self.sample_rate = sample_rate
        self.midi_note: int = midi_note
        self.velocity: int = velocity
        self.note_on_len: int = note_on_len
        self.note_off_len: int = note_off_len
        
        self.patchgen: PatchInterface = PatchInterface(dataset_dir)
        self.synth = DXSynth(sample_rate)
        self.ppatches: Tensor = torch.zeros((npatches, self.patchgen.PATCH_NBYTES))
        self.upatches: Tensor = torch.zeros((npatches, self.patchgen.NPARAMS))
        
        for i in range(npatches):
            ppatch, upatch = self.patchgen.randpatch()
            self.ppatches[i] = torch.from_numpy(ppatch)
            self.upatches[i] = torch.from_numpy(upatch)
    
    def __len__(self) -> int:
        return self.npatches
    
    def __getitem__(self, index) -> tuple[Tensor, Tensor]:
        note_audio = self.synth.synthesize(
                                self.ppatches[index], 
                                self.midi_note, 
                                self.velocity, 
                                self.note_on_len, 
                                self.note_off_len
        )
        return torch.from_numpy(note_audio), self.upatches[index]

