import torch
from torch import Tensor
from torch.utils import data
import numpy as np
from libpatch import PatchInterface
from dx7pytorch import DXSynth
import time
import multiprocessing

multiprocessing.set_start_method("fork")

class RandDX7Dataset(data.Dataset):
    def __init__(self, 
        npatches: int, 
        sample_rate: int,
        dataset_dir: str,
        midi_note: int,
        velocity: int,
        note_on_len: int,
        note_off_len: int,
        verbose: bool = True,
        dx7_algorithm: int | None = None,
        split: float = 0.5,
        is_trainset: bool = False,
        seed: np.uint64 = np.uint64(0)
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
        - verbose: print a message saying "dataset initiated". or not.
        - dx7_algorithm: the DX7 algorithm to be used. Will be set randomly if None.
        
        """
        
        self.npatches: int  = npatches
        self.sample_rate = sample_rate
        self.midi_note: int = midi_note
        self.velocity: int = velocity
        self.note_on_len: int = note_on_len
        self.note_off_len: int = note_off_len
        
        self.patchgen: PatchInterface = PatchInterface(dataset_dir, split, is_trainset, seed)
        self.synth = DXSynth(sampling_frequency=sample_rate)
        self.ppatches: np.ndarray = np.zeros(
                        (npatches, self.patchgen.PATCH_NBYTES))
        self.upatches: np.ndarray = np.zeros(
                        (npatches, self.patchgen.NPARAMS))
        
        for i in range(npatches):
            ppatch, upatch = self.patchgen.randpatch(dx7_algorithm)
            self.ppatches[i] = ppatch
            self.upatches[i] = upatch
        
        if verbose:
            print("Dataset initiated")
    
    def __len__(self) -> int:
        return self.npatches
        
    def __getitem__(self, index: int):
        patch = self.ppatches[index:index+1,:]

        note_audio = self.synth.synthesize(
                                patch,
                                self.midi_note, 
                                self.velocity, 
                                self.note_on_len, 
                                self.note_off_len
        )
        
        retval = {
            "audio": note_audio,
            "patch": self.upatches[index],
        }
        
        return retval
