# TODO:
# - Generate audio on the fly
# - Add comments to this file
# - Come up with more default patch names
# - Maybe move the class out of __init__.py but really i dont care that much tbh

"""Sysex patch file generation using interop with a shared C library"""
import os
import subprocess
import ctypes
import numpy as np
from numpy.ctypeslib import as_ctypes, as_array
from ctypes import c_uint64, c_double, c_char_p, byref, c_uint8

class PatchInterface():
    """
    Interface for interacting with patch files
    
    Functions:
        - Constructor with a path to a directory containing many DX7 sysex files,
        which are parsed upon initialization.
    
        - randpatch(): returns numpy arrays of 128 and 145 values that represent a
        (plausible) random patch.
    
        - save_patch(patch, filename, patchname=None): saves a 145-value numpy array
        as a sysex file, with the patch duplicated 32 times. If patchname
        is None a default name will be assigned.
    
    """
    def __init__(self, dirname: str, split: float = 0.0, lower_split: bool = False) -> None:
        self.NPARAMS = 145
        self.NALGOS = 32
        self.NSTATS = self.NPARAMS*self.NALGOS
        self.PATCH_NBYTES = 128

        currentdir = os.getcwd()
        dir_path = os.path.dirname(os.path.realpath(__file__)) 
        os.chdir(dir_path)
        subprocess.run(["make", "install", "-j"], check=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        c_lib = ctypes.CDLL("./libpatch.so")
        os.chdir(currentdir)

        self.means: ctypes.Array[c_double] = as_ctypes(
            np.zeros(self.NSTATS, dtype=np.double)
        )
        self.stds : ctypes.Array[c_double] = as_ctypes(
            np.zeros(self.NSTATS, dtype=np.double)
        )
        
        dirname_bytes = ctypes.create_string_buffer(dirname.encode("utf-8"))
        makestats_cfunc = c_lib.py_dir_to_stats
        c_split = ctypes.c_double(split)
        c_lower_split = ctypes.c_bool(lower_split)
        c_salt = ctypes.c_uint64(np.random.randint(2**64))
        makestats_cfunc(dirname_bytes, c_split, c_lower_split, c_salt,
                        self.means, self.stds)

        self.randpatch_cfunc: ctypes._NamedFuncPointer = c_lib.py_random_patch
        self.randpatch_cfunc.argtypes = [
            ctypes.c_int8,
            (self.NSTATS*c_double), (self.NSTATS*c_double), 
            (self.PATCH_NBYTES*c_uint8), (self.NPARAMS*c_uint8)
        ]

        self.savepatch_cfunc: ctypes._NamedFuncPointer = c_lib.py_save_patch
        self.savepatch_cfunc.argtypes = [
            (self.NPARAMS*c_uint8), c_char_p, c_char_p
        ]


    def randpatch(self, algo: int | None) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns a plausible patch for the DX7. Both the packed 128 byte and the unpacked 145 byte 
        representation are returned, respectively. Returns only patches with algorithm algo if 0 <= algo <= 31.
        Sets a random algorithm if algo is None, > 31, or < 0.
        """
        out_upatch = as_ctypes(np.zeros(self.NPARAMS, dtype=np.uint8))
        out_ppatch = as_ctypes(np.zeros(self.PATCH_NBYTES, dtype=np.uint8))
        if algo is None:
            algo = -1 # Generates random patch in the C function. C doesn't have option types :(
        self.randpatch_cfunc(algo, self.means, self.stds, out_ppatch, out_upatch)
        return as_array(out_ppatch), as_array(out_upatch)


    def save_patch(self, patch: np.ndarray, filename: str,
                   patchname: None | str = None) -> None:

        """
        Saves a patch to a sysex file. The saved patch will contain 32 duplicates of the same patch.
        Parameters:
            - patch: a numpy array of exactly 145 values representing the parameters in a DX7 patch.
            - filename: the file to save the patch to.
            - patchname: the name of the patch. If left as None, a default name will be assigned.
            
        """

        if len(patch) != self.NPARAMS:
            print(f"Error saving patch: patch needs to have 145 values, got {len(patch)} instead.")
            return

        c_patch = as_ctypes(patch)
        c_filename = ctypes.create_string_buffer(filename.encode("utf-8"))
        if patchname is not None:
            c_patchname = ctypes.create_string_buffer(filename.encode("utf-8"))
        else:
            c_patchname = None

        self.savepatch_cfunc(c_patch, c_filename, c_patchname)


pi1 = PatchInterface("../dataset", split=0.7, lower_split=False)
pi2 = PatchInterface("../dataset", split=0.3, lower_split=True)

