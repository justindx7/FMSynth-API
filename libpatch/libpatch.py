# TODO:
# - Generate audio on the fly
# - Add comments to this file
# - Come up with more default patch names

"""Sysex patch file generation using interop with a shared C library"""
import
import os
import subprocess
import ctypes
import numpy as np
from numpy.ctypeslib import as_ctypes, as_array
from ctypes import c_uint64, c_double, c_char_p, byref, c_uint8

"""
Interface for interacting with patch files

Functions:
    - Constructor with the name of a directory containing many DX7 sysex files,
      which are parsed upon initialization.

    - randpatch(): which returns a numpy array of 145 values that represent a
      (plausible) random patch.

    - save_patch(patch, filename, patchname=None): save a 145-value numpy array
      as a sysex file "filename" with the patch duplicated 32 times. If patchname
      is None a default name will be assigned.

"""
class PatchInterface():
    def __init__(self, dirname: str) -> None:
        self.NPARAMS = 145
        self.NALGOS = 32
        self.NSTATS = self.NPARAMS*self.NALGOS

        subprocess.run(["make", "install", "-j"], check=True,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        c_lib = ctypes.CDLL("./libpatch.so")

        self.means: ctypes.Array[c_double] = as_ctypes(
            np.zeros(self.NSTATS, dtype=np.double)
        )
        self.stds : ctypes.Array[c_double] = as_ctypes(
            np.zeros(self.NSTATS, dtype=np.double)
        )

        dirname_bytes = ctypes.create_string_buffer(dirname.encode("utf-8"))
        makestats_cfunc = c_lib.py_dir_to_stats
        makestats_cfunc(dirname_bytes, self.means, self.stds)

        self.randpatch_cfunc: ctypes._NamedFuncPointer = c_lib.py_random_patch
        self.randpatch_cfunc.argtypes = [
            (self.NSTATS*c_double), (self.NSTATS*c_double), (self.NPARAMS*c_uint8)
        ]

        self.savepatch_cfunc: ctypes._NamedFuncPointer = c_lib.py_save_patch
        self.savepatch_cfunc.argtypes = [
            (self.NPARAMS*c_uint8), c_char_p, c_char_p
        ]


    def randpatch(self) -> np.ndarray:
        out_patch = as_ctypes(np.zeros(self.NPARAMS, dtype=np.uint8))
        self.randpatch_cfunc(self.means, self.stds, out_patch)
        return as_array(out_patch)


    def save_patch(self, patch: np.ndarray, filename: str,
                   patchname: None | str = None):
        c_patch = as_ctypes(patch)
        c_filename = ctypes.create_string_buffer(filename.encode("utf-8"))
        if patchname is not None:
            c_patchname = ctypes.create_string_buffer(filename.encode("utf-8"))
        else:
            c_patchname = None

        self.savepatch_cfunc(c_patch, c_filename, c_patchname)


generator = PatchInterface("sysexes")
patch = generator.randpatch()
print(patch)
generator.save_patch(patch, "test.sysex")