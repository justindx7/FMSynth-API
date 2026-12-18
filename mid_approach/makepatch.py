"""Sysex patch file generation using interop with a shared C library"""
import os
import subprocess
import ctypes

from torch import Tensor

def tensor_to_bulk_patches(
    patch: list[float] | list[int] | Tensor, patchname: str, outfile: str
) -> None:
    """
    Take a [torch.Tensor, a list of floats, or a list of ints] and a `patchname`,
    combine them into a dx7 sysex file,
    and write the sysex file to `outfile`
    """
    if not os.path.isfile("./libpatch.so"):
        subprocess.run("make", check=True)

    # Convert patch to a list of ints
    if isinstance(patch, Tensor):
        patch = [int(i) for i in patch.tolist()]
    if isinstance(patch, list):
        patch = [int(i) for i in patch]

    patch_len = len(patch)
    if patch_len != 145:
        print(
            "Invalid input to tensor_bulk_patches, patch must be exactly 145 parameters"
        )
        return

    # Load the C function
    c_library = ctypes.CDLL("./libpatch.so")  # This needs a ./ for some reason
    # Convert the list of ints, patch name, and file name into a type that can be passed to C
    c_patch = (ctypes.c_uint8 * patch_len)(*patch)
    # c_pame = ctypes.create_string_buffer(patchname.encode("utf-8"), size=11)
    c_name = ctypes.create_string_buffer(patchname.encode("utf-8"), size=11)

    outfile_bytes = outfile.encode("utf-8")
    c_outfile = ctypes.create_string_buffer(outfile_bytes, size=len(outfile_bytes) + 1)

    # Call the C function, where all the actual work happens
    c_library.tensor_to_bulk_patches(c_patch, c_name, c_outfile)
