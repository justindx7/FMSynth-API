import subprocess
import ctypes
import torch
import os


"""
Take a [torch.Tensor, a list of floats, or a list of ints] and a patch name and combine them into a dx7 sysex file
Write the sysex file to outfile
"""
def tensor_to_bulk_patches(patch: (list[float] | list[int] | torch.Tensor), patchname: str, outfile: str) -> None:
    if not os.path.isfile("./libpatch.so"):
        subprocess.run("make")

    # Convert patch to a list of ints
    if type(patch) is torch.Tensor:
        patch = [int(i) for i in patch.tolist()]
    if type(patch) == list[float]:
        patch = [int(i) for i in patch]

    patch_len = len(patch)
    if patch_len != 145:
        print("Invalid input to tensor_bulk_patches, patch must be exactly 145 parameters")
        return

    # Load the C function
    c_library = ctypes.CDLL("./libpatch.so") # This needs a ./ for some reason
    # Convert the list of ints, patch name, and file name into a type that can be passed to C
    c_patch = (ctypes.c_uint8*patch_len)(*patch)
    # c_pame = ctypes.create_string_buffer(patchname.encode("utf-8"), size=11)
    c_name = ctypes.create_string_buffer(patchname.encode("utf-8"), size=11)
    c_outfile = ctypes.create_string_buffer(outfile.encode("utf-8"), size=len(outfile))

    # Call the C function, where all the actual work happens
    c_library.tensor_to_bulk_patches(c_patch, c_name, c_outfile)

