import ctypes
import torch

def tensor_to_bulk_patches(patch: (list[float] | list[int] | torch.Tensor), patchname: str, outfile: str) -> None:
    if type(patch) is torch.Tensor:
        patch = [int(i) for i in patch.tolist()]
    if type(patch) == list[float]:
        patch = [int(i) for i in patch]

    c_library = ctypes.CDLL("./libpatch.so")
    patch_len = len(patch)
    c_array = (ctypes.c_uint8*patch_len)(*patch)

    c_name = ctypes.create_string_buffer(patchname.encode("utf-8"), size=11)
    c_outfile = ctypes.create_string_buffer(outfile.encode("utf-8"), size=len(outfile))

    c_library.tensor_to_bulk_patches(c_array, patch_len, c_name, c_outfile)

