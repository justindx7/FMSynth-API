from libpatch import PatchInterface

# Point the patch interface to a folder containing many .sys, .SYX, etc. files
# Sysex files are automatically processed
generator = PatchInterface("dataset")

# Generate a random patch based on the loaded sysex files
patch = generator.randpatch()
print(patch)

# Save the patch to a sysex file containing 32 duplicates of the patch
generator.save_patch(patch, "demo.syx")