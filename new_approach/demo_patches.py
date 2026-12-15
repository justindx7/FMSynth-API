from libpatch import PatchInterface
from dx7pytorch import DXSynth

FS = 16000
MIDI_NOTE = 60
VELOCITY = 100
NOTE_ON_LEN = FS
NOTE_OFF_LEN = FS

def get_data_pair(patch_interface: PatchInterface, synth: DXSynth):
    packed_patch, unpacked_patch = patch_interface.randpatch()
    note_audio = synth.synthesize(packed_patch, MIDI_NOTE, VELOCITY, NOTE_ON_LEN, NOTE_OFF_LEN)
    return unpacked_patch, note_audio

# Make an instance of the DX7 emulator provided by dx7pytorch
synth = DXSynth(FS)

# Point the patch interface to a folder containing many .sys, .SYX, etc. files
# Sysex files are automatically processed
patch_interface = PatchInterface("dataset")

# Generate a random patch based on the loaded sysex files
patch, audio = get_data_pair(patch_interface, synth)

# Save the patch to a sysex file containing 32 duplicates of the patch
patch_interface.save_patch(patch, "demo.syx")