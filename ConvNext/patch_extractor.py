from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio
from dx7pytorch import DXDataset
import torch
from torch.utils.data import DataLoader
from makepatch import tensor_to_bulk_patches

FS = 16000
# amount of paralel processes
N_WORKERS = 4
VALID_NOTES = (60,)
VALID_VELOCITIES = (100,)
NOTE_ON_LEN = FS
NOTE_OFF_LEN = FS
SUBSAMPLE_RATIO = 0.01
RANDOM_SEED = 1234


def main():
    dataset = DXDataset(
        FS,
        "./dataset/collection.bin",
        valid_notes=VALID_NOTES,
        valid_velocities=VALID_VELOCITIES,
        note_on_len=NOTE_ON_LEN,
        note_off_len=NOTE_OFF_LEN,
        subsample_ratio = SUBSAMPLE_RATIO,
        # only patches that use only the ratio setting
        filter_function=all_ratio,
        # only single notes are produced
        mode_probabilities=[1.0,0.0,0.0]
    )


    n_train_examples = int(len(dataset) * 0.7)
    n_valid_examples = int(len(dataset) * 0.2)
    n_test_examples = len(dataset) - n_train_examples - n_valid_examples
    train_data, validation_data, test_data = torch.utils.data.random_split(
        dataset,
        [n_train_examples, n_valid_examples, n_test_examples],
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )
    print(f"dataset: {len(dataset)} items | train {len(train_data)} valid {len(validation_data)} test {len(test_data)}")

    batch_size = 8
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=N_WORKERS)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=True, num_workers=N_WORKERS)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=True, num_workers=N_WORKERS)


    maxes =  [
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, # osc6
            3, 3, 7, 3, 7, 99, 1, 31, 99, 14,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, # osc5
            3, 3, 7, 3, 7, 99, 1, 31, 99, 14,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, # osc4
            3, 3, 7, 3, 7, 99, 1, 31, 99, 14,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, # osc3
            3, 3, 7, 3, 7, 99, 1, 31, 99, 14,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, # osc2
            3, 3, 7, 3, 7, 99, 1, 31, 99, 14,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, # osc1
            3, 3, 7, 3, 7, 99, 1, 31, 99, 14,
            99, 99, 99, 99, 99, 99, 99, 99, # pitch eg rate & level
            31, 7, 1, 99, 99, 99, 99, 1, 5, 7, 48, # algorithm etc
            126, 126, 126, 126, 126, 126, 126, 126, 126, 126, # name
            # 127 # operator on/off EDIT: the operator on/off is not stored in the sysex file
    ]

    for i, data in enumerate(train_loader):
        if i > 0: break
        print(data['patch'][0])
        print(data['name'][0])
        print(len(data['patch'][0]))
        print(len(maxes))



if __name__ == "__main__":
    main()
