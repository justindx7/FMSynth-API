from model import Model
import torch
import torch.nn as nn
from dx7pytorch import DXDataset
from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio
from torch.utils.data import DataLoader, random_split, TensorDataset
import numpy as np

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu" 

N_EPOCH = 100
# amount of paralel processes
N_WORKERS = 4

FS = 16000
VALID_NOTES = (60,)
VALID_VELOCITIES = (100,)
NOTE_ON_LEN = FS
NOTE_OFF_LEN = FS
SUBSAMPLE_RATIO = 0.1
RANDOM_SEED = 1234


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

train_data, validation_data, test_data = torch.utils.data.random_split(dataset,[n_train_examples, n_valid_examples, n_test_examples])

print(f"dataset: {len(dataset)} items | train {len(train_data)} valid {len(validation_data)} test {len(test_data)}")


batch_size = 64
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=N_WORKERS)
validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=True, num_workers=N_WORKERS)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=True, num_workers=N_WORKERS)

# TODO implement evaluate function
def evaluate(model, dataloader, loss_fn, device):
    pass

def train_loop(model, train_dataloader, test_dataloader, loss_fn, optimizer):
    n_epoch = 100
    for epoch in range(n_epoch):
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        dataset_size = len(train_dataloader)
        model.train()
        for i, data in enumerate(train_dataloader):
            # zero the parameter gradients
            optimizer.zero_grad()

            x_batch, y_batch = data

            # forward pass and computing prediction error
            pred = model.forward(x_batch)
            loss = loss_fn(pred, y_batch)

            # backpropagation
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            epoch_accuracy += (pred.argmax(1) == y_batch).type(torch.float).sum().item()

        # evaluation of test set
        validation_loss, validation_accuracy = evaluate(model, test_dataloader, loss_fn, device)
        print("Epoch: " + str(epoch) + ", " + "train loss: " + str(epoch_loss) + ", train accuracy: " + str(epoch_accuracy / dataset_size))
        print("validation loss: " + str(validation_loss) + ", validation accuracy:" + str(validation_accuracy))
        print("-----------------------------------------------------------")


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
        ]

def calc_indicies_to_keep():
    operator_size = 21
    num_operators = 6
    keep_indices = []
    for op in range(num_operators):
        start = op * operator_size 
        keep_indices.extend(range(start, start+8))
        keep_indices.append(start + 16)
        keep_indices.extend(range(start + 18, start + 21))
    keep_indices.extend(range(134, 136))
    return keep_indices

KEEP_INDICES = calc_indicies_to_keep()

OPERATOR_PARAM_ORDER = [
    "eg_rate_1",
    "eg_rate_2",
    "eg_rate_3",
    "eg_rate_4",
    "eg_lvl_1",
    "eg_lvl_2",
    "eg_lvl_3",
    "eg_lvl_4",
    "output_level",
    "coarse",
    "fine",
    "tune",
    "algorithm",
    "feedback",
]

def remove_unused(patch_vector):
    return np.take(patch_vector, KEEP_INDICES)

    
if __name__ == "__main__":
    maxes = remove_unused(maxes)
    print(maxes)
    model.forward()

    i = 0
    for instance in train_loader:
        if i == 1: break
        
        audio = instance['audio'][0]
        patch = instance['patch'][0]
        model = Model(audio)

        maxes = torch.FloatTensor(maxes)
        print(maxes - patch)
        print(patch)
        i += 1
