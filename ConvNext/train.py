from model import Model
import torch
import torch.nn as nn
from dx7pytorch import DXDataset

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu" 

N_EPOCH = 100
FS = 48000
VALID_NOTES = (48,50)
VALID_VELOCITIES = (100)
NOTE_ON_LEN = FS
NOTE_OFF_LEN = FS
SUBSAMPLE_RATIO = 1.0
RANDOM_SEED = 1234

dataset = DXDataset(
    FS,
    "./dataset/collection.bin",
    valid_notes=VALID_NOTES,
    valid_velocities=VALID_VELOCITIES,
    note_on_len=NOTE_ON_LEN,
    note_off_len=NOTE_OFF_LEN,
    subsample_ratio = SUBSAMPLE_RATIO,
    filter_function='all_ratio'
)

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
