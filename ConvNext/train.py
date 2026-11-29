from model import N_OPERATORS, Model
import torch
import torch.nn as nn
from dx7pytorch import DXDataset
from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio
from torch.utils.data import DataLoader, random_split, TensorDataset
import numpy as np
import torchaudio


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


# TODO make this better
class Spectrogram(nn.Module):
    def __init__(self, n_fft=800, hop=200):
        super().__init__()
        self.spec = torchaudio.transforms.Spectrogram(n_fft=800, hop_length=hop)
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=None)

    def forward(self, audio):
        return (self.db(self.spec(audio)) + 40.0) / 40.0

# TODO experiment with calculating the loss in diffrent ways
def calculate_loss(pred, y):
    loss_fn = nn.CrossEntropyLoss()
    results = []
    n_heads = len(pred)

    for i in range(n_heads):
        results.append(loss_fn(pred[i], y[:, i]))
    return torch.stack(results).mean(), results


def calculate_accuracy(pred, y):
    n_heads = len(pred)
    results = []
    for i in range(n_heads):
        results.append(((pred[i].argmax(1)) == y[:, i]).float())
    return torch.stack(results).mean(), results


def evaluate(model, converter, dataloader):
    model.eval()
    total_loss = 0.0
    total_accuracy = 0.0
    dataset_size = len(dataloader.dataset)

    with torch.no_grad():
        for data in dataloader:
            x_batch = converter.forward(data['audio'].to(device))
            y_batch = remove_unused(data['patch'].to(device))

            preds = model.forward(x_batch)
            loss, _ = calculate_loss(preds, y_batch)
            
            total_loss += loss.item() * y_batch.size(0)
            acc, _ = calculate_accuracy(preds, y_batch)
            total_accuracy += acc.item() * y_batch.size(0)

        average_loss = total_loss / dataset_size
        accuracy = total_accuracy / dataset_size

        return average_loss, accuracy



def train_loop(model, converter, train_dataloader, test_dataloader, optimizer):
    best_loss = float("inf")
    for epoch in range(N_EPOCH):
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        dataset_size = len(train_dataloader.dataset)
        model.train()
        for i, data in enumerate(train_dataloader):
            # zero the parameter gradients
            optimizer.zero_grad()
            x_batch = converter.forward(data['audio'].to(device))
            y_batch = remove_unused(data['patch'].to(device))

            # forward pass and computing prediction error
            preds = model.forward(x_batch)
            loss, _ = calculate_loss(preds, y_batch)

            # backpropagation
            loss.backward()
            optimizer.step()
            
            b_size = y_batch.size(0)
            epoch_loss += loss.item() * b_size  
            acc, _ = calculate_accuracy(preds, y_batch)
            epoch_accuracy += acc.item() * b_size
        

        # evaluation of test set
        validation_loss, validation_accuracy = evaluate(model,converter, test_dataloader)
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), "best_model.pt")

        print("Epoch: " + str(epoch) + ", " + "train loss: " + str(epoch_loss) + ", train accuracy: " + str(epoch_accuracy / dataset_size))
        print("validation loss: " + str(validation_loss) + ", validation accuracy:" + str(validation_accuracy))
        print("-----------------------------------------------------------")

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

def remove_unused(patch_vector):
    return patch_vector.long()[:, KEEP_INDICES]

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
    
    audio_to_spec = Spectrogram().to(device)
    model = Model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-4, lr=2e-4)
    # add the schedular like sound2synth
    train_loop(model,audio_to_spec, train_loader, validation_loader, optimizer)

if __name__ == "__main__":
    main()
