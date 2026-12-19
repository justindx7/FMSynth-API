"""PatchGenerator training loop"""

import csv
import torch
from torch.nn import CrossEntropyLoss
# from loss_functions import CDWCrossEntropy
from torch.utils.data import DataLoader
from dx7pytorch import DXDataset
from dx7dataset import RandDX7Dataset
from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio
import numpy as np
from model import Audio2Spectrogram, PatchGenerator, KEEP_INDICES, N_OPERATORS
from time import time
# Training constants

N_PATCHES = 100
N_EPOCH = 1000
SPLIT = 0.7
# NOTE: we use an algo from 0 to 31. On the DX7 UI it's
# written 1-32, but in patches it's stored as 0-31
ALGORITHM = 7 
# N_WORKERS = 4 # default for low vram hardware
N_WORKERS = 8 # default for das6 
# BATCH_SIZE = N_WORKERS * 2 # use for low vram hardware
BATCH_SIZE = 64 # default for das6 

SAMPLE_RATE = 16000  # 16kHz
VALID_NOTES = (60,)
VALID_VELOCITIES = (100,)
NOTE_ON_LEN = SAMPLE_RATE
NOTE_OFF_LEN = SAMPLE_RATE
SUBSAMPLE_RATIO = 0.1
RANDOM_SEED = np.random.randint(2**64-1, dtype=np.uint64)

# Setup torch accelerator device
# Put a bit weirdly in an if statement because otherwise it makes my IDE/language server freak out
device: torch.device = torch.device("cpu")
if torch.accelerator.is_available():
    acc = torch.accelerator.current_accelerator()
    if acc is not None:
        device = acc
print("Using device", device)

USE_AMP = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True  # the input size never changes
    torch.set_float32_matmul_precision("high")  # TF32 for any remaining float32 matmuls



# Utility function
def remove_unused(patch_vector):
    """Extract patch configurations that are predicted by the model"""
    return patch_vector.long()[:, KEEP_INDICES]

def predict(model, x):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
        preds = model(x)
    return [p.float() for p in preds]

# Training functions


# TODO experiment with calculating the loss in different ways
def calc_mean_loss(pred, y, loss_fn):
    """Returns the mean loss of each prediction"""
    return torch.stack([loss_fn(p, y[:, i]) for i, p in enumerate(pred)]).mean()

def print_accuracies(acc_arr):
    """Prints the accuracy of each parameter"""
    OPERATOR_PARAM_ORDER = [
        "r1", "r2", "r3", "r4",
        "l1", "l2", "l3", "l4",
        "out", "crs", "fin", "tun",
    ]
    n = len(OPERATOR_PARAM_ORDER)
    for op in range(6):
        vals = acc_arr[op * n:(op + 1) * n]
        parts = [f"{name} {v:.2f}" for name, v in zip(OPERATOR_PARAM_ORDER, vals)]
        print(f"Op{op + 1}: " + " | ".join(parts))
    print(f"Global: fb {acc_arr[-1]:.2f}")

def calc_accuracy_mean(pred, y):
    """Returns the mean of each prediction"""
    return (
        torch.stack([(p.argmax(dim=1) == y[:, i]) for i, p in enumerate(pred)])
        .float()
        .mean()
    )


def calc_accuracy_sum(pred, y):
    """Returns the per head accuracy of each prediction"""
    return torch.stack([(p.argmax(dim=1) == y[:, i]) for i, p in enumerate(pred)]).sum(
        dim=1
    )


@torch.no_grad()
def evaluate(model, dataloader, loss_fn):
    """Evaluate the current model on the validation set"""
    model.eval()

    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros(len(KEEP_INDICES), device=device)
    total_samples = 0

    with torch.inference_mode():
        for data in dataloader:
            batch_size = data["audio"].size(0)  # get real batch size
            # input and output conversion to model input/ouput format
            x_batch = data["audio"].to(device, non_blocking=True)
            y_batch = remove_unused(data["patch"].to(device, non_blocking=True))
            # predict
            preds = predict(model, x_batch)
            # get loss and accuracy
            loss = calc_mean_loss(preds, y_batch, loss_fn)
            head_correct = calc_accuracy_sum(preds, y_batch)
            # update total loss and accuracy
            total_loss += loss.detach() * batch_size
            total_correct += head_correct
            total_samples += batch_size

    # final mean loss + accuracy
    average_loss = (total_loss / total_samples).item()
    head_acc = (total_correct / total_samples).cpu().tolist()
    accuracy = sum(head_acc) / len(head_acc)

    return average_loss, accuracy, head_acc


def train_loop(model, converter, train_dataloader, val_dataloader, optimizer, loss_fn):
    best_loss = float("inf")
    metrics_path = "training_metrics.csv"
    with open(metrics_path, "w", newline="") as metrics_file:
        csv.writer(metrics_file).writerow(
            ["epoch", "train_loss", "validation_loss", "train_accuracy", "validation_accuracy"]
        )

    starttime = time()
    prevtime = time()
    for epoch in range(N_EPOCH):
        model.train()

        epoch_loss = torch.zeros((), device=device)
        epoch_accuracy = torch.zeros((), device=device)
        total_samples = 0

        # train for an epoch
        for data in train_dataloader:
            batch_size = data["audio"].size(0)  # get real batch size

            # input and output conversion to model input/ouput format
            y_batch = remove_unused(data["patch"].to(device, non_blocking=True))
            with torch.no_grad():  # Spectrogram conversion does not need gradients
                x_batch = Audio2Spectrogram().to(device)(data["audio"].to(device, non_blocking=True))

            # zero the parameter gradients
            optimizer.zero_grad(set_to_none=True)
            
            # forward pass and loss calculation with autocasting
            preds = predict(model, x_batch)
            
            loss = calc_mean_loss(preds, y_batch, loss_fn)

            # backpropagation
            loss.backward()
            optimizer.step()

            # accuracy calculation
            acc = calc_accuracy_mean(preds, y_batch)
            # accumulated epoch loss and accuracy update
            epoch_loss += loss.detach() * batch_size
            epoch_accuracy += acc.detach() * batch_size
            total_samples += batch_size

        # evaluation of epoch
        train_loss = (epoch_loss / total_samples).item()
        train_accuracy = (epoch_accuracy / total_samples).item()

        validation_loss, validation_accuracy, head_acc = evaluate(
            model, val_dataloader, loss_fn
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), "best_model.pt")

        print(f"-----------------------EPOCH: {epoch}-----------------------")
        print(f"train loss:    {train_loss},      train accuracy:      {train_accuracy}")
        print(
            f"validation loss: {validation_loss}, validation accuracy: {validation_accuracy}"
        )
        print_accuracies(head_acc)
        print(f"{time()-prevtime}s for this epoch. Rolling average {(time()-starttime)/(epoch+1)}s.")
        print("-----------------------------------------------------------")
        with open(metrics_path, "a", newline="") as metrics_file:
            csv.writer(metrics_file).writerow(
                [epoch, train_loss, validation_loss, train_accuracy, validation_accuracy]
            )


# Main training loop setup
def main():

    # Load dataset
   
    if True:
        train_data = RandDX7Dataset(
            int(N_PATCHES * SPLIT),
            SAMPLE_RATE,
            "dataset",
            VALID_NOTES[0],
            VALID_VELOCITIES[0],
            NOTE_ON_LEN,
            NOTE_OFF_LEN,
            dx7_algorithm=ALGORITHM,
            split=SPLIT,
            is_trainset=True,
            seed=RANDOM_SEED
        )
        validation_data = RandDX7Dataset(
            int(N_PATCHES * (1-SPLIT)),
            SAMPLE_RATE,
            "dataset",
            VALID_NOTES[0],
            VALID_VELOCITIES[0],
            NOTE_ON_LEN,
            NOTE_OFF_LEN,
            dx7_algorithm=ALGORITHM,
            split=1-SPLIT,
            is_trainset=False,
            seed=RANDOM_SEED
        )
    else:
    
        # Create training and validation split
        dataset = DXDataset(
            SAMPLE_RATE,
            "../ConvNext/dataset/collection.bin",
            valid_notes=VALID_NOTES,
            valid_velocities=VALID_VELOCITIES,
            note_on_len=NOTE_ON_LEN,
            note_off_len=NOTE_OFF_LEN,
            subsample_ratio=SUBSAMPLE_RATIO,
            # only patches that use only the ratio setting
            filter_function=all_ratio,
            # only single notes are produced
            mode_probabilities=[1.0, 0.0, 0.0],
        )
        n_train_examples = int(len(dataset) * 0.7)
        n_valid_examples = len(dataset) - n_train_examples
        train_data, validation_data = torch.utils.data.random_split(
            dataset,
            [n_train_examples, n_valid_examples],
            generator=torch.Generator().manual_seed(RANDOM_SEED),
        )
    print(
        f"dataset: {len(train_data+validation_data)} items | train {len(train_data)} valid {len(validation_data)}"
    )

    # Create training and validation data loaders
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=N_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(N_WORKERS > 0),
        prefetch_factor=2 if N_WORKERS > 0 else None,
    )

    validation_loader = DataLoader(
        validation_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=N_WORKERS,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(N_WORKERS > 0),
        prefetch_factor=2 if N_WORKERS > 0 else None,
    )

    # Train the model with AdamW and CrossEntropyLoss
    
    audio_to_spec = Audio2Spectrogram().to(device)
    model = PatchGenerator().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-4, lr=2e-4)
    loss_function = CrossEntropyLoss()

    # Start the training loop
    # TODO: add the scheduler like sound2synth
    train_loop(
        model, audio_to_spec, train_loader, validation_loader, optimizer, loss_function
    )


if __name__ == "__main__":
    main()

