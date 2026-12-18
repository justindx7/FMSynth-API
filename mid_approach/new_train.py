"""PatchGenerator training loop"""

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import PatchGenerator, Audio2Spectrogram, KEEP_INDICES
from numpy.random import randint
from numpy import uint64
from dx7dataset import RandDX7Dataset
# Training constants

# Training constants
N_PATCHES = 100
N_EPOCH = 100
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
RANDOM_SEED=randint(2**64-1, dtype=uint64)
# N_EPOCH = 100
# BATCH_SIZE = 32
# N_WORKERS = BATCH_SIZE // 2  # amount of paralel processes
# N_HEADS = len(KEEP_INDICES)  # one prediction head per predicted parameter

# Setup torch accelerator device
device = (
    torch.accelerator.current_accelerator()
    if torch.accelerator.is_available()
    else torch.device("cpu")
)

# bfloat16 roughly halves the time of the convnext forward/backward on recent NVIDIA GPUs.
# It needs no GradScaler. The loss itself is still computed in float32.
USE_AMP = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True  # the input size never changes
    torch.set_float32_matmul_precision("high")  # TF32 for any remaining float32 matmuls

# Utility functions


def remove_unused(patch_vector):
    """Extract patch configurations that are predicted by the model"""
    return patch_vector.long()[:, KEEP_INDICES]


def to_spectrogram(converter, audio):
    x = converter(audio.to(device, non_blocking=True))
    return x.contiguous(memory_format=torch.channels_last)


def predict(model, x):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=USE_AMP):
        preds = model(x)
    return [p.float() for p in preds]


def predicted_classes(preds):
    """(batch, n_heads) tensor with the argmax of every head"""
    return torch.stack([p.argmax(dim=1) for p in preds], dim=1)


def calc_baseline(dataset):
    patch_ids = np.unique(dataset.indices // dataset.samples_per_patch)
    labels = dataset.patches[patch_ids][:, KEEP_INDICES].astype(np.int64)
    return [np.bincount(labels[:, i]).max() / len(labels) for i in range(labels.shape[1])]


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
    print(f"Global: alg {acc_arr[-2]:.2f} | fb {acc_arr[-1]:.2f}")


@torch.no_grad()
def evaluate(model, converter, dataloader, loss_fn):
    model.eval()
    # everything is accumulated on the device, so the CPU never waits inside the loop
    total_loss = torch.zeros((), device=device)
    hits = torch.zeros(N_HEADS, device=device)
    errs = torch.zeros(N_HEADS, device=device)
    n = 0
    for data in dataloader:
        x = to_spectrogram(converter, data["audio"])
        y = remove_unused(data["patch"].to(device, non_blocking=True))
        preds = predict(model, x)
        bs = len(y)
        total_loss += calc_mean_loss(preds, y, loss_fn) * bs
        guess = predicted_classes(preds)
        hits += (guess == y).float().sum(dim=0)
        errs += (guess - y).abs().float().sum(dim=0)
        n += bs

    acc = hits / n
    return total_loss.item() / n, acc.mean().item(), acc.tolist(), (errs / n).tolist()


def train_loop(model, converter, train_dataloader, val_dataloader, optimizer, loss_fn, baseline):
    best_val_loss = float("inf")
    best_val_accuracy = 0
    epochs_without_improvement = 0
    patience = 10

    for epoch in range(N_EPOCH):
        epoch_loss = torch.zeros((), device=device)
        epoch_accuracy = torch.zeros((), device=device)
        dataset_size = len(train_dataloader.dataset)

        # train for an epoch
        model.train()
        for data in tqdm(train_dataloader, desc=f"Epoch {epoch + 1}/{N_EPOCH}"):
            # zero the parameter gradients
            optimizer.zero_grad(set_to_none=True)
            # convert input samples to spectrograms
            x_batch = to_spectrogram(converter, data["audio"])
            # only evaluate patch configurations that are predicted by the model
            y_batch = remove_unused(data["patch"].to(device, non_blocking=True))

            # forward pass and computing prediction error
            preds = predict(model, x_batch)
            loss = calc_mean_loss(preds, y_batch, loss_fn)

            # backpropagation
            loss.backward()
            optimizer.step()

            # statistics stay on the device, no .item() inside the loop
            bs = len(y_batch)
            epoch_loss += loss.detach() * bs
            epoch_accuracy += (predicted_classes(preds) == y_batch).float().mean() * bs

        # one sync per epoch
        epoch_loss = epoch_loss.item()
        epoch_accuracy = epoch_accuracy.item()

        # evaluation of epoch
        validation_loss, validation_accuracy, head_acc, mae = evaluate(
            model, converter, val_dataloader, loss_fn
        )

        if validation_loss < best_val_loss:
            best_val_loss = validation_loss
            torch.save(model.state_dict(), "best_loss.pt")

        if validation_accuracy > best_val_accuracy:
            epochs_without_improvement = 0
            best_val_accuracy = validation_accuracy 
            torch.save(model.state_dict(), "best_accuracy.pt")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("Early stopping: validation accuracy hasn't improved for 10 epochs.")
            break


        # print evaluation informaion
        print(f"-----------------------EPOCH: {epoch}------------------------------------")
        print("train loss: " + str(epoch_loss / dataset_size) + ", train accuracy: " + str(epoch_accuracy / dataset_size))
        print("validation loss: " + str(validation_loss) + ", validation accuracy:" + str(validation_accuracy))
        print("accuracies: ")
        print_accuracies(head_acc)
        print("baseline: ")
        print_accuracies(baseline)
        print("Mean Absolute Error: ")
        print_accuracies(mae)
        print("-----------------------------------------------------------")


# Main training loop setup


def main():
    # train_data = DX7Dataset("./dataset/rendered", split=0)
    # validation_data = DX7Dataset("./dataset/rendered", split=1)
    train_data = RandDX7Dataset(
        int(N_PATCHES * SPLIT),
        SAMPLE_RATE,
        "../new_approach/dataset",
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
        "../new_approach/dataset",
        VALID_NOTES[0],
        VALID_VELOCITIES[0],
        NOTE_ON_LEN,
        NOTE_OFF_LEN,
        dx7_algorithm=ALGORITHM,
        split=1-SPLIT,
        is_trainset=False,
        seed=RANDOM_SEED
    )
    print(f"dataset: {len(train_data) + len(validation_data)} items | train {len(train_data)} valid {len(validation_data)}")

    # Create training and validation data loaders
    loader_args = dict(
        batch_size=BATCH_SIZE,
        num_workers=N_WORKERS,
        pin_memory=device.type == "cuda",
        persistent_workers=N_WORKERS > 0,  # do not restart the workers every epoch
        prefetch_factor=4 if N_WORKERS > 0 else None,
    )
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    validation_loader = DataLoader(validation_data, shuffle=False, **loader_args)

    # Train the model with AdamW and CrossEntropyLoss
    audio_to_spec = Audio2Spectrogram().to(device)
    model = PatchGenerator().to(device).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=1e-4, lr=2e-4)
    loss_function = CrossEntropyLoss()

    # Start the training loop
    # TODO: add the scheduler like sound2synth
    train_loop(
        model, audio_to_spec, train_loader, validation_loader, optimizer, loss_function,
        calc_baseline(validation_data),
    )


if __name__ == "__main__":
    main()

