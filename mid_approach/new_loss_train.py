"""PatchGenerator training loop"""

import numpy as np
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import PatchGenerator, Audio2Spectrogram, KEEP_INDICES
from generate_dataset import DX7Dataset
import math
import torch.nn.functional as F


# Training constants

N_EPOCH = 100
BATCH_SIZE = 32
N_WORKERS = BATCH_SIZE // 2  # amount of paralel processes
N_HEADS = len(KEEP_INDICES)  # one prediction head per predicted parameter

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
    return torch.stack([p.argmax(dim=1) for p in preds], dim=1)


def calc_baseline(dataset):
    patch_ids = np.unique(dataset.indices // dataset.samples_per_patch)
    labels = dataset.patches[patch_ids][:, KEEP_INDICES].astype(np.int64)
    return [np.bincount(labels[:, i]).max() / len(labels) for i in range(labels.shape[1])]


# Training functions


# TODO experiment with calculating the loss in different ways
OP_SIGMAS = [2.0] * 4 + [2.0] * 4 + [2.0, None, 2.0, 1.0]
HEAD_SIGMAS = OP_SIGMAS * 6 + [None, 0.7]

def head_loss(logits, y, sigma, mask=None):
    n = logits.shape[1]
    log_p = logits.log_softmax(dim=1)
    if sigma is None:
        loss = -log_p.gather(1, y[:, None]).squeeze(1)
    else:
        classes = torch.arange(n, device=logits.device)
        target = torch.exp(-0.5 * ((classes[None] - y[:, None]) / sigma) ** 2)
        target = target / target.sum(dim=1, keepdim=True)
        loss = -(target * log_p).sum(dim=1)
    loss = loss / math.log(n)
    if mask is None:
        return loss.mean()
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def calc_mean_loss(pred, y):
    losses = []
    for i, p in enumerate(pred):
        mask = None
        if i < 72 and i % 12 != 8:  # operator heads, except output level itself
            mask = (y[:, (i // 12) * 12 + 8] > 0).float()  # skip operators with output level 0
        losses.append(head_loss(p, y[:, i], HEAD_SIGMAS[i], mask))
    return torch.stack(losses).mean()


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
def evaluate(model, converter, dataloader):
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
        total_loss += calc_mean_loss(preds, y) * bs
        guess = predicted_classes(preds)
        hits += (guess == y).float().sum(dim=0)
        errs += (guess - y).abs().float().sum(dim=0)
        n += bs

    acc = hits / n
    return total_loss.item() / n, acc.mean().item(), acc.tolist(), (errs / n).tolist()


def train_loop(model, converter, train_dataloader, val_dataloader, optimizer, baseline):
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
            optimizer.zero_grad(set_to_none=True)
            x_batch = to_spectrogram(converter, data["audio"])
            y_batch = remove_unused(data["patch"].to(device, non_blocking=True))

            # forward pass and computing prediction error
            preds = predict(model, x_batch)
            loss = calc_mean_loss(preds, y_batch)

            # backpropagation
            loss.backward()
            optimizer.step()

            bs = len(y_batch)
            epoch_loss += loss.detach() * bs
            epoch_accuracy += (predicted_classes(preds) == y_batch).float().mean() * bs

        epoch_loss = epoch_loss.item()
        epoch_accuracy = epoch_accuracy.item()

        validation_loss, validation_accuracy, head_acc, mae = evaluate(
            model, converter, val_dataloader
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
    train_data = DX7Dataset("./dataset/rendered", split=0)
    validation_data = DX7Dataset("./dataset/rendered", split=1)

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

    # Start the training loop
    # TODO: add the scheduler like sound2synth
    train_loop(
        model, audio_to_spec, train_loader, validation_loader, optimizer,
        calc_baseline(validation_data),
    )


if __name__ == "__main__":
    main()


