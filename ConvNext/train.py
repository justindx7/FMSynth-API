"""PatchGenerator training loop"""

import csv
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from dx7pytorch import DXDataset
from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio

from model import PatchGenerator, Audio2Spectrogram, KEEP_INDICES, N_OPERATORS

# Training constants

N_EPOCH = 100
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
RANDOM_SEED = 1234

OPERATOR_PARAM_ORDER = [
    "r1",
    "r2",
    "r3",
    "r4",
    "l1",
    "l2",
    "l3",
    "l4",
    "out",
    "crs",
    "fin",
    "tun",
]
N_PARAMS = len(OPERATOR_PARAM_ORDER)

# Setup torch accelerator device
device: torch.device = (
    torch.accelerator.current_accelerator()
    if torch.accelerator.is_available()
    else torch.device("cpu")
)
print("Using ", device)

# Utility function


def remove_unused(patch_vector):
    """Extract patch configurations that are predicted by the model"""
    return patch_vector.long()[:, KEEP_INDICES]


# Training functions


# TODO experiment with calculating the loss in different ways
def calc_mean_loss(pred, y, loss_fn):
    """Returns the mean loss of each prediction"""
    return torch.stack([loss_fn(p, y[:, i]) for i, p in enumerate(pred)]).mean()


def print_accuracies(acc_arr):
    """Prints the accuracy of each parameter"""
    for op in range(N_OPERATORS):
        vals = acc_arr[op * N_PARAMS : (op + 1) * N_PARAMS]
        parts = [f"{name} {v:.2f}" for name, v in zip(OPERATOR_PARAM_ORDER, vals)]
        print(f"Op{op + 1}: " + " | ".join(parts))
    print(f"Global: alg {acc_arr[-2]:.2f} | fb {acc_arr[-1]:.2f}")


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


def evaluate(model, converter, dataloader, loss_fn):
    """Evaluate the current model on the validation set"""
    model.eval()

    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros(len(KEEP_INDICES), device=device)
    total_samples = 0

    with torch.inference_mode():
        for data in dataloader:
            batch_size = data["audio"].size(0)  # get real batch size
            # input and output conversion to model input/ouput format
            x_batch = converter(data["audio"].to(device, non_blocking=True))
            y_batch = remove_unused(data["patch"].to(device, non_blocking=True))
            # predict
            preds = model(x_batch)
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
                x_batch = converter(data["audio"].to(device, non_blocking=True))

            # zero the parameter gradients
            optimizer.zero_grad(set_to_none=True)

            # forward pass and loss calculation with autocasting
            # with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            preds = model(x_batch)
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
            model, converter, val_dataloader, loss_fn
        )

        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), "best_model.pt")

        print(f"-----------------------EPOCH: {epoch}-----------------------")
        print(f"train loss: {train_loss}, train accuracy: {train_accuracy}")
        print(
            f"validation loss: {validation_loss}, validation accuracy: {validation_accuracy}"
        )
        print_accuracies(head_acc)
        print("-----------------------------------------------------------")
        with open(metrics_path, "a", newline="") as metrics_file:
            csv.writer(metrics_file).writerow(
                [epoch, train_loss, validation_loss, train_accuracy, validation_accuracy]
            )


# Main training loop setup


def main():

    # Load dataset
    dataset = DXDataset(
        SAMPLE_RATE,
        "./dataset/collection_dedupe.bin",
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

    # Create training and validation split
    n_train_examples = int(len(dataset) * 0.7)
    n_valid_examples = len(dataset) - n_train_examples
    train_data, validation_data = torch.utils.data.random_split(
        dataset,
        [n_train_examples, n_valid_examples],
        generator=torch.Generator().manual_seed(RANDOM_SEED),
    )
    print(
        f"dataset: {len(dataset)} items | train {len(train_data)} valid {len(validation_data)}"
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
