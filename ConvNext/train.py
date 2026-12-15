"""PatchGenerator training loop"""

import torch
from torch.nn import CrossEntropyLoss
from torch.utils.data import DataLoader
from dx7pytorch import DXDataset
from dx7pytorch.filters import filter_operator_frequencies_are_ratio as all_ratio

from model import PatchGenerator, Audio2Spectrogram, KEEP_INDICES

# Training constants

N_EPOCH = 100
BATCH_SIZE = 8
N_WORKERS = BATCH_SIZE // 2  # amount of paralel processes

SAMPLE_RATE = 16000  # 16kHz
VALID_NOTES = (60,)
VALID_VELOCITIES = (100,)
NOTE_ON_LEN = SAMPLE_RATE
NOTE_OFF_LEN = SAMPLE_RATE
SUBSAMPLE_RATIO = 0.1
RANDOM_SEED = 1234

# Setup torch accelerator device
device = (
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

def calc_accuracy(pred, y):
    """Returns the mean and per head accuracy of each prediction"""
    n_heads = len(pred)
    results = []
    for i in range(n_heads):
        results.append(((pred[i].argmax(1)) == y[:, i]).float())
    return torch.stack(results).mean(), results

def evaluate(model, converter, dataloader, loss_fn):
    """Evaluate the current model on the validation set"""
    total_loss = 0.0
    total_accuracy = 0.0
    dataset_size = len(dataloader.dataset)
    head_correct = 0

    model.eval()
    with torch.no_grad():
        for data in dataloader:
            # input and output conversion to model input/ouput format
            x_batch = converter.forward(data["audio"].to(device))
            y_batch = remove_unused(data["patch"].to(device))
            # predict
            preds = model.forward(x_batch)
            # update total loss + accuracy
            loss = calc_mean_loss(preds, y_batch, loss_fn)
            total_loss += loss.item() * BATCH_SIZE
            mean_acc, per_head = calc_accuracy(preds, y_batch)
            total_accuracy += mean_acc.item() * BATCH_SIZE
            head_correct = head_correct + torch.stack([h.sum() for h in per_head])

        # final mean loss + accuracy
        average_loss = total_loss / dataset_size
        accuracy = total_accuracy / dataset_size
        head_acc = (head_correct / dataset_size).cpu().tolist()

        return average_loss, accuracy, head_acc


def train_loop(model, converter, train_dataloader, val_dataloader, optimizer, loss_fn):
    best_loss = float("inf")

    for epoch in range(N_EPOCH):
        epoch_loss = 0.0
        epoch_accuracy = 0.0
        dataset_size = len(train_dataloader.dataset)

        # train for an epoch
        model.train()
        for data in train_dataloader:
            # zero the parameter gradients
            optimizer.zero_grad()
            # convert input samples to spectrograms
            x_batch = converter.forward(data["audio"].to(device))
            # only evaluate patch configurations that are predicted by the model
            y_batch = remove_unused(data["patch"].to(device))

            # forward pass and computing prediction error
            preds = model.forward(x_batch)
            loss = calc_mean_loss(preds, y_batch, loss_fn)

            # backpropagation
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * BATCH_SIZE
            acc, _ = calc_accuracy(preds, y_batch)
            epoch_accuracy += acc.item() * BATCH_SIZE

        # evaluation of epoch
        validation_loss, validation_accuracy, head_acc = evaluate(
            model, converter, val_dataloader, loss_fn
        )
        if validation_loss < best_loss:
            best_loss = validation_loss
            torch.save(model.state_dict(), "best_model.pt")

        # print evaluation informaion
        print(f"-----------------------EPOCH: {epoch}------------------------------------")
        print("train loss: " + str(epoch_loss / dataset_size) + ", train accuracy: " + str(epoch_accuracy / dataset_size))
        print("validation loss: " + str(validation_loss) + ", validation accuracy:" + str(validation_accuracy))
        print_accuracies(head_acc)
        print("-----------------------------------------------------------")


# Main training loop setup


def main():

    # Load dataset
    dataset = DXDataset(
        SAMPLE_RATE,
        "./dataset/collection.bin",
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
        train_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=N_WORKERS
    )
    validation_loader = DataLoader(
        validation_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=N_WORKERS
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
