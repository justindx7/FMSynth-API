import pandas as pt
import matplotlib.pyplot as plt
import sys

def main():
    if len(sys.argv) < 2:
        raise SystemExit(f"Usage: python {sys.argv[0]} <csvfile>")

    csv_path = sys.argv[1]
    file = pt.read_csv(csv_path)
    fig, (loss_ax, accuracy_ax) = plt.subplots(2, 1, sharex=True)
    loss_ax.plot(file["epoch"], file["train_loss"], label="Train")
    loss_ax.plot(file["epoch"], file["validation_loss"], label="Validation")
    loss_ax.set_ylabel("Loss")
    loss_ax.legend()

    accuracy_ax.plot(file["epoch"], file["train_accuracy"], label="Train")
    accuracy_ax.plot(file["epoch"], file["validation_accuracy"], label="Validation")
    accuracy_ax.set_ylabel("Accuracy")
    accuracy_ax.set_xlabel("Epoch")
    accuracy_ax.legend()

    fig.tight_layout()
    #plt.show()

    plt.savefig("metrics.png")

if __name__ == "__main__":
    main()