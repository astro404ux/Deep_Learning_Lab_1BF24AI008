"""Train and evaluate the NumPy spoken-digit RNN."""
import argparse
import csv
import json
import os
import time

# These small matrix multiplications are faster without BLAS thread overhead.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np

from gradient_check import save_check
from prepare_mfcc import COEFFICIENTS, HOP, PREPARED, RATE, ROOT
from rnn_numpy import Adam, RNN


def run_epoch(model, data, indices, batch_size, optimizer=None):
    loss_sum, correct = 0.0, 0
    predictions = []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        x, lengths, labels = (data[key][batch] for key in ("x", "lengths", "labels"))
        if optimizer is None:
            loss, predicted = model.loss(x, lengths, labels)
        else:
            loss, predicted, gradients = model.loss(x, lengths, labels, backward=True)
            optimizer.update(gradients)
        loss_sum += loss * len(batch)
        correct += np.count_nonzero(predicted == labels)
        predictions.extend(predicted.tolist())
    return loss_sum / len(indices), correct / len(indices), np.asarray(predictions)


def metrics_for(targets, predictions):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (targets, predictions), 1)
    true_positive = matrix.diagonal()
    support = matrix.sum(axis=1)
    precision = true_positive / np.maximum(matrix.sum(axis=0), 1)
    recall = true_positive / np.maximum(support, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    rows = [
        dict(digit=digit, precision=float(precision[digit]), recall=float(recall[digit]),
             f1=float(f1[digit]), support=int(support[digit]))
        for digit in range(10)
    ]
    macro = dict(precision=float(precision.mean()), recall=float(recall.mean()), f1=float(f1.mean()))
    return matrix, rows, macro


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(output, history, best_epoch, matrix, model, data, index, predicted):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, filename):
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)

    epochs = [row["epoch"] for row in history]
    for metric in ("accuracy", "loss"):
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for split in ("train", "validation"):
            ax.plot(epochs, [row[f"{split}_{metric}"] for row in history], label=split.title(),
                    marker="o", markersize=3)
        ax.axvline(best_epoch, color="0.35", linestyle="--", label="Selected epoch")
        ax.set(title=f"Spoken digit RNN {metric}", xlabel="Epoch", ylabel=metric.title())
        ax.legend()
        save(fig, f"{metric}_graph.png")

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues")
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center",
                color="white" if count > matrix.max() / 2 else "black")
    ax.set(title="Held-out speaker confusion matrix", xlabel="Predicted digit",
           ylabel="True digit", xticks=range(10), yticks=range(10))
    fig.colorbar(image, ax=ax, label="Recordings")
    save(fig, "confusion_matrix.png")

    length = int(data["lengths"][index])
    digit = int(data["labels"][index])
    name = data["names"][index]
    _, (_, _, states) = model.forward(data["x"][index:index + 1],
                                      data["lengths"][index:index + 1])
    states = states[1:, 0]
    seconds = np.arange(length) * HOP / RATE
    extent = (-HOP / RATE / 2, seconds[-1] + HOP / RATE / 2)
    title = f"{name} | true digit {digit}, predicted {predicted}"

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    image = ax.imshow(states.T, origin="lower", aspect="auto", cmap="coolwarm",
                      extent=(*extent, -0.5, states.shape[1] - 0.5), vmin=-1, vmax=1)
    ax.set(title=f"Hidden activations: {title}", xlabel="Time (s)", ylabel="Hidden unit")
    fig.colorbar(image, ax=ax, label="Tanh activation")
    save(fig, "hidden_state_heatmap.png")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    for unit in (0, 5, 12, 20):
        ax.plot(seconds, states[:, unit], label=f"Unit {unit}")
    ax.set(title=f"Hidden state trajectories: {title}", xlabel="Time (s)",
           ylabel="Tanh activation", ylim=(-1.05, 1.05))
    ax.legend()
    save(fig, "hidden_state_evolution.png")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    mfcc = data["raw_mfcc"][index, :length]
    image = ax.imshow(mfcc.T, origin="lower", aspect="auto", cmap="magma",
                      extent=(*extent, -0.5, COEFFICIENTS - 0.5))
    ax.set(title=f"Raw MFCCs: {title}", xlabel="Time (s)", ylabel="Coefficient")
    fig.colorbar(image, ax=ax, label="MFCC value")
    save(fig, "mfcc_visualization.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.patience) < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, patience and learning rate must be positive")
    if not PREPARED.is_file():
        parser.error("Run prepare_mfcc.py to extract the dataset first")
    if args.smoke:
        args.epochs = 1
    output = ROOT / "results" / ("smoke" if args.smoke else "")
    checks = save_check(output)
    with np.load(PREPARED, allow_pickle=False) as archive:
        data = dict(archive)
    rng = np.random.default_rng(args.seed)
    splits = {split: np.flatnonzero(data["split"] == split)
              for split in ("train", "validation", "test")}
    if args.smoke:
        splits = {name: rng.permutation(indices)[:64] for name, indices in splits.items()}

    model = RNN(seed=args.seed)
    optimizer = Adam(model.params, args.learning_rate, clip=5.0)
    history = []
    best_loss, best_epoch = float("inf"), 0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, _ = run_epoch(model, data, rng.permutation(splits["train"]),
                                            args.batch_size, optimizer)
        val_loss, val_acc, _ = run_epoch(model, data, splits["validation"], args.batch_size)
        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError("Non-finite training or validation loss")
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_acc,
                            validation_loss=val_loss, validation_accuracy=val_acc))
        print(f"Epoch {epoch:02d} | train {train_loss:.4f}, {train_acc:.2%} "
              f"| validation {val_loss:.4f}, {val_acc:.2%}", flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_params = {name: value.copy() for name, value in model.params.items()}
        elif epoch - best_epoch >= args.patience:
            break

    training_seconds = time.perf_counter() - start
    model.params = best_params
    max_frames = data["x"].shape[1]
    np.savez_compressed(output / "rnn_weights.npz", **best_params,
                        mean=data["mean"], std=data["std"], max_frames=max_frames)
    test = splits["test"]
    test_loss, accuracy, predictions = run_epoch(model, data, test, args.batch_size)
    matrix, report, macro = metrics_for(data["labels"][test], predictions)
    examples = []
    # The first recording for each true digit gives a deterministic set of examples.
    for digit in range(10):
        candidates = np.flatnonzero(data["labels"][test] == digit)
        if candidates.size:
            position = candidates[0]
            examples.append(dict(file=str(data["names"][test[position]]), true_digit=digit,
                                 predicted_digit=int(predictions[position])))
    write_csv(output / "classification_report.csv", report)
    write_csv(output / "history.csv", history)
    write_csv(output / "example_predictions.csv", examples)
    summary = dict(
        mode="smoke" if args.smoke else "full",
        dataset="Free Spoken Digit Dataset", revision=data["revision"].item(),
        numpy_version=np.__version__,
        split_sizes={name: len(indices) for name, indices in splits.items()},
        split_speakers={name: np.unique(data["speakers"][indices]).tolist()
                        for name, indices in splits.items()},
        feature_config=dict(sample_rate=RATE, coefficients=COEFFICIENTS, hop_length=HOP,
                            max_frames=max_frames, median_frames=float(np.median(data["original_lengths"])),
                            truncated=int((data["original_lengths"] > max_frames).sum())),
        settings={**vars(args), "hidden": 32, "classes": 10, "gradient_clip": 5.0},
        best_epoch=best_epoch, best_validation_loss=best_loss, training_seconds=training_seconds,
        test=dict(loss=test_loss, accuracy=accuracy, **{f"macro_{k}": v for k, v in macro.items()}),
        parameters=sum(value.size for value in model.params.values()),
        confusion_matrix=matrix.tolist(), classification_report=report,
        gradient_check=checks, example_predictions=examples, history=history,
    )
    with (output / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
        file.write("\n")
    plot_results(output, history, best_epoch, matrix, model, data, test[0], predictions[0])
    print(f"Test accuracy {accuracy:.2%} | macro F1 {macro['f1']:.4f} "
          f"| selected epoch {best_epoch} | training {training_seconds:.2f}s", flush=True)


if __name__ == "__main__":
    main()
