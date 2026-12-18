import argparse
import csv
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ("World", "Sports", "Business", "Sci/Tech")
KERNELS = (3, 4, 5)
MODELS = ("baseline", "cnn", "gated_cnn")
TOKENS = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text):
    return TOKENS.findall(text.lower())


def vocabulary(texts, limit):
    counts = Counter(token for text in texts for token in tokenize(text))
    ordered = sorted(counts, key=lambda token: (-counts[token], token))
    return {token: index for index, token in enumerate(ordered[:limit - 2], start=2)}


def encode(text, vocab, length):
    ids = [vocab.get(token, 1) for token in tokenize(text)[:length]]
    return ids + [0] * (length - len(ids))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


class MeanEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, len(CLASSES))

    def forward(self, ids):
        mask = ids.ne(0).unsqueeze(-1)
        pooled = (self.embedding(ids) * mask).sum(1) / mask.sum(1).clamp_min(1)
        return self.classifier(self.dropout(pooled))


class MultiKernelCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, dropout, channels, gated):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.features = nn.ModuleList(
            nn.Conv1d(embedding_dim, channels, kernel) for kernel in KERNELS
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels * len(KERNELS), len(CLASSES))
        # Initialize the entire shared network before consuming RNG for the gates.
        self.gates = nn.ModuleList(
            nn.Conv1d(embedding_dim, channels, kernel) for kernel in KERNELS
        ) if gated else None

    def forward(self, ids):
        embeddings = self.embedding(ids).transpose(1, 2)
        pooled = []
        for index, (kernel, convolution) in enumerate(zip(KERNELS, self.features)):
            features = convolution(embeddings).relu()
            if self.gates is not None:
                features = features * self.gates[index](embeddings).sigmoid()
            valid = ids.unfold(1, kernel, 1).ne(0).any(dim=-1).unsqueeze(1)
            maxima = features.masked_fill(~valid, 0).amax(dim=-1)
            pooled.append(maxima)
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


def build_model(name, config):
    common = (config["vocab_size"], config["embedding_dim"], config["dropout"])
    if name == "baseline":
        return MeanEmbedding(*common)
    if name in MODELS:
        return MultiKernelCNN(*common, config["channels"], gated=name == "gated_cnn")
    raise ValueError(f"Unknown model {name}")


def dataset_for(split, vocab, length):
    features = np.asarray([encode(row, vocab, length) for row in split["text"]], dtype=np.int32)
    return TensorDataset(torch.from_numpy(features), torch.tensor(split["label"]))


def load_data(args):
    from datasets import load_dataset
    from sklearn.model_selection import train_test_split

    dataset = load_dataset("fancyzhx/ag_news", revision=args.dataset_revision)
    source = dataset["train"]
    train_indices, validation_indices = train_test_split(
        np.arange(len(source)), test_size=0.10, stratify=source["label"],
        random_state=args.seed,
    )
    train = source.select(train_indices.tolist())
    validation = source.select(validation_indices.tolist())
    test = dataset["test"]
    if args.smoke:
        train, validation, test = (
            split.shuffle(seed=args.seed).select(range(size))
            for split, size in zip((train, validation, test), (256, 64, 64))
        )
    vocab = vocabulary(train["text"], args.vocab_limit)
    splits = (train, validation, test)
    sizes = dict(zip(("train", "validation", "test"), map(len, splits)))
    if not args.smoke and sizes != {"train": 108000, "validation": 12000, "test": 7600}:
        raise ValueError(f"Unexpected full dataset sizes {sizes}")
    return tuple(dataset_for(split, vocab, args.length) for split in splits), vocab, sizes


def run_epoch(model, loader, device, optimizer=None, collect=False):
    model.train(optimizer is not None)
    total_loss = 0.0
    correct = 0
    targets, predictions = [], []
    with torch.set_grad_enabled(optimizer is not None):
        for ids, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(ids)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            predicted = logits.argmax(dim=1)
            total_loss += loss.item() * labels.numel()
            correct += predicted.eq(labels).sum().item()
            if collect:
                targets.extend(labels.tolist())
                predictions.extend(predicted.tolist())
    size = len(loader.dataset)
    return total_loss / size, correct / size, targets, predictions


def train_model(name, splits, vocab, config, args, device, output):
    from sklearn.metrics import classification_report, confusion_matrix

    seed_all(args.seed)
    model = build_model(name, config).to(device)
    # Reset after initialization so gates do not alter the shared training RNG.
    seed_all(args.seed)
    rng = torch.Generator().manual_seed(args.seed)
    train, validation, test = [
        DataLoader(split, batch_size=args.batch_size, shuffle=index == 0,
                   generator=rng if index == 0 else None)
        for index, split in enumerate(splits)
    ]
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    checkpoint = output / "checkpoints" / f"{name}.pt"
    history = []
    best_loss = float("inf")
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy, _, _ = run_epoch(model, train, device, optimizer)
        val_loss, val_accuracy, _, _ = run_epoch(model, validation, device)
        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError(f"Non-finite loss for {name} at epoch {epoch}")
        history.append(dict(epoch=epoch, train_loss=train_loss, train_accuracy=train_accuracy,
                            validation_loss=val_loss, validation_accuracy=val_accuracy))
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            torch.save(dict(model=name, config=config, vocabulary=vocab,
                            state_dict=model.state_dict()), checkpoint)
        print(f"{name} epoch {epoch}/{args.epochs} | train {train_loss:.4f} "
              f"| validation {val_loss:.4f} | validation accuracy {val_accuracy:.4f}", flush=True)
    seconds = time.perf_counter() - start
    selected = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(selected["state_dict"])
    test_loss, accuracy, targets, predictions = run_epoch(model, test, device, collect=True)
    labels = list(range(len(CLASSES)))
    report = classification_report(targets, predictions, labels=labels,
                                   target_names=CLASSES, output_dict=True, zero_division=0)
    macro = report["macro avg"]
    metrics = dict(accuracy=accuracy, macro_precision=macro["precision"],
                   macro_recall=macro["recall"], macro_f1=macro["f1-score"], test_loss=test_loss,
                   parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                   training_seconds=seconds, best_epoch=best_epoch,
                   best_validation_loss=best_loss)
    print(f"{name} test accuracy {accuracy:.4f} | macro F1 {metrics['macro_f1']:.4f}", flush=True)
    return dict(metrics=metrics, history=history, classification_report=report,
                confusion_matrix=confusion_matrix(targets, predictions, labels=labels).tolist())


def save_results(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = summary["models"]
    labels = ("Mean embedding", "Multi-kernel CNN", "Gated CNN")
    fields = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
    metric_labels = ("Accuracy", "Macro precision", "Macro recall", "Macro F1")
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["model", *models["baseline"]["metrics"]])
        writer.writeheader()
        for name, result in models.items():
            writer.writerow(dict(model=name, **result["metrics"]))
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
    for column, (name, label) in enumerate(zip(MODELS, labels)):
        history = models[name]["history"]
        for row, metric in enumerate(("loss", "accuracy")):
            ax = axes[row, column]
            for split in ("train", "validation"):
                ax.plot([item["epoch"] for item in history],
                        [item[f"{split}_{metric}"] for item in history], "o-", label=split.title())
            ax.set(title=label, xlabel="Epoch", ylabel=metric.title(),
                   xticks=[item["epoch"] for item in history])
            ax.legend()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)

    for names, title, filename in (
        (MODELS, "AG News model comparison", "model_comparison.png"),
        (MODELS[1:], "Gating ablation on AG News", "gating_ablation.png"),
    ):
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        positions = np.arange(len(fields))
        width = 0.23
        for index, name in enumerate(names):
            bars = ax.bar(positions + width * (index - (len(names) - 1) / 2),
                          [models[name]["metrics"][field] for field in fields], width,
                          label=labels[MODELS.index(name)])
            ax.bar_label(bars, fmt="%.3f", fontsize=8)
        ax.set(xticks=positions, xticklabels=metric_labels, ylim=(0, 1.12),
               ylabel="Test score", title=title)
        ax.legend(loc="lower right")
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    maximum = max(np.max(result["confusion_matrix"]) for result in models.values())
    for ax, name, label in zip(axes, MODELS, labels):
        matrix = np.asarray(models[name]["confusion_matrix"])
        heatmap = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum)
        for (row, col), count in np.ndenumerate(matrix):
            ax.text(col, row, str(count), ha="center", va="center",
                    color="white" if count > maximum / 2 else "black")
        ax.set(title=label, xlabel="Predicted", ylabel="True",
               xticks=range(4), xticklabels=CLASSES, yticks=range(4), yticklabels=CLASSES)
        ax.tick_params(axis="x", rotation=25)
    fig.colorbar(heatmap, ax=axes, label="Articles")
    fig.savefig(output / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train and compare three AG News classifiers.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--length", type=int, default=48)
    parser.add_argument("--vocab-limit", type=int, default=20000)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--dataset-revision", default="eb185aade064a813bc0b7f42de02595523103ca4")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads, args.embedding_dim, args.channels) < 1:
        parser.error("epochs, batch size, threads, embedding dimension and channels must be positive")
    if args.length < max(KERNELS) or args.vocab_limit < 3:
        parser.error("length must be at least 5 and vocabulary limit at least 3")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.smoke:
        args.epochs = 1
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    output = ROOT / "results" / ("smoke" if args.smoke else "")
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    print(f"Preparing AG News on {device} ({args.threads} CPU threads)", flush=True)
    splits, vocab, sizes = load_data(args)
    config = dict(vocab_size=len(vocab) + 2, length=args.length,
                  embedding_dim=args.embedding_dim, channels=args.channels, dropout=args.dropout)
    summary = dict(dataset="fancyzhx/ag_news", mode="smoke" if args.smoke else "full",
                   device=str(device), torch_version=str(torch.__version__), classes=CLASSES,
                   split_sizes=sizes, settings=vars(args), model_config=config, models={})
    for name in MODELS:
        summary["models"][name] = train_model(name, splits, vocab, config, args, device, output)
    cnn = summary["models"]["cnn"]["metrics"]
    gated = summary["models"]["gated_cnn"]["metrics"]
    summary["ablation_gated_minus_ungated"] = {
        metric: gated[metric] - cnn[metric] for metric in
        ("accuracy", "macro_precision", "macro_recall", "macro_f1", "parameters", "training_seconds")
    }
    save_results(summary, output)


if __name__ == "__main__":
    main()
