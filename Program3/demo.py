import argparse
from pathlib import Path

import torch

from program3 import CLASSES, MODELS, ROOT, build_model, encode


def main():
    parser = argparse.ArgumentParser(description="Predict AG News categories for headlines.")
    parser.add_argument("headline", nargs="+", help="One quoted argument per headline")
    parser.add_argument("--model", choices=MODELS, default="gated_cnn")
    parser.add_argument("--checkpoint", type=Path, help="Override the default local checkpoint")
    args = parser.parse_args()
    path = args.checkpoint or ROOT / "results" / "checkpoints" / f"{args.model}.pt"
    if not path.is_file():
        parser.error(f"Checkpoint missing at {path}. Run program3.py to train the models.")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    config = checkpoint["config"]
    model = build_model(checkpoint["model"], config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    ids = torch.tensor([encode(text, checkpoint["vocabulary"], config["length"])
                        for text in args.headline])
    with torch.inference_mode():
        scores, categories = model(ids).softmax(dim=1).max(dim=1)
    for text, score, category in zip(args.headline, scores.tolist(), categories.tolist()):
        print(f"{CLASSES[category]} ({score:.1%}) | {text}")


if __name__ == "__main__":
    main()
