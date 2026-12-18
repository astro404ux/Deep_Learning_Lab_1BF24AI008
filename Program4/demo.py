"""Predict spoken digits from one or more WAV files."""
import argparse
from pathlib import Path

import numpy as np

from prepare_mfcc import ROOT, extract, normalize, pack
from rnn_numpy import RNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, nargs="+")
    parser.add_argument("--weights", type=Path, default=ROOT / "results" / "rnn_weights.npz")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Weights missing at {args.weights}. Run program4.py first.")
    model = RNN()
    with np.load(args.weights, allow_pickle=False) as checkpoint:
        model.params = {name: checkpoint[name] for name in model.params}
        mean, std, max_frames = checkpoint["mean"], checkpoint["std"], int(checkpoint["max_frames"])
    for path in args.wav:
        if not path.is_file():
            parser.error(f"WAV file not found at {path}")
        padded, length = pack(extract(path), max_frames)
        lengths = np.array([length])
        x = normalize(padded[None], lengths, mean, std)
        log_probs, _ = model.forward(x, lengths)
        digit = int(log_probs[0].argmax())
        print(f"{path.name} | digit {digit} | probability {np.exp(log_probs[0, digit]):.2%}")


if __name__ == "__main__":
    main()
