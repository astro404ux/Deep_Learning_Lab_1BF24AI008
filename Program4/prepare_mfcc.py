"""Prepare fixed-size MFCC arrays and a held-out-speaker split."""
import argparse
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FSDD = DATA / "fsdd"
PREPARED = DATA / "mfcc.npz"
SOURCE = "https://github.com/Jakobovski/free-spoken-digit-dataset.git"
REVISION = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
RATE = 8000
HOP = 160
COEFFICIENTS = 13
MAX_FRAMES = 50
VALIDATION_SPEAKER = "nicolas"
TEST_SPEAKER = "jackson"


def extract(path):
    import librosa

    signal, _ = librosa.load(path, sr=RATE, mono=True)
    if signal.size == 0:
        raise ValueError(f"Empty audio file {path}")
    # Remove low-energy leading and trailing audio before framing.
    signal, _ = librosa.effects.trim(signal, top_db=25, frame_length=128, hop_length=32)
    return librosa.feature.mfcc(y=signal, sr=RATE, n_mfcc=COEFFICIENTS,
                               n_fft=256, hop_length=HOP, n_mels=40).T


def pack(frames, max_frames):
    length = min(len(frames), max_frames)
    start = (len(frames) - length) // 2
    padded = np.zeros((max_frames, COEFFICIENTS), dtype=np.float32)
    padded[:length] = frames[start:start + length]
    return padded, length


def normalize(x, lengths, mean, std):
    valid = np.arange(x.shape[1])[None, :] < lengths[:, None]
    return np.where(valid[:, :, None], (x - mean) / std, 0).astype(np.float32)


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    if not (FSDD / "recordings").is_dir():
        if not (FSDD / ".git").is_dir():
            subprocess.run(["git", "init", str(FSDD)], check=True)
        subprocess.run(["git", "-C", str(FSDD), "fetch", "--depth", "1", SOURCE, REVISION],
                       check=True)
        subprocess.run(["git", "-C", str(FSDD), "checkout", "--detach", "FETCH_HEAD"], check=True)
    revision = subprocess.check_output(["git", "-C", str(FSDD), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected FSDD revision {REVISION}, found {revision}")
    return FSDD / "recordings"


def prepare(files, output):
    names, speakers, labels, frames, lengths, originals = [], [], [], [], [], []
    for index, file in enumerate(files, start=1):
        digit, speaker, _ = file.stem.split("_")
        mfcc = extract(file)
        padded, length = pack(mfcc, MAX_FRAMES)
        names.append(file.name)
        speakers.append(speaker)
        labels.append(int(digit))
        frames.append(padded)
        lengths.append(length)
        originals.append(len(mfcc))
        if index % 500 == 0:
            print(f"Prepared {index}/{len(files)} recordings", flush=True)

    x, lengths, speakers = np.stack(frames), np.asarray(lengths), np.asarray(speakers)
    split = np.where(speakers == VALIDATION_SPEAKER, "validation",
                     np.where(speakers == TEST_SPEAKER, "test", "train"))
    if tuple(np.count_nonzero(split == s) for s in ("train", "validation", "test")) != (2000, 500, 500):
        raise ValueError("Expected FSDD split sizes of 2000, 500, and 500 recordings")
    valid = np.arange(MAX_FRAMES)[None, :] < lengths[:, None]
    train_frames = x[valid & (split == "train")[:, None]]
    mean = train_frames.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = train_frames.std(axis=0, dtype=np.float64).astype(np.float32).clip(min=1e-6)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, x=normalize(x, lengths, mean, std), raw_mfcc=x,
                        lengths=lengths, original_lengths=originals, mean=mean, std=std,
                        labels=labels, speakers=speakers, names=names, split=split,
                        revision=REVISION)
    print(f"Saved {len(files)} sequences to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PREPARED)
    args = parser.parse_args()
    files = sorted(download().glob("*.wav"))
    if len(files) != 3000:
        raise ValueError(f"Expected 3,000 FSDD recordings, found {len(files)}")
    prepare(files, args.output)


if __name__ == "__main__":
    main()
