"""Compare every parameter entry against a central finite difference."""
import argparse
import csv
from pathlib import Path

import numpy as np

from rnn_numpy import RNN

TOLERANCE = 1e-5


def check_gradients(epsilon=1e-5):
    model = RNN(inputs=3, hidden=4, classes=3, seed=7, dtype=np.float64)
    x = np.random.default_rng(8).normal(size=(2, 4, 3))
    lengths, labels = np.array([4, 2]), np.array([1, 2])
    _, _, analytical = model.loss(x, lengths, labels, backward=True)
    rows = []
    for name, parameter in model.params.items():
        numerical = np.empty_like(parameter)
        for index in np.ndindex(parameter.shape):
            value = parameter[index]
            parameter[index] = value + epsilon
            plus = model.loss(x, lengths, labels)[0]
            parameter[index] = value - epsilon
            minus = model.loss(x, lengths, labels)[0]
            parameter[index] = value
            numerical[index] = (plus - minus) / (2 * epsilon)
        exact = analytical[name]
        difference = exact - numerical
        denominator = max(np.linalg.norm(exact) + np.linalg.norm(numerical), 1e-12)
        rows.append(dict(parameter=name, elements=parameter.size,
                         analytical_norm=float(np.linalg.norm(exact)),
                         numerical_norm=float(np.linalg.norm(numerical)),
                         relative_error=float(np.linalg.norm(difference) / denominator),
                         max_absolute_error=float(np.max(np.abs(difference)))))
    return rows


def save_check(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = check_gradients()
    if any(row["relative_error"] >= TOLERANCE for row in rows):
        raise RuntimeError(f"BPTT gradient check failed: {rows}")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "gradient_check.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    errors = [row["relative_error"] for row in rows]
    bars = ax.bar([row["parameter"] for row in rows], np.maximum(errors, 1e-16))
    ax.bar_label(bars, labels=[f"{error:.2e}" for error in errors], padding=3)
    ax.axhline(TOLERANCE, color="tab:red", linestyle="--", label="Tolerance (1e-5)")
    ax.set(yscale="log", ylim=(1e-16, 1e-4), xlabel="Parameter group",
           ylabel="Relative L2 error", title="BPTT vs. central finite differences")
    ax.legend()
    fig.savefig(output / "gradient_verification.png", dpi=150)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results")
    for row in save_check(parser.parse_args().output):
        print(f"{row['parameter']}: relative error {row['relative_error']:.3e}")
