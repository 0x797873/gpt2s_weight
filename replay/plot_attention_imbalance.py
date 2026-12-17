"""Plot matched BF16 and FP8 DelayedScaling replay CSVs."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LAYERS = range(12)
REQUIRED_COLUMNS = {
    "precision", "step", "batch_size", "layer", "increment", "sample_indices_sha256",
}


def read_replay(path, precision):
    increments = {}
    sample_hashes = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected the CSV from attention_imbalance.py")
        for line, row in enumerate(reader, start=2):
            try:
                batch = int(row["batch_size"])
                step = int(row["step"])
                layer = int(row["layer"])
                increment = float(row["increment"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: invalid replay row") from error

            if (row["precision"] != precision or batch < 1 or step < 0 or layer not in LAYERS
                    or not math.isfinite(increment) or increment < 0):
                raise ValueError(f"{path}:{line}: invalid {precision} replay measurement")
            key = (batch, step, layer)
            if key in increments:
                raise ValueError(f"{path}:{line}: duplicate batch, step, and layer")
            increments[key] = increment

            digest = row["sample_indices_sha256"]
            if not digest or sample_hashes.setdefault((batch, step), digest) != digest:
                raise ValueError(f"{path}:{line}: inconsistent sample indices for this batch and step")

    if not increments:
        raise ValueError(f"{path}: no replay measurements")
    return increments, sample_hashes


def layer_totals(increments, batches, steps):
    return [
        [math.fsum(increments[batch, step, layer] for step in steps) for batch in batches]
        for layer in LAYERS
    ]


def draw_comparison(ax, batches, bf16, fp8):
    ax.plot(batches, bf16, "-o", color="#2166ac", label="BF16", markersize=4)
    ax.plot(batches, fp8, "--s", color="#d95f02", label="FP8 DelayedScaling", markersize=4)
    ticks = batches if len(batches) <= 6 else [batches[round(i * (len(batches) - 1) / 4)] for i in range(5)]
    ax.set_xticks(ticks)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.25)


def save_plot(figure, output, name):
    for extension in ("png", "pdf"):
        figure.savefig(output / f"{name}.{extension}", dpi=180)
    plt.close(figure)


def plot_results(batches, bf16, fp8, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    draw_comparison(ax, batches,
                    [math.fsum(values) for values in zip(*bf16)],
                    [math.fsum(values) for values in zip(*fp8)])
    ax.set(title="Total QK imbalance", xlabel="Replay batch size N",
           ylabel="Cumulative QK imbalance I(N)")
    ax.legend(frameon=False)
    save_plot(fig, output, "replay_overview")

    fig, axes = plt.subplots(4, 3, figsize=(11.5, 9), sharex=True, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.91))
    for layer, ax in zip(LAYERS, axes.flat):
        draw_comparison(ax, batches, bf16[layer], fp8[layer])
        ax.set_title(f"Layer {layer}")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("QK imbalance by layer", y=0.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               borderaxespad=0, ncols=2, frameon=False)
    fig.supxlabel("Replay batch size N")
    fig.supylabel("Cumulative QK imbalance")
    save_plot(fig, output, "replay_layers")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", type=Path, required=True, help="BF16 replay CSV")
    parser.add_argument("--fp8", type=Path, required=True, help="FP8 DelayedScaling replay CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("plots"))
    args = parser.parse_args()

    bf16, bf16_hashes = read_replay(args.bf16, "bf16")
    fp8, fp8_hashes = read_replay(args.fp8, "fp8")
    if bf16.keys() != fp8.keys():
        parser.error("BF16 and FP8 must cover the same replay batches, checkpoints, and layers")
    if bf16_hashes != fp8_hashes:
        parser.error("BF16 and FP8 must use the same sample indices for every batch and checkpoint")

    batches = sorted({batch for batch, _, _ in bf16})
    steps = sorted({step for _, step, _ in bf16})
    if len(bf16) != len(batches) * len(steps) * len(LAYERS):
        parser.error("Each replay batch must have a measurement for every checkpoint and all 12 layers")

    plot_results(batches, layer_totals(bf16, batches, steps),
                 layer_totals(fp8, batches, steps), args.output_dir)
    print(f"Wrote overview and layer plots to {args.output_dir}")


if __name__ == "__main__":
    main()
