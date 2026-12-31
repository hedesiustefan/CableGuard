"""Verify a completed local or Colab run and publish only aggregate anomaly results."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from cableguard.etl.dataset import ProcessedDataset, sha256
from training.m1 import autoencoder as ae


def verify(dataset: ProcessedDataset, summary: dict) -> None:
    run, days = summary["run"], summary["days"]
    folds = dataset.folds()
    if len(days) != 10 or days.keys() != set(dataset.days) or run["folds"] != [asdict(f) for f in folds]:
        raise ValueError("Expected ten matching held-out days and splits")
    if run["source_md5"] != dataset.manifest["source_md5"] or run["code"] != sha256(Path(ae.__file__)):
        raise ValueError("Different source dataset or training code")
    # Parquet metadata can differ across Colab and local versions. Check the actual daily arrays and label counts.
    for day in dataset.days:
        name = f"days/{day}/X.npy"
        if run["files"][name] != dataset.manifest["sha256"][name]:
            raise ValueError(f"Different DAS windows for {day}")
    if (run["background_beyond_m"], run["top_channels"], run["percentile"]) != (
        ae.QUIET_DISTANCE_M,
        ae.TOP_CHANNELS,
        ae.PERCENTILE,
    ):
        raise ValueError("Different scoring settings")
    labels = dataset.windows.distance_m > ae.QUIET_DISTANCE_M
    counts = labels.groupby(dataset.windows.day).agg(["sum", "size"])
    for fold in folds:
        day = fold.test_day
        row = days[day]
        if (
            row["training_windows"] != counts.loc[fold.train_days, "sum"].sum()
            or row["calibration_windows"] != counts.loc[fold.val_day, "sum"]
            or not 1 <= row["best_epoch"] <= run["epochs"]
            or not np.isfinite([row["validation_loss"], row["cutoff"]]).all()
        ):
            raise ValueError(f"Invalid training or calibration results for {day}")
        background, total = counts.loc[day]
        for group, expected in zip(ae.GROUPS, (background, total - background), strict=True):
            scores = row[group]
            bins = np.asarray(scores["histogram"])
            if (
                bins.shape != (100,)
                or not np.issubdtype(bins.dtype, np.integer)
                or (bins < 0).any()
                or bins.sum() != expected
                or scores["count"] != expected
                or not 0 <= scores["flagged"] <= expected
            ):
                raise ValueError(f"Invalid {group} counts for {day}")


def pooled(days: dict) -> dict:
    return {
        group: {
            "count": sum(row[group]["count"] for row in days.values()),
            "flagged": sum(row[group]["flagged"] for row in days.values()),
            "histogram": np.sum([row[group]["histogram"] for row in days.values()], axis=0),
        }
        for group in ae.GROUPS
    }


def plot(totals: dict, path: Path) -> None:
    figure = Figure(figsize=(10, 5), layout="constrained")
    ax = figure.subplots()
    for group, color, label in [
        ("background", "#14697e", "Background (> 3 km)"),
        ("vessel", "#bf501d", "Vessel (≤ 3 km)"),
    ]:
        scores = totals[group]
        if scores["count"]:
            percent = np.asarray(scores["histogram"]) * 100 / scores["count"]
            ax.stairs(percent, np.arange(101), color=color, linewidth=1.8, label=label)
    ax.axvline(ae.PERCENTILE, color="#30343b", linestyle="--", label="99th percentile cutoff")
    ax.set(
        title="M1 anomaly scores on ten held-out days",
        xlabel="Percentile relative to the fold’s validation background",
        ylabel="Windows in each group (%)",
        xlim=(0, 100),
        ylim=(0, None),
    )
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    figure.savefig(path, dpi=160)


def table(days: dict, totals: dict) -> str:
    lines = [
        "| Test day | Error cutoff | Background flags | Rate | Vessel flags | Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for day, row in [*sorted(days.items()), ("Pooled", totals)]:
        cells = [day, f"{row['cutoff']:.4f}" if "cutoff" in row else "—"]
        for group in ae.GROUPS:
            count, flagged = row[group]["count"], row[group]["flagged"]
            cells += [f"{flagged:,} / {count:,}", f"{100 * flagged / count:.2f}%" if count else "—"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def report(dataset: ProcessedDataset, summary: dict, output: Path, *, publish=False) -> None:
    verify(dataset, summary)
    days = summary["days"]
    totals = pooled(days)
    results = table(days, totals)
    print(results)
    output.mkdir(parents=True, exist_ok=True)
    plot(totals, output / "anomaly.png")
    if publish:
        runtime = ", ".join(f"{key} {value}" for key, value in summary["run"]["runtime"].items())
        notes = []
        for fold in summary["run"]["folds"]:
            day = fold["test_day"]
            row = days[day]
            if not any(row[group]["flagged"] for group in ae.GROUPS):
                notes.append(
                    f"On {day}, no window exceeded the cutoff of {row['cutoff']:.4f} calibrated on "
                    f"background from {fold['val_day']}. This fold shows how the choice of calibration "
                    "day can affect sensitivity."
                )
        observations = "\n\n".join(notes)
        text = f"""# M1 autoencoder anomaly scores

The autoencoder learns background sound from windows with the nearest vessel beyond 3 km.
Each fold uses eight training days, the next day for calibration and a separate test day.
A window is flagged when its reconstruction error exceeds the 99th percentile of the
validation background. The error averages the 13 channels with the largest mean squared
errors across frequency bands.

![Distribution of background and vessel anomaly scores](anomaly.png)

{results}

{observations}

The rates describe unusual sound relative to background. Vessel flags alone cannot
identify anchor drag. The [synthetic drag check](https://github.com/hedesiustefan/CableGuard/issues/21)
requires the scenario injector and will be reported separately.

[Training instructions](../../training/README.md) · [Fold results](m1_autoencoder.json)

{runtime}
"""
        (output / "m1_autoencoder.md").write_text(text)
    ae.save(output / ("m1_autoencoder.json" if publish else "summary.json"), summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    dataset = ProcessedDataset()
    ae.check_dataset(dataset)
    report(dataset, json.loads(args.summary.read_text()), Path("docs/results"), publish=True)


if __name__ == "__main__":
    main()
