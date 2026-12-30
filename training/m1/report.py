"""Pool held-out predictions and compare the CNN against both baseline protocols."""

import argparse
import json
from pathlib import Path

import numpy as np

from cableguard.etl.dataset import ProcessedDataset


def metrics(folds: list[dict]) -> tuple[int, float, float, int, float]:
    """Pool confusion counts and absolute errors before computing the global metrics."""
    matrix = np.sum([row["classification"]["confusion"] for row in folds], axis=0)
    support = matrix.sum(axis=1)
    denominator = support + matrix.sum(axis=0)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(2), where=denominator > 0)
    regression = [row["regression"] for row in folds]
    count = sum(row["count"] for row in regression)
    mae = sum(row["absolute_error"] for row in regression) / count if count else float("nan")
    return int(support.sum()), float(np.average(f1, weights=support) * 100), float(f1[0] * 100), count, mae


def _row(label: str, folds: list[dict]) -> str:
    n, weighted, near, count, mae = metrics(folds)
    distance = f"{mae:.2f}" if count else "—"
    return f"| {label} | {n:,} | {weighted:.2f}% | {near:.2f}% | {count:,} | {distance} |"


def render(results: dict, versions: dict, cnn: dict | None = None) -> str:
    published = results["published"]
    cableguard = results["cableguard"]
    if len(published) != 10 or published.keys() != cableguard.keys():
        raise ValueError("the report needs ten matching test days for each protocol")
    if cnn is not None:
        if cnn["days"].keys() != cableguard.keys():
            raise ValueError("The CNN must cover all ten test days")
        for day, baseline in cableguard.items():
            row = cnn["days"][day]
            matrix = np.asarray(row["classification"]["confusion"])
            expected = np.sum(baseline["classification"]["confusion"], axis=1)
            regression = row["regression"]
            if (
                matrix.shape != (2, 2)
                or not np.issubdtype(matrix.dtype, np.integer)
                or (matrix < 0).any()
                or not np.array_equal(matrix.sum(axis=1), expected)
                or regression["count"] != expected[0]
                or not 0 <= regression["absolute_error"] <= 1000 * expected[0]
            ):
                raise ValueError(f"Invalid CNN counts or error for {day}")
    _, weighted, near, _, mae = metrics(list(published.values()))
    header = (
        "| Run | Classification cases | Weighted F1 | Near-vessel F1 | Distance cases | MAE (m) |\n"
        "|---|---:|---:|---:|---:|---:|"
    )
    lines = [
        "# M1 model comparison",
        "",
        "The [published study](https://doi.org/10.1109/JSTARS.2026.3716768) and the "
        "[authors’ baseline results](https://github.com/UAH-PSI/das-vessel-detection"
        "#baseline-aiml-experiments-supporting-the-jstars-journal) "
        "use a 1,000 m threshold. Classification includes all distances. The near class includes vessels "
        "at or within 1,000 m. Distance training and evaluation use only this subset.",
        "",
        header,
        "| Published reference | — | 90.11% | 84.23% | — | 141 |",
        _row("Public protocol reproduced", list(published.values())),
        _row("CableGuard ETL", list(cableguard.values())),
        _row("M1 CNN", list(cnn["days"].values())) if cnn else "| M1 CNN (pending) | — | — | — | — | — |",
        "",
        f"The reproduced weighted F1 differs from the reference by {abs(weighted - 90.11):.2f} percentage "
        f"points and near-vessel F1 by {abs(near - 84.23):.2f} points. The MAE difference is {mae - 141:+.2f} m.",
        "Global F1 uses the combined confusion matrix, weighted by class support. Global MAE divides "
        "the total absolute error by the number of distance estimates.",
        "",
        "## Protocols",
        "",
        "The public protocol takes the natural log of energy floored at 1e-23 and averages all 250 channels. "
        "Each example concatenates five consecutive 100-band readings with a stride of one. Classification "
        "uses the majority label. Regression filters by distance before grouping and takes the middle target. "
        "The public runner assigns groups to their first day. This includes 36 groups spanning midnight in "
        "each task, so adjacent folds can share readings. The other nine days are split randomly into 80% "
        "training and 20% validation. For evaluation, each test day uses a second sliding group of five "
        "predictions and targets, with majority voting for classification and averaging for regression. "
        "Grouping removes four cases from the full sequence and smoothing removes four more per test day.",
        "",
        "The CableGuard row is the baseline for the CNN. It averages each ten-second ETL matrix over "
        "247 channels, keeping 100 log-energy features. Each fold uses eight training days, the next day "
        "after the test day for validation, and one held-out day. Each reading is scored once without smoothing.",
        "",
        "The CNN uses the same days and keeps the full 247 × 100 matrix. Its attention weights give an "
        "acoustic estimate along the simulated cable. Marlinks-NS supplies no along-cable labels, so position "
        "error is unavailable. See the [training instructions](../../training/README.md).",
        "",
        "## Reproduction",
        "",
        "Use [Marlinks-NS v1.0.0](https://doi.org/10.5281/zenodo.15611778) and the "
        "[dataset setup](../dataset.md). Both XGBoost models use 500 trees, depth 10, learning rate 0.05, "
        "seed 42 and four CPU threads. The classifier uses binary logistic loss and the regressor uses "
        "squared error. Training uses the original class distribution and all 500 rounds.",
        "",
        ", ".join(f"{name} {version}" for name, version in versions.items()) + ".",
        "",
        "```bash",
        "uv sync --locked",
        "make etl-verify",
        "uv run python -m training.m1.baseline",
        "uv run python -m training.m1.report",
        "```",
    ]
    runs = [("Public protocol", published), ("CableGuard ETL", cableguard)]
    if cnn:
        runtime = cnn["run"]["runtime"]
        lines += [
            "",
            "The CNN uses the [Colab notebook](../../training/m1/cnn.ipynb). The "
            "[ten-fold summary](m1_cnn.json) records the selected epochs, validation losses and test counts.",
            "",
            ", ".join(f"{key} {value}" for key, value in runtime.items()) + ".",
        ]
        runs.append(("M1 CNN", cnn["days"]))
    for label, days in runs:
        lines += ["", f"## {label} by test day", "", header]
        lines.extend(_row(day, [fold]) for day, fold in sorted(days.items()))
    return "\n".join(lines) + "\n"


def main() -> None:
    """Render only complete results matching the current data and training settings."""
    from training.m1.baseline import PROTOCOLS, TASKS, VERSIONS, checkpoint_dir
    from training.m1.features import load_features

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn", type=Path, help="Import the completed CNN summary from Colab")
    args = parser.parse_args()
    dataset = ProcessedDataset()
    folds = dataset.folds()
    results = {}
    for protocol in PROTOCOLS:
        cache, _ = load_features(protocol)
        directory = checkpoint_dir(cache, protocol, folds)
        days = {}
        for fold in folds:
            days[fold.test_day] = {}
            for task in TASKS:
                path = directory / f"{task}-{fold.fold}.json"
                if not path.exists():
                    raise SystemExit(f"Missing {protocol} {task} fold {fold.fold}. Run training.m1.baseline first.")
                days[fold.test_day][task] = json.loads(path.read_text())
        results[protocol] = days
    output = Path("docs/results/m1_baseline.md")
    summary = output.with_name("m1_cnn.json")
    cnn = None
    if args.cnn or summary.exists():
        cnn = json.loads((args.cnn or summary).read_text())
        if cnn["run"]["source_md5"] != dataset.manifest["source_md5"]:
            raise ValueError("CNN results use a different dataset")
        if cnn["run"]["folds"] != [vars(fold) for fold in folds]:
            raise ValueError("CNN results use different folds")
    text = render(results, VERSIONS, cnn)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.cnn:
        summary.write_text(json.dumps(cnn, indent=2, allow_nan=False) + "\n")
    output.write_text(text)
    print(output)


if __name__ == "__main__":
    main()
