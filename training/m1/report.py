"""Pool all held-out predictions and render the two baseline protocols."""

import json
from pathlib import Path

import numpy as np

from cableguard.etl.dataset import ProcessedDataset
from training.m1.baseline import PROTOCOLS, TASKS, VERSIONS, checkpoint_dir
from training.m1.features import load_features


def metrics(folds: list[dict]) -> tuple[int, float, float, int, float]:
    """Pool confusion counts and absolute errors before computing the global metrics."""
    matrix = np.sum([row["classification"]["confusion"] for row in folds], axis=0)
    support = matrix.sum(axis=1)
    denominator = support + matrix.sum(axis=0)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(2), where=denominator > 0)
    regression = [row["regression"] for row in folds]
    count = sum(row["count"] for row in regression)
    mae = sum(row["absolute_error"] for row in regression) / count
    return int(support.sum()), float(np.average(f1, weights=support) * 100), float(f1[0] * 100), count, mae


def _row(label: str, folds: list[dict]) -> str:
    n, weighted, near, count, mae = metrics(folds)
    return f"| {label} | {n:,} | {weighted:.2f}% | {near:.2f}% | {count:,} | {mae:.2f} |"


def render(results: dict, versions: dict) -> str:
    published = results["published"]
    cableguard = results["cableguard"]
    if len(published) != 10 or published.keys() != cableguard.keys():
        raise ValueError("the report needs ten matching test days for each protocol")
    _, weighted, near, _, mae = metrics(list(published.values()))
    header = (
        "| Run | Classification cases | Weighted F1 | Near-vessel F1 | Distance cases | MAE (m) |\n"
        "|---|---:|---:|---:|---:|---:|"
    )
    lines = [
        "# M1 XGBoost baseline",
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
        "## Reproduction",
        "",
        "Use [Marlinks-NS v1.0.0](https://doi.org/10.5281/zenodo.15611778) and the "
        "[dataset setup](../dataset.md). Both models use 500 trees, depth 10, learning rate 0.05, "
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
    for label, days in (("Public protocol", published), ("CableGuard ETL", cableguard)):
        lines += ["", f"## {label} by test day", "", header]
        lines.extend(_row(day, [fold]) for day, fold in sorted(days.items()))
    return "\n".join(lines) + "\n"


def main() -> None:
    """Render only complete results matching the current data and training settings."""
    folds = ProcessedDataset().folds()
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
    text = render(results, VERSIONS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)
    print(output)


if __name__ == "__main__":
    main()
