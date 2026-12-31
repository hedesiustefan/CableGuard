# training/

Offline training scripts and notebooks (Colab). Exported models go to `models/`.

## M1 XGBoost

From the repository root, prepare the [Marlinks-NS dataset](../docs/dataset.md), then run
`uv run python -m training.m1.baseline` and `uv run python -m training.m1.report`.
The first command trains both protocols and resumes matching checkpoints under
`$CABLEGUARD_DATA_DIR/m1`. The second writes [the results](../docs/results/m1_baseline.md)
only after all ten days are complete for both tasks and protocols.

Use `--protocol cableguard --fold 0` on the training command for a single-day timing check.
Use `--protocol published` to run only the public reproduction.

## Exporting the XGBoost baseline

`uv run python -m training.m1.export` reuses (or computes) the CableGuard-protocol CV results for
the model card, trains the same settings on all ten days, writes `models/m1_xgb/<version>/` and
registers it. Add `--activate` to make it the version inference uses, or `--no-register` to skip
the database. See [models/README.md](../models/README.md).

## M1 CNN

Run `uv run python -m training.m1.cnn --device cpu --smoke` from the repository root
after `make etl`. This checks one training batch and one validation batch on the real
dataset. For the ten-fold run, open the [Colab notebook](m1/cnn.ipynb) on a GPU runtime
and select **Run all**. The notebook uses the runtime's CUDA build of PyTorch.

Authorize Drive when prompted. To reuse local data, upload the entire `data/processed`
folder to `MyDrive/CableGuard/processed`. Otherwise the notebook downloads the public
14.1 GB HDF5 from Zenodo, verifies its MD5, runs the ETL and caches the processed
6.9 GiB in Drive. Training verifies every file against the manifest and reads the
daily arrays from the runtime disk.

Each fold uses eight training days, the next day after the test day for validation
and one held-out day. Each 247 × 100 window uses that fold's training-only band
statistics. Three convolution blocks reduce the frequency dimension while retaining
the channel axis. Spatial attention pools the features for both predictions.
The model learns presence with binary cross-entropy on all windows and distance
with Huber loss on distances up to 1,000 m, scaled by 1,000. The decision threshold
is 0.5. AdamW uses seed 42, learning rate 0.001 and batches of 64. Training selects
the lowest combined validation loss over at most 20 epochs, stopping after three
epochs without improvement.

The attention-weighted channel coordinate gives an acoustic estimate along the 2,553 m
simulated cable. The original sensor spacing accounts for the removed channels 59–61.
Marlinks-NS has no along-cable labels, so position error is unavailable.

Rerun the notebook after a disconnect. The directory `MyDrive/CableGuard/m1-cnn`
contains the latest epoch, best weights, optimizer state and completed test scores
for each fold. Reuse the same runtime and settings. If the data, code, GPU or package
versions change, choose a new output directory. The local CLI defaults to
`$CABLEGUARD_DATA_DIR/m1/cnn` and accepts `--output` to override it.

When all ten folds finish, the notebook downloads `summary.json`. Run the last cell
alone to retrieve it from Drive after a disconnect. With the XGBoost
results available locally, run `uv run python -m training.m1.report --cnn ~/Downloads/summary.json`.
The report checks the folds and class counts for every day, saves the aggregate
results in `docs/results/m1_cnn.json` and updates the [comparison](../docs/results/m1_baseline.md).
Keep checkpoints and attention samples in Drive or under `data/`.

## M1 autoencoder

Open the [autoencoder notebook](m1/autoencoder.ipynb) in Colab, select a GPU runtime
and choose **Run all**. Authorize Drive when prompted. It reads the CNN dataset from
`MyDrive/CableGuard/processed`, copies it to the runtime disk and verifies the hashes
before training. If verification fails, restore the processed folder and start a fresh
runtime. The notebook writes checkpoints and results under `MyDrive/CableGuard/m1-autoencoder`.

Run `uv run python -m training.m1.autoencoder --device cpu --smoke` for a local
training and validation batch. For a full local run, omit `--smoke`. The output
defaults to `$CABLEGUARD_DATA_DIR/m1/autoencoder`. Rerun with the same dataset, code,
settings and runtime to resume from the last completed epoch. Use a new output
directory if any of these change.

Each fold trains on the eight training days, using only windows with the nearest
vessel beyond 3 km. The model computes per-band normalization from that subset.
AdamW uses seed 42, batches of 64 and a learning rate of 0.001. Training selects
the lowest mean squared reconstruction error on validation background windows
over at most 20 epochs, stopping after three epochs without improvement.

The score averages squared reconstruction error over the 100 bands of each channel,
then averages the 13 largest channel errors. Each fold flags errors strictly above
the 99th percentile of its validation background. The score percentile is the
percentage of validation background errors at or below the observed error.
The report compares the distributions and flag rates for background and vessel
windows on the ten held-out days. A high score alone cannot identify anchor drag.

To score a raw ETL window without a distance label, load a fold's saved model and
calibration with `Scorer.load(Path("data/m1/autoencoder/scorer-0.pt"))` from
`training.m1.autoencoder`. Call `scorer.score(window)` with a 247 × 100 log-energy
matrix or a batch of matrices. The result contains `error`, `percentile` and
`flagged` arrays. Keep weights and calibration samples outside Git.

The final notebook cell downloads `summary.json` and `anomaly.png`. Run that cell
alone to retrieve completed results after a disconnect. To verify and publish
the report locally, run `uv run python -m training.m1.anomaly_report data/m1/autoencoder/summary.json`
or pass the downloaded autoencoder summary instead. This checks the source, split, code and counts and
regenerates the plot, aggregate JSON and Markdown report under `docs/results/`.

The [scenario injector](https://github.com/hedesiustefan/CableGuard/issues/21)
will enable a separate drag test. Compare each injected window with its original
using the same held-out model and frozen cutoff. Report the change in score and
flag rate separately from real-data results. Connecting the CNN and autoencoder
to live inference follows the [registry](https://github.com/hedesiustefan/CableGuard/issues/19)
and [online service](https://github.com/hedesiustefan/CableGuard/issues/20).

## Exporting the paired M1 models

Use the [CNN download notebook](m1/download_cnn.ipynb) with the Google account that
trained the CNN. It only needs a CPU runtime. Select **Run all** and authorize Drive.
Extract `m1-cnn.zip` into `data/m1/cnn` with the original file timestamps. The
directory should contain `summary.json` and ten pairs of `fold-N.pt` and `fold-N.json`.
The autoencoder directory also needs the ten `scorer-N.pt` files.

```bash
uv sync --locked
uv run python -m training.m1.export_bundle --version v1 --no-register
```

The exporter checks the dataset and matching runs against the published summaries.
It exports the best weights with each network's own normalization, then compares
ONNX and PyTorch on up to 64 held-out windows per day. The card records the training
completion times from the summary files, code and checkpoint hashes, metrics and
calibration details. See [model registration](../models/README.md) for activation.
