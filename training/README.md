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
