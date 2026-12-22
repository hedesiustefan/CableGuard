# Dataset

Marlinks-NS DAS, Zenodo record [15611778](https://doi.org/10.5281/zenodo.15611778) (v1.0.0, CC BY 4.0).
Download and check it with `uv run python -m cableguard.etl.download`, then `uv run python -m cableguard.etl.probe <path>`.

## Notes
- **Chunked storage:** `X` is gzip-compressed in chunks of `(1169, 8, 4)`, so always read it in blocks of 1169 windows (`X[0:1169]`, `X[1169:2338]`, ...); reading window by window decompresses the same chunks over and over.
- **Gaps:** recording runs from 2023-06-16 02:00:08 to 2023-06-25 14:18:24 UTC, about 82,000 possible 10 s windows, but the file holds 74,771, so about 9% of the time is missing and the last day is partial.
- **Value range:** energies span about 1e-16 to 1e-8 (median ~1.6e-14), so the ETL uses log-energy, after dropping the all-zero channels 59-61.
- **Vessel types:** labels include dredgers (e.g. `Hopper Dredger`) next to cargo ships and tankers, useful for the authorised-maintenance scenario.

## ETL output
`make etl` (or `uv run python -m cableguard.etl.etl`) reads `$CABLEGUARD_DATA_DIR/raw` and writes `$CABLEGUARD_DATA_DIR/processed` (default `data/`):

| File | Content |
|---|---|
| `days/<day>/X.npy` | `(windows, 247, 100)` float32, `log10(energy + 1e-20)`, channels 59-61 removed |
| `windows.parquet` | one row per window: `das_sample_idx` (row in the HDF5 file), `ts`, `day`, `row` (index in the day's `X.npy`), `distance_m`, ship type, length and beam |
| `folds.json` | 10 folds: each day is the test day once, the next day is validation, the other 8 are training |
| `norm/fold_<k>.npy` | `(2, 100)`: per-band mean and std over fold *k*'s training days only, so nothing leaks from validation or test |
| `manifest.json` | windows per day, windows without a vessel within 3 km per day, the source file's published MD5, the git commit of the ETL code (`-dirty` with uncommitted changes), and the SHA-256 of every file |

Rerunning the ETL gives byte-identical files, so the manifest hashes can be compared across machines.
After copying the output (e.g. to Drive or Colab), run `make etl-verify` to check every file against its hash.

The ETL stops without writing anything if the input is wrong: datasets of different lengths, unsorted timestamps, NaN or negative labels, non-finite or negative energies, or a kept channel with only zeros. It builds the output in `processed.tmp/` and replaces `processed/` only when it succeeds, so a failed run leaves the previous output as it was. This needs room for two copies (about 14 GB) while it runs.
`X` is read once in blocks of its HDF5 chunk size (1169 windows).

For training, `ProcessedDataset().day(day)` memory-maps one day; `load(days)` copies several into memory (about 0.8 GB per full day), and `normalization(fold)` returns the fold's `(mean, std)`, with `std` at least `1e-6` so dividing by it is safe.
