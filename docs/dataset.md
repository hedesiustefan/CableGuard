# Dataset

Marlinks-NS DAS, Zenodo record [15611778](https://doi.org/10.5281/zenodo.15611778) (v1.0.0, CC BY 4.0).
Download and check it with `uv run python -m cableguard.etl.download`, then `uv run python -m cableguard.etl.probe <path>`.

## Notes
- **Chunked storage:** `X` is gzip-compressed in chunks of `(1169, 8, 4)`, so always read it in blocks of 1169 windows (`X[0:1169]`, `X[1169:2338]`, ...); reading window by window decompresses the same chunks over and over.
- **Gaps:** recording runs from 2023-06-16 02:00:08 to 2023-06-25 14:18:24 UTC, about 82,000 possible 10 s windows, but the file holds 74,771, so about 9% of the time is missing and the last day is partial.
- **Value range:** energies span about 1e-16 to 1e-8 (median ~1.6e-14), so the ETL uses log-energy, after dropping the all-zero channels 59-61.
- **Vessel types:** labels include dredgers (e.g. `Hopper Dredger`) next to cargo ships and tankers, useful for the authorised-maintenance scenario.
