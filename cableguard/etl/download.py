"""Download the Marlinks-NS DAS dataset from Zenodo and verify it.

Usage:
    uv run python -m cableguard.etl.download --small   # README + misc.zip + src.zip only
    uv run python -m cableguard.etl.download           # everything, incl. the 14.1 GB HDF5
    uv run python -m cableguard.etl.download --verify  # only check MD5 of files already on disk

Interrupted downloads resume from where they stopped (the partial file is kept as `<name>.part`).
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RECORD_ID = "15611778"  # doi:10.5281/zenodo.15611778, version 1.0.0
BASE_URL = f"https://zenodo.org/records/{RECORD_ID}/files/{{name}}?download=1"
H5_NAME = "dataset_sensor_range_1440_1690_0.h5"

# MD5 checksums as published on the Zenodo record.
FILES: dict[str, str] = {
    "README.md": "110a4d2e8566ac2f400e74d691c32f4d",
    "README.pdf": "4cf9cc83684c9b166b9a55725729be45",
    "misc.zip": "fb8854d6a7c3298db2db8405d543f120",
    "src.zip": "1ba5bf1bfb575257511cd3b53a090510",
    H5_NAME: "407ad62bb8eb02f472cda329d0f31750",
}
SMALL_FILES = [n for n in FILES if n != H5_NAME]

DEFAULT_DEST = Path("data/raw")
CHUNK = 8 * 1024 * 1024  # 8 MiB


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def _fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def download(name: str, dest: Path, base_url: str = BASE_URL) -> Path:
    """Download one file with resume support. Returns the final path."""
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / name
    if final.exists():
        print(f"[skip] {name} already exists")
        return final

    part = dest / f"{name}.part"
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(base_url.format(name=name), headers={"User-Agent": "cableguard-etl"})
    if have:
        req.add_header("Range", f"bytes={have}-")

    try:
        resp = urllib.request.urlopen(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416:  # requested range not satisfiable: the .part file is already complete
            part.rename(final)
            return final
        raise

    with resp:
        if have and resp.status != 206:  # server ignored the Range header: start over
            print(f"[info] server does not support resume, restarting {name}")
            have = 0
        total = int(resp.headers.get("Content-Length", 0)) + have
        mode = "ab" if have else "wb"
        print(f"[get ] {name} ({_fmt(total)}){' resuming at ' + _fmt(have) if have else ''}")
        done, t0, last = have, time.monotonic(), 0.0
        with part.open(mode) as f:
            while block := resp.read(CHUNK):
                f.write(block)
                done += len(block)
                now = time.monotonic()
                if now - last > 5 or done == total:
                    speed = (done - have) / max(now - t0, 1e-6)
                    eta = (total - done) / speed if speed and total else 0
                    pct = 100 * done / total if total else 0
                    print(f"       {pct:5.1f}%  {_fmt(done)} / {_fmt(total)}  {_fmt(speed)}/s  ETA {eta / 60:.0f} min")
                    last = now
    part.rename(final)
    return final


def verify(path: Path, expected: str) -> bool:
    actual = md5sum(path)
    ok = actual == expected
    print(f"[{'ok  ' if ok else 'FAIL'}] md5 {path.name}: {actual}" + ("" if ok else f" (expected {expected})"))
    return ok


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="target folder (default: data/raw)")
    p.add_argument("--small", action="store_true", help="only the small files, not the 14.1 GB HDF5")
    p.add_argument("--verify", action="store_true", help="only verify files already on disk")
    args = p.parse_args(argv)

    names = SMALL_FILES if args.small else list(FILES)
    ok = True
    for name in names:
        path = args.dest / name
        if not args.verify:
            path = download(name, args.dest)
        if not path.exists():
            print(f"[miss] {name} not found in {args.dest}")
            ok = False
            continue
        ok &= verify(path, FILES[name])
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
