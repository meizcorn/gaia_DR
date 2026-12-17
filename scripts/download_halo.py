"""Download the phase-2 halo sample (|b| > 30 deg) from one Gaia release. Resumable.

    python scripts/download_halo.py dr3 --workers 2
    python scripts/download_halo.py dr4 --workers 2

The archive allows 5 active async jobs per account, so keep the total workers across both
releases at 4 or fewer.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaiastreams import halo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release", choices=sorted(halo.TABLE))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("astroquery", "astropy"):
        logging.getLogger(name).setLevel(logging.WARNING)
    halo.download(args.release, workers=args.workers, overwrite=args.overwrite)
    n = halo.catalogue(args.release).count("*").fetchone()[0]
    print(f"{args.release}: {n:,} halo stars")


if __name__ == "__main__":
    main()
