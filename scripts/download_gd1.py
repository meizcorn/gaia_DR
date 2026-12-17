"""Download the GD-1 strip (phase 1) from one Gaia release. Resumable.

    python scripts/download_gd1.py dr3
    python scripts/download_gd1.py dr4
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaiastreams import gd1  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release", choices=sorted(gd1.TABLE))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("astroquery", "astropy"):
        logging.getLogger(name).setLevel(logging.WARNING)
    gd1.download(args.release, overwrite=args.overwrite)
    df = gd1.load(args.release)
    print(f"{args.release}: {len(df):,} unique stars inside the strip")


if __name__ == "__main__":
    main()
