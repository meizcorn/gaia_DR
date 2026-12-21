"""Phase 4: score every halo patch of one release with the PM anomaly method. Resumable.

    python scripts/run_anomaly.py dr4 --workers 3
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gaiastreams import anomaly  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release", choices=["dr3", "dr4", "dr4_dr3err"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    anomaly.run(args.release, workers=args.workers, threads=args.threads)


if __name__ == "__main__":
    main()
