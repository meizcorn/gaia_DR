"""Phase 2: the high-latitude halo sample from DR3 and DR4, chunked by HEALPix.

Gaia source_ids encode the level-12 nested HEALPix pixel of the source (source_id // 2**35) in
both DR3 and DR4, so a coarse pixel is a contiguous source_id range and each chunk is an
index-range query (~25 s server time instead of minutes for a polygon scan).

Chunks are the level-2 pixels (nside 4, ~215 deg^2) that touch |b| > 30 deg (124 of 192). Each is
one async job written to its own Parquet file and skipped on rerun. Cuts are those of the GD-1
field, so phase 1 and phase 2 data are interchangeable.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import archive
from .gd1 import G_MAX, PLX_MAX, RELEASE_COLUMNS, RUWE_MAX, TABLE
from .paths import RAW

log = logging.getLogger(__name__)

LEVEL = 2
B_MIN = 30.0
_IDS_PER_L12 = 2**35


def chunk_range(pixel: int, level: int = LEVEL) -> tuple[int, int]:
    """Inclusive source_id range of a nested HEALPix pixel at ``level``."""
    width = _IDS_PER_L12 * 4 ** (12 - level)
    return pixel * width, (pixel + 1) * width - 1


def halo_pixels(level: int = LEVEL, b_min: float = B_MIN) -> list[int]:
    """Nested pixels whose boundary reaches |b| > b_min."""
    from astropy_healpix import HEALPix

    hp = HEALPix(nside=2**level, order="nested", frame="icrs")
    pix = np.arange(hp.npix)
    b = hp.boundaries_skycoord(pix, step=8).galactic.b.deg
    return [int(p) for p in pix[np.abs(b).max(axis=1) > b_min]]


def adql(release: str, pixel: int) -> str:
    lo, hi = chunk_range(pixel)
    return (
        f"SELECT {', '.join(RELEASE_COLUMNS[release])} FROM {TABLE[release]} "
        f"WHERE source_id BETWEEN {lo} AND {hi} AND ABS(b) > {B_MIN} "
        f"AND phot_g_mean_mag < {G_MAX} AND parallax < {PLX_MAX} AND ruwe < {RUWE_MAX} "
        "AND pmra IS NOT NULL "
        "AND phot_bp_mean_mag IS NOT NULL AND phot_rp_mean_mag IS NOT NULL"
    )


def chunk_path(release: str, pixel: int, root: Path = RAW) -> Path:
    return root / "halo" / release / f"hpx{LEVEL}_{pixel:03d}.parquet"


def _fetch(release: str, pixel: int, root: Path) -> tuple[int, int]:
    n = archive.query_to_parquet(adql(release, pixel), chunk_path(release, pixel, root),
                                 name=f"halo_{release}_{pixel}", downcast=True)
    return pixel, n


def download(release: str, workers: int = 2, overwrite: bool = False,
             root: Path = RAW) -> None:
    todo = [p for p in halo_pixels()
            if overwrite or not chunk_path(release, p, root).exists()]
    log.info("%s: %d chunks to fetch with %d workers", release, len(todo), workers)
    failed = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch, release, p, root): p for p in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            try:
                _, n = fut.result()
                log.info("%s pixel %3d: %9d rows  (%d/%d)", release, p, n, i, len(todo))
            except Exception as exc:  # noqa: BLE001 - keep going, rerun picks it up
                failed.append(p)
                log.error("%s pixel %3d failed: %s: %s", release, p, type(exc).__name__, exc)
    if failed:
        raise RuntimeError(f"{release}: {len(failed)} chunks failed {failed}; rerun to resume")


def catalogue(release: str, root: Path = RAW):
    """DuckDB relation over all downloaded chunks of one release (lazy, out-of-core)."""
    import duckdb

    pattern = root / "halo" / release / f"hpx{LEVEL}_*.parquet"
    return duckdb.read_parquet(str(pattern))


def count(release: str, root: Path = RAW) -> int:
    import duckdb

    pattern = root / "halo" / release / f"hpx{LEVEL}_*.parquet"
    return duckdb.sql(f"SELECT COUNT(*) FROM read_parquet('{pattern}')").fetchall()[0][0]
