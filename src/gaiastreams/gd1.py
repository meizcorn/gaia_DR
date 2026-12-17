"""GD-1 development field: query the stream strip from DR3 and DR4 in identical cuts.

The strip phi1 in [-100, 20] deg, phi2 in [-8, 6] deg (Koposov+2010 frame) is split into 5-deg
segments in phi1 (near phi1 = -100 the strip reaches |b| ~ 8 deg and a segment holds
~1-2 M stars). Each segment is a spherical polygon in ICRS (vertices every 2.5 deg along its
edges, so the great-circle edges follow the small-circle phi2 boundaries to < 0.03 deg) and is
fetched as one async job, written to its own Parquet file, and skipped on rerun.
"""

from __future__ import annotations

import logging
from pathlib import Path

import astropy.coordinates as coord
import astropy.units as u
import gala.coordinates as gc
import numpy as np
import pandas as pd

from . import archive
from .paths import RAW

log = logging.getLogger(__name__)

PHI1 = (-100.0, 20.0)
PHI2 = (-8.0, 6.0)
SEG = 5.0

# Server-side cuts, identical for both releases (the halo cuts of phase 2).
G_MAX = 20.5
PLX_MAX = 1.0  # mas, raw catalogue parallax; refined client-side after bias correction
RUWE_MAX = 1.4

COMMON = [
    "source_id", "ra", "dec", "l", "b",
    "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
    "pmra_pmdec_corr", "ruwe",
    "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
    "radial_velocity", "radial_velocity_error",
    "nu_eff_used_in_astrometry", "pseudocolour", "ecl_lat",
]
RELEASE_COLUMNS = {
    "dr3": COMMON + ["astrometric_params_solved", "phot_bp_rp_excess_factor"],
    "dr4": COMMON + ["astrometric_params", "tentative_parallax_bias", "unreliable_astrometry"],
}
TABLE = {"dr3": "gaiadr3.gaia_source", "dr4": "gaiadr4.gaia_source"}


def segments() -> list[tuple[float, float]]:
    edges = np.arange(PHI1[0], PHI1[1] + SEG / 2, SEG)
    return [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def polygon(phi1_lo: float, phi1_hi: float, step: float = 2.5) -> list[tuple[float, float]]:
    """ICRS (ra, dec) vertices of one segment, counter-clockwise on the sky."""
    along = np.arange(phi1_lo, phi1_hi + step / 2, step)
    phi1 = np.concatenate([along, along[::-1]])
    phi2 = np.concatenate([np.full(len(along), PHI2[0]), np.full(len(along), PHI2[1])])
    icrs = coord.SkyCoord(phi1=phi1 * u.deg, phi2=phi2 * u.deg, frame=gc.GD1Koposov10).icrs
    return list(zip(icrs.ra.deg.round(6), icrs.dec.deg.round(6), strict=True))


def adql(release: str, phi1_lo: float, phi1_hi: float, count: bool = False) -> str:
    verts = ", ".join(f"{ra}, {dec}" for ra, dec in polygon(phi1_lo, phi1_hi))
    select = "COUNT(*) AS n" if count else ", ".join(RELEASE_COLUMNS[release])
    return (
        f"SELECT {select} FROM {TABLE[release]} "
        f"WHERE 1 = CONTAINS(POINT('ICRS', ra, dec), POLYGON('ICRS', {verts})) "
        f"AND phot_g_mean_mag < {G_MAX} AND parallax < {PLX_MAX} AND ruwe < {RUWE_MAX} "
        "AND pmra IS NOT NULL "
        "AND phot_bp_mean_mag IS NOT NULL AND phot_rp_mean_mag IS NOT NULL"
    )


def seg_path(release: str, phi1_lo: float, root: Path = RAW) -> Path:
    return root / "gd1" / release / f"phi1_{phi1_lo:+04.0f}.parquet"


def download(release: str, overwrite: bool = False, root: Path = RAW) -> list[Path]:
    paths = []
    for lo, hi in segments():
        path = seg_path(release, lo, root)
        paths.append(path)
        if path.exists() and not overwrite:
            continue
        log.info("%s phi1 [%+.0f, %+.0f): querying", release, lo, hi)
        table = archive.query(adql(release, lo, hi), name=f"gd1_{release}_{lo:+.0f}")
        df = table.to_pandas()
        df.columns = [c.lower() for c in df.columns]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.rename(path)
        log.info("%s phi1 [%+.0f, %+.0f): %d rows", release, lo, hi, len(df))
    return paths


def load(release: str, root: Path = RAW) -> pd.DataFrame:
    """All segments, de-duplicated (polygons share edges), clipped to the exact strip."""
    files = sorted((root / "gd1" / release).glob("phi1_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no GD-1 segments for {release}; run scripts/download_gd1.py")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.drop_duplicates("source_id").reset_index(drop=True)
    df = add_stream_frame(df)
    inside = df.phi1.between(*PHI1) & df.phi2.between(*PHI2)
    return df[inside].reset_index(drop=True)


def add_stream_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Add phi1, phi2 and proper motions in the GD-1 frame (not reflex-corrected)."""
    c = coord.SkyCoord(
        ra=df.ra.to_numpy() * u.deg, dec=df.dec.to_numpy() * u.deg,
        pm_ra_cosdec=df.pmra.to_numpy() * u.mas / u.yr, pm_dec=df.pmdec.to_numpy() * u.mas / u.yr,
    ).transform_to(gc.GD1Koposov10)
    out = df.copy()
    out["phi1"] = c.phi1.wrap_at(180 * u.deg).deg
    out["phi2"] = c.phi2.deg
    out["pm_phi1"] = c.pm_phi1_cosphi2.to_value(u.mas / u.yr)
    out["pm_phi2"] = c.pm_phi2.to_value(u.mas / u.yr)
    return out
