"""DR4 astrometry degraded to DR3 precision: the control of the phase 6 comparison.

Release ``dr4_dr3err`` is the DR4 halo sample with Gaussian noise added to parallax and proper
motions so that each star's errors match the median DR3 error at the same G magnitude and sky
position (level-2 HEALPix pixel, which carries the scanning-law pattern). Running the identical
pipeline on dr3, dr4_dr3err and dr4 splits the DR3 -> DR4 change into

* dr3 -> dr4_dr3err: different sources, the new reduction, same precision;
* dr4_dr3err -> dr4: precision alone, same sources.

The noise is a deterministic function of source_id, so a star gets the same perturbation in
every patch it falls in, and runs are reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .paths import DATA, RAW

CONTROL = "dr4_dr3err"
G_BIN = 0.1
G_MIN, G_MAX = 8.0, 20.6
ASTROMETRY = (("parallax", "parallax_error"), ("pmra", "pmra_error"), ("pmdec", "pmdec_error"))
CURVE_PATH = DATA / "processed" / "degrade" / "dr3_error_curves.parquet"


def data_release(release: str) -> str:
    """Release whose files hold the stars ('dr4_dr3err' -> 'dr4')."""
    return release.split("_")[0]


def error_curves(path=CURVE_PATH) -> pd.DataFrame:
    """Median DR3 astrometric errors per (level-2 pixel, G bin); cached."""
    if path.exists():
        return pd.read_parquet(path)
    import duckdb

    from .halo import chunk_range

    width = chunk_range(1)[0]
    df = duckdb.sql(f"""
        SELECT source_id // {width} AS pixel,
               CAST(FLOOR(phot_g_mean_mag / {G_BIN}) AS INTEGER) AS gbin,
               MEDIAN(parallax_error) AS parallax_error, MEDIAN(pmra_error) AS pmra_error,
               MEDIAN(pmdec_error) AS pmdec_error, COUNT(*) AS n
        FROM read_parquet('{RAW}/halo/dr3/hpx2_*.parquet')
        WHERE phot_g_mean_mag IS NOT NULL
        GROUP BY ALL ORDER BY pixel, gbin""").df()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def target_errors(source_id, g, curves: pd.DataFrame) -> pd.DataFrame:
    """DR3 error for each star: its pixel's curve, interpolated in G (sparse bins merged)."""
    from .halo import chunk_range

    pix = np.asarray(source_id) // chunk_range(1)[0]
    g = np.clip(np.nan_to_num(np.asarray(g, float), nan=G_MAX), G_MIN, G_MAX)
    out = {c: np.full(len(g), np.nan) for _, c in ASTROMETRY}
    for p in np.unique(pix):
        sel = pix == p
        cur = curves[(curves.pixel == p) & (curves.n >= 20)]
        if len(cur) < 5:  # pixel missing in DR3: all-sky curve
            cur = curves.groupby("gbin", as_index=False)[[c for _, c in ASTROMETRY]].median()
        centre = (cur.gbin.to_numpy() + 0.5) * G_BIN
        for _, c in ASTROMETRY:
            out[c][sel] = np.exp(np.interp(g[sel], centre, np.log(cur[c].to_numpy())))
    return pd.DataFrame(out)


def _gauss(source_id, salt: int) -> np.ndarray:
    """Standard normal deviates that depend only on (source_id, salt)."""
    sid = np.asarray(source_id, dtype=np.uint64)
    out = np.empty(len(sid))
    for i in range(0, len(sid), 1 << 20):  # SeedSequence-free: hash -> two uniforms -> Box-Muller
        s = sid[i:i + (1 << 20)]
        with np.errstate(over="ignore"):
            offset = np.uint64((salt * 0x632BE59BD9B4E019) % 2**64)
            h1 = s * np.uint64(0x9E3779B97F4A7C15) + offset
            h1 ^= h1 >> np.uint64(31)
            h1 *= np.uint64(0xBF58476D1CE4E5B9)
            h1 ^= h1 >> np.uint64(29)
            h2 = h1 * np.uint64(0x94D049BB133111EB)
            h2 ^= h2 >> np.uint64(32)
        u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
        u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53
        out[i:i + len(s)] = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    return out


def degrade(df: pd.DataFrame, curves: pd.DataFrame | None = None) -> pd.DataFrame:
    """Copy of a DR4 table with parallax and PM noise added up to DR3 precision.

    Stars already less precise than DR3 are left unchanged. The PM correlation is not modelled
    (the added noise is independent per component)."""
    curves = error_curves() if curves is None else curves
    target = target_errors(df.source_id, df.phot_g_mean_mag, curves)
    out = df.copy()
    for k, (val, err) in enumerate(ASTROMETRY):
        sig4 = out[err].to_numpy(np.float64)
        sig3 = np.maximum(target[err].to_numpy(), sig4)
        extra = np.sqrt(sig3**2 - sig4**2)
        out[val] = out[val].to_numpy(np.float64) + extra * _gauss(out.source_id, k + 1)
        out[err] = sig3
    return out
