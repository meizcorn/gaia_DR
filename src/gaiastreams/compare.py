"""Phase 6: DR3 vs DR4 with the identical pipeline, plus the error-degraded DR4 control.

Per known stream (STREAMFINDER members present in both samples):

* **detection**: phase 4 recall, AUC and member scores in dr3, dr4_dr3err and dr4;
* **PM width**: the intrinsic proper-motion dispersion around a smooth track, fitted by maximum
  likelihood with each star's own error, on the *same stars* in every release. Intrinsic widths
  are physical, so they should agree between releases; what changes is how many streams are
  resolved (lower bound > 0) rather than giving only an upper limit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import degrade, known
from .paths import RAW

RELEASES = ["dr3", degrade.CONTROL, "dr4"]
MIN_MEMBERS = 30
TRACK_DEG = 3
CLIP = 3.0
SIGMA_GRID = np.r_[0.0, np.geomspace(1e-3, 3.0, 400)]  # mas/yr


# --------------------------------------------------------------------------- member astrometry

def common_members() -> pd.DataFrame:
    """STREAMFINDER members with a probable DR4 match, in both halo samples; one row per star."""
    m = pd.read_parquet(known.LABELS / "streamfinder_members.parquet")
    m = m[m.in_dr3_sample & m.in_dr4_sample & m.probable_match.astype(bool)]
    m = m.dropna(subset=["dr4_source_id"]).drop_duplicates("dr3_source_id")
    return m.astype({"dr3_source_id": "int64", "dr4_source_id": "int64"}).reset_index(drop=True)


def member_astrometry(members: pd.DataFrame, release: str) -> pd.DataFrame:
    """ra, dec, pmra(_error), pmdec(_error), G of the members in ``release``, keyed by name."""
    import duckdb

    data = degrade.data_release(release)
    col = f"{data}_source_id"
    ids = members[[col, "name"]].rename(columns={col: "sid"})
    duckdb.register("ids", ids)
    df = duckdb.sql(f"""
        SELECT h.source_id, h.ra, h.dec, h.pmra, h.pmra_error, h.pmdec, h.pmdec_error,
               h.parallax, h.parallax_error, h.phot_g_mean_mag, ids.name
        FROM read_parquet('{RAW}/halo/{data}/hpx2_*.parquet') h
        JOIN ids ON h.source_id = ids.sid""").df()
    duckdb.unregister("ids")
    if release != data:
        df = degrade.degrade(df)
    return df


# --------------------------------------------------------------------------- dispersion

def stream_phi1(ra, dec) -> np.ndarray:
    """Angle (deg) along the best-fit great circle of a set of positions."""
    ra, dec = np.radians(ra), np.radians(dec)
    v = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    _, _, vt = np.linalg.svd(v, full_matrices=False)  # smallest singular vector = pole
    pole = vt[2]
    x = vt[0]
    y = np.cross(pole, x)
    return np.degrees(np.arctan2(v @ y, v @ x))


def profile_dispersion(r: np.ndarray, err: np.ndarray) -> tuple[float, float, float]:
    """ML intrinsic dispersion of residuals ``r`` with errors ``err``, and its 95% interval
    from the profile likelihood (Delta lnL = 1.92). Lower bound 0 means unresolved."""
    var = SIGMA_GRID[:, None] ** 2 + err[None, :] ** 2
    lnl = -0.5 * (r[None, :] ** 2 / var + np.log(var)).sum(axis=1)
    best = int(np.argmax(lnl))
    ok = lnl > lnl[best] - 1.92
    return float(SIGMA_GRID[best]), float(SIGMA_GRID[ok].min()), float(SIGMA_GRID[ok].max())


def stream_dispersion(df: pd.DataFrame) -> dict:
    """Track (cubic in phi1 per PM component) fitted with iterative clipping, then the
    intrinsic dispersion of each component's residuals; returns the mean of the two."""
    phi1 = stream_phi1(df.ra.to_numpy(), df.dec.to_numpy())
    keep = np.ones(len(df), bool)
    out = {"n": len(df)}
    for _ in range(5):
        res, errs = {}, {}
        for c in ("pmra", "pmdec"):
            y, e = df[c].to_numpy(), df[f"{c}_error"].to_numpy()
            coef = np.polyfit(phi1[keep], y[keep], TRACK_DEG, w=1 / np.hypot(e[keep], 0.1))
            res[c], errs[c] = y - np.polyval(coef, phi1), e
        s = {c: profile_dispersion(res[c][keep], errs[c][keep])[0] for c in res}
        new = np.all([np.abs(res[c]) < CLIP * np.hypot(s[c], errs[c]) for c in res], axis=0)
        if (new == keep).all():
            break
        keep = new
    for c in res:
        best, lo, hi = profile_dispersion(res[c][keep], errs[c][keep])
        out |= {f"sig_{c}": best, f"lo_{c}": lo, f"hi_{c}": hi,
                f"obs_{c}": float(1.4826 * np.median(np.abs(res[c][keep]))),
                f"err_{c}": float(np.median(errs[c][keep]))}
    out["n_used"] = int(keep.sum())
    out["sigma"] = (out["sig_pmra"] + out["sig_pmdec"]) / 2
    out["resolved"] = bool(min(out["lo_pmra"], out["lo_pmdec"]) > 0)
    out["median_err"] = (out["err_pmra"] + out["err_pmdec"]) / 2
    out["obs"] = (out["obs_pmra"] + out["obs_pmdec"]) / 2
    return out


def pm_widths(members: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (stream, release) for streams with >= MIN_MEMBERS common members."""
    members = common_members() if members is None else members
    counts = members.name.value_counts()
    members = members[members.name.isin(counts[counts >= MIN_MEMBERS].index)]
    rows = []
    for r in RELEASES:
        ast = member_astrometry(members, r)
        for name, s in ast.groupby("name"):
            if len(s) >= MIN_MEMBERS:
                rows.append({"stream": name, "release": r, **stream_dispersion(s)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- IoM stability

def iom_stability(root=None) -> tuple[pd.DataFrame, int]:
    """Stars in both 6D halo samples: of those in a significant DR3 cluster, the fraction in a
    significant DR4 cluster of the same region, and vice versa. Stars are matched on identical
    source_id (98.7% of STREAMFINDER members kept their id in DR4)."""
    from .paths import DATA

    base = root or DATA / "processed" / "iom"
    cols = ["source_id", "significant", "region", "cluster"]
    s3 = pd.read_parquet(base / "dr3" / "halo6d.parquet", columns=cols)
    s4 = pd.read_parquet(base / "dr4" / "halo6d.parquet", columns=cols)
    j = s3.merge(s4, on="source_id", suffixes=("_3", "_4"))
    rows = []
    for region in sorted(set(j.region_3.dropna()) | set(j.region_4.dropna())):
        a = j[j.significant_3 & (j.region_3 == region)]
        b = j[j.significant_4 & (j.region_4 == region)]
        rows.append({
            "region": region,
            "in DR3 clusters": len(a),
            "of which in DR4 clusters": (f"{(a.significant_4 & (a.region_4 == region)).mean():.0%}"
                                         if len(a) else "–"),
            "in DR4 clusters": len(b),
            "of which in DR3 clusters": (f"{(b.significant_3 & (b.region_3 == region)).mean():.0%}"
                                         if len(b) else "–")})
    return pd.DataFrame(rows), len(j)
