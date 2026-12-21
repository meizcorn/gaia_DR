"""Phase 4: from per-star anomaly scores to stream candidates, and recall on known streams.

Stars scoring above ``Z_MIN`` in any patch are clustered over the whole sky with DBSCAN in
(position, proper motion), scaled so that one unit is ``SKY_SCALE`` deg on the sky and
``PM_SCALE`` mas/yr in each PM component. Positions are 3D unit vectors (chord ~ angle), so
clusters cross patch boundaries without special handling. Each cluster is described by its
size, its extent along and across its principal sky axis, and its PM; elongated clusters are
stream candidates, compact ones are clusters or dwarf galaxies.

Candidates are matched to the phase 3 labels (STREAMFINDER members and galstreams footprints)
to measure recall; unmatched elongated candidates are the input to vetting in phase 7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import anomaly, known
from .degrade import data_release

Z_MIN = 4.0
SKY_SCALE = 0.75     # deg
PM_SCALE = 0.75      # mas/yr
EPS = 1.0
MIN_SAMPLES = 5
MIN_STARS = 10       # clusters smaller than this are dropped
STREAM_LENGTH = 2.0  # deg; elongated = length >= STREAM_LENGTH and length >= 3 * width
MATCH_MIN = 5        # members / footprint stars needed to match a candidate to a known stream
FOOT_DPM = 1.5       # mas/yr; footprint stars count for matching only within this PM offset


def load_scores(release: str, z_min: float = Z_MIN, root=None) -> pd.DataFrame:
    base = (root or anomaly.OUT) / release / "hi"
    df = pd.concat([pd.read_parquet(p) for p in sorted(base.glob("*.parquet"))],
                   ignore_index=True)
    return df[df.z > z_min].reset_index(drop=True)


def load_all_z(release: str, root=None) -> pd.DataFrame:
    base = (root or anomaly.OUT) / release / "z"
    return pd.concat([pd.read_parquet(p) for p in sorted(base.glob("*.parquet"))],
                     ignore_index=True)


def _unit(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def cluster(df: pd.DataFrame) -> np.ndarray:
    """DBSCAN labels (-1 = noise) for anomalous stars."""
    from sklearn.cluster import DBSCAN

    x = np.hstack([_unit(df.ra, df.dec) * np.degrees(1) / SKY_SCALE,
                   df[["pmra", "pmdec"]].to_numpy(np.float64) / PM_SCALE])
    return DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(x)


def describe(df: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """One row per cluster: size, centre, sky length/width (deg), PM centre and spread."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    rows = []
    for k in np.unique(labels[labels >= 0]):
        s = df[labels == k]
        if len(s) < MIN_STARS:
            continue
        v = _unit(s.ra, s.dec).mean(axis=0)
        centre = SkyCoord(*v, representation_type="cartesian").spherical
        c0 = SkyCoord(centre.lon, centre.lat)
        loc = SkyCoord(s.ra.to_numpy() * u.deg, s.dec.to_numpy() * u.deg).transform_to(
            c0.skyoffset_frame())
        xy = np.column_stack([loc.lon.wrap_at(180 * u.deg).deg, loc.lat.deg])
        evals, evecs = np.linalg.eigh(np.cov(xy.T))
        along = xy @ evecs[:, 1]
        across = xy @ evecs[:, 0]
        length = float(np.percentile(along, 97.5) - np.percentile(along, 2.5))
        width = float(2 * across.std())
        rows.append({"cluster": int(k), "n": len(s), "ra": c0.ra.deg, "dec": c0.dec.deg,
                     "l": c0.galactic.l.deg, "b": c0.galactic.b.deg,
                     "length": length, "width": width,
                     "pmra": s.pmra.median(), "pmdec": s.pmdec.median(),
                     "pm_spread": float(np.hypot(s.pmra.std(), s.pmdec.std())),
                     "g_median": s.phot_g_mean_mag.median(), "z_median": s.z.median()})
    out = pd.DataFrame(rows)
    if len(out):
        out["elongated"] = (out.length >= STREAM_LENGTH) & (out.length >= 3 * out.width)
    return out


def match_known(df: pd.DataFrame, labels: np.ndarray, cands: pd.DataFrame, release: str,
                members: pd.DataFrame, footprint: pd.DataFrame) -> pd.DataFrame:
    """Add the best-matching STREAMFINDER stream and galstreams track to each candidate."""
    col = f"{data_release(release)}_source_id"
    mem = (members.dropna(subset=[col]).drop_duplicates(col)
           .assign(source_id=lambda d: d[col].astype("int64"))[["source_id", "name"]])
    foot = footprint[footprint.dpm.isna() | (footprint.dpm < FOOT_DPM)][["source_id", "stream"]]
    star = pd.DataFrame({"source_id": df.source_id.to_numpy(), "cluster": labels})
    star = star[star.cluster.isin(cands.cluster)]
    out = cands.copy()
    for key, tab, name in (("sf", mem, "name"), ("track", foot, "stream")):
        hit = star.merge(tab, on="source_id")
        best = (hit.groupby(["cluster", name], observed=True).size().rename("k").reset_index()
                .sort_values("k", ascending=False).drop_duplicates("cluster"))
        best = best[best.k >= MATCH_MIN].set_index("cluster")
        out[f"{key}_match"] = out.cluster.map(best[name]).astype(object)
        out[f"{key}_stars"] = out.cluster.map(best.k).fillna(0).astype(int)
    out["known"] = out.sf_match.notna() | out.track_match.notna()
    out["match"] = out.sf_match.fillna(out.track_match)
    return out


def stream_recall(release: str, members: pd.DataFrame, zall: pd.DataFrame,
                  df: pd.DataFrame, labels: np.ndarray, min_members: int = 10) -> pd.DataFrame:
    """Per STREAMFINDER stream with >= min_members in the sample: star-level recall at Z_MIN,
    AUC of z (members vs all stars), and whether a candidate holds >= MATCH_MIN members."""
    from sklearn.metrics import roc_auc_score

    col = f"{data_release(release)}_source_id"
    mem = members[members[f"in_{data_release(release)}_sample"]].dropna(subset=[col])
    z = zall.set_index("source_id").z
    z = z[~z.index.duplicated()]
    zz = np.nan_to_num(z.to_numpy(), neginf=-10.0)
    rng = np.random.default_rng(0)
    bg = rng.choice(len(zz), min(len(zz), 2_000_000), replace=False)
    star = pd.Series(labels, index=df.source_id.to_numpy())
    star = star[~star.index.duplicated()]
    rows = []
    for name, m in mem.groupby("name"):
        ids = m[col].astype("int64")
        scored = ids[ids.isin(z.index)]
        if len(scored) < min_members:
            continue
        zm = np.nan_to_num(z.loc[scored].to_numpy(), neginf=-10.0)
        y = np.r_[np.ones(len(zm)), np.zeros(len(bg))]
        lab = star.reindex(scored).dropna()
        lab = lab[lab >= 0]
        best = int(lab.value_counts().iloc[0]) if len(lab) else 0
        rows.append({"stream": name, "members_scored": len(scored),
                     "recall_z": float(np.mean(zm > Z_MIN)),
                     "auc": float(roc_auc_score(y, np.r_[zm, zz[bg]])),
                     "best_candidate_members": best, "detected": best >= MATCH_MIN})
    return pd.DataFrame(rows).sort_values("members_scored", ascending=False)


MC_MARGIN = 6.0      # deg beyond the Magellanic mask flagged as "Magellanic periphery"
SGR_DIST = 10.0      # deg from the Sagittarius track (its ~6 deg width exceeds the footprint cap)
SGR_DPM = 1.0        # mas/yr


def flag_context(cands: pd.DataFrame, tracks: list | None = None) -> pd.DataFrame:
    """Note candidates explained by the Magellanic periphery or the wide Sagittarius stream."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    out = cands.copy()
    if not len(out):
        return out
    c = SkyCoord(out.ra.to_numpy() * u.deg, out.dec.to_numpy() * u.deg)
    notes = np.full(len(out), "", dtype=object)
    for (r0, d0), radius in anomaly.MASKS:
        near = c.separation(SkyCoord(r0 * u.deg, d0 * u.deg)).deg < radius + MC_MARGIN
        notes[near] = "Magellanic periphery"
    tracks = tracks or known.load_tracks()
    sgr = next(t for t in tracks if t.stream == "Sagittarius")
    _, dphi2, dpm = sgr.offsets(out.ra.to_numpy(), out.dec.to_numpy(), out.pmra.to_numpy(),
                                out.pmdec.to_numpy())
    on_sgr = (np.abs(dphi2) < SGR_DIST) & (dpm < SGR_DPM) & (notes == "")
    notes[on_sgr] = "Sagittarius (outside capped footprint)"
    out["note"] = notes
    return out


def run(release: str, members: pd.DataFrame | None = None):
    """Candidates and recall for one release."""
    if members is None:
        members = pd.read_parquet(known.LABELS / "streamfinder_members.parquet")
    footprint = pd.read_parquet(known.LABELS / f"footprint_{data_release(release)}.parquet",
                                columns=["source_id", "stream", "dpm"])
    df = load_scores(release)
    labels = cluster(df)
    cands = match_known(df, labels, describe(df, labels), release, members, footprint)
    cands = flag_context(cands)
    recall = stream_recall(release, members, load_all_z(release), df, labels)
    return df, labels, cands, recall
