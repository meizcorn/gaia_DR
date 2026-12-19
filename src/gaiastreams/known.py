"""Phase 3: per-star "known stream" labels for validating the search.

Two independent label sets:

* **Members** -- the STREAMFINDER catalogue of 24,540 Gaia DR3 stars in 87 streams (Ibata et al.
  2024, ApJ 967, 89, machine-readable Table 1). DR3 ids are mapped to DR4 through the archive's
  ``gaiadr4.dr3_neighbourhood`` table. Each STREAMFINDER stream id is named by the ``galstreams``
  track that contains most of its members.
* **Footprints** -- every halo-sample star within a half-width of a ``galstreams`` track (141
  default tracks, Mateu 2023) and within FOOTPRINT_MAX_DPM of its proper motion, with its
  offset from the track on the sky (``dphi2``) and in proper motion (``dpm``). A footprint is a
  sky region, not a membership claim: most stars in it are field stars. It marks where a method
  *should* find signal, independent of STREAMFINDER.

All footprint work is one pass over the halo chunks: level-6 HEALPix pixels touched by each
track are precomputed, and only stars in those pixels are transformed into stream frames.
"""

from __future__ import annotations

import logging
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive, halo
from .paths import DATA, RAW

log = logging.getLogger(__name__)

SF_URL = ("https://content.cld.iop.org/journals/0004-637X/967/2/89/revision1/"
          "apjad382dt1_mrt.txt")
SF_PATH = RAW / "known" / "streamfinder_ibata2024_t1.txt"
LABELS = DATA / "processed" / "labels"

PIX_LEVEL = 6                    # ~0.84 deg pixels for the footprint prefilter
HALF_WIDTH_MIN = 1.0             # deg; footprint half-width = clip(2 * width_phi2, MIN, MAX)
HALF_WIDTH_MAX = 3.0
DEFAULT_WIDTH = 0.5              # deg, for tracks with no published width
FOOTPRINT_MAX_DPM = 3.0          # mas/yr; footprint stars further from the track PM are dropped
NAME_MIN_FRACTION = 0.5          # members inside a track needed to name a STREAMFINDER stream
NAME_MAX_DPM = 2.0               # mas/yr; a member must also match the track PM, if it has one


# --------------------------------------------------------------------------- galstreams tracks

def _galstreams():
    # galstreams 1.2 writes ints into string columns, which pandas 3's default str dtype refuses
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pd.set_option("future.infer_string", False)
    try:
        import galstreams

        return galstreams.MWStreams(verbose=False, implement_Off=False)
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pd.set_option("future.infer_string", True)


@dataclass
class Track:
    """A stream track sampled along phi1 in its own great-circle frame."""

    name: str          # galstreams TrackName, e.g. "GD-1-I21"
    stream: str        # stream name, e.g. "GD-1"
    frame: object      # gala GreatCircleICRSFrame of the track
    phi1: np.ndarray   # deg, increasing
    phi2: np.ndarray
    pmra: np.ndarray | None   # mas/yr along the track, None if the track has no PM
    pmdec: np.ndarray | None
    half_width: float  # deg

    def offsets(self, ra: np.ndarray, dec: np.ndarray, pmra: np.ndarray, pmdec: np.ndarray):
        """phi1, dphi2 (deg) and |dPM| (mas/yr, NaN without a PM track) of stars from the track."""
        import astropy.units as u
        from astropy.coordinates import SkyCoord

        f = SkyCoord(ra=ra * u.deg, dec=dec * u.deg).transform_to(self.frame)
        phi1 = f.phi1.wrap_at(180 * u.deg).deg
        phi2 = f.phi2.deg
        inside = (phi1 >= self.phi1[0]) & (phi1 <= self.phi1[-1])
        dphi2 = np.where(inside, phi2 - np.interp(phi1, self.phi1, self.phi2), np.inf)
        if self.pmra is None:
            dpm = np.full(len(ra), np.nan)
        else:
            dpm = np.hypot(pmra - np.interp(phi1, self.phi1, self.pmra),
                           pmdec - np.interp(phi1, self.phi1, self.pmdec))
        return phi1, dphi2, dpm


def half_width(width_phi2: float) -> float:
    w = width_phi2 if np.isfinite(width_phi2) and width_phi2 > 0 else DEFAULT_WIDTH
    return float(np.clip(2 * w, HALF_WIDTH_MIN, HALF_WIDTH_MAX))


def load_tracks(step: float = 0.1) -> list[Track]:
    """The default ("On") galstreams tracks, resampled every ``step`` deg in phi1."""
    import astropy.units as u

    mws = _galstreams()
    summary = mws.summary
    tracks = []
    for name in summary.index[summary.On]:
        t = mws[name]
        row = summary.loc[name]
        f = t.track.transform_to(t.stream_frame)
        phi1 = f.phi1.wrap_at(180 * u.deg).deg
        order = np.argsort(phi1)
        phi1 = phi1[order]
        grid = np.arange(phi1[0], phi1[-1] + step / 2, step)
        tmp = Track(name, row.Name, t.stream_frame, grid, np.interp(grid, phi1, f.phi2.deg[order]),
                    None, None, half_width(row.width_phi2))
        if bool(row.has_pm):
            tmp.pmra = np.interp(grid, phi1, t.track.pm_ra_cosdec.value[order])
            tmp.pmdec = np.interp(grid, phi1, t.track.pm_dec.value[order])
        tracks.append(tmp)
    return tracks


def track_pixels(track: Track, level: int = PIX_LEVEL) -> np.ndarray:
    """Nested level-``level`` pixels within half-width (+ one pixel) of the track."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy_healpix import HEALPix

    hp = HEALPix(nside=2**level, order="nested", frame="icrs")
    pad = hp.pixel_resolution.to_value(u.deg)
    n = max(2, int(np.ptp(track.phi1) / 0.25))
    phi1 = np.linspace(track.phi1[0], track.phi1[-1], n)
    phi2 = np.interp(phi1, track.phi1, track.phi2)
    c = SkyCoord(phi1=phi1 * u.deg, phi2=phi2 * u.deg, frame=track.frame).icrs
    pix = set()
    for ra, dec in zip(c.ra.deg, c.dec.deg, strict=True):
        pix.update(hp.cone_search_lonlat(ra * u.deg, dec * u.deg,
                                         (track.half_width + pad) * u.deg).tolist())
    return np.array(sorted(pix), dtype=np.int64)


# --------------------------------------------------------------------------- footprint labels

def _footprint_chunk(path: Path, tracks: list[Track], pix: dict[str, np.ndarray]) -> pd.DataFrame:
    import pyarrow.parquet as pq

    df = pq.read_table(path, columns=["source_id", "ra", "dec", "pmra", "pmdec"]).to_pandas()
    star_pix = df.source_id.to_numpy() // (2**35 * 4 ** (12 - PIX_LEVEL))
    out = []
    for t in tracks:
        sel = np.isin(star_pix, pix[t.name])
        if not sel.any():
            continue
        s = df[sel]
        phi1, dphi2, dpm = t.offsets(s.ra.to_numpy(), s.dec.to_numpy(),
                                     s.pmra.to_numpy(np.float64), s.pmdec.to_numpy(np.float64))
        keep = (np.abs(dphi2) < t.half_width) & ~(dpm >= FOOTPRINT_MAX_DPM)  # NaN dpm kept
        if keep.any():
            out.append(pd.DataFrame({
                "source_id": s.source_id.to_numpy()[keep], "track": t.name, "stream": t.stream,
                "phi1": phi1[keep].astype("float32"), "dphi2": dphi2[keep].astype("float32"),
                "dpm": dpm[keep].astype("float32")}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def footprint_labels(release: str, tracks: list[Track] | None = None,
                     workers: int = 6) -> pd.DataFrame:
    """Halo-sample stars inside any galstreams footprint (one row per star and track).

    Stars more than FOOTPRINT_MAX_DPM from a track's proper motion are left out (they are field
    stars for any PM-based method); tracks without proper motions keep every footprint star.
    """
    tracks = tracks or load_tracks()
    pix = {t.name: track_pixels(t) for t in tracks}
    files = sorted((RAW / "halo" / release).glob(f"hpx{halo.LEVEL}_*.parquet"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_footprint_chunk, files, [tracks] * len(files),
                              [pix] * len(files)))
    out = pd.concat([p for p in parts if len(p)], ignore_index=True)
    out["track"] = out.track.astype("category")
    out["stream"] = out.stream.astype("category")
    return out


# --------------------------------------------------------------------------- STREAMFINDER members

def download_streamfinder(path: Path = SF_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(SF_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.with_suffix(".tmp").write_bytes(r.read())
        path.with_suffix(".tmp").rename(path)
    return path


def load_streamfinder(path: Path = SF_PATH) -> pd.DataFrame:
    from astropy.io import ascii

    t = ascii.read(download_streamfinder(path), format="mrt").to_pandas()
    t = t.rename(columns={"Gaia": "dr3_source_id", "RAdeg": "ra", "DEdeg": "dec", "pmRA": "pmra",
                          "pmDE": "pmdec", "Gmag": "g0", "(B-R)": "bp_rp0", "VHel": "vhel",
                          "e_VHel": "e_vhel", "r_VHel": "vhel_source", "Stream": "sf_id"})
    t.loc[t.e_vhel >= 300, ["vhel", "e_vhel"]] = np.nan
    return t


def name_streams(members: pd.DataFrame, tracks: list[Track]) -> pd.DataFrame:
    """Name each STREAMFINDER stream after the galstreams track holding most of its members.

    A member counts as inside a track if it is within the footprint and, for tracks with proper
    motions, within NAME_MAX_DPM of the track PM. Returns one row per ``sf_id`` with the best
    track, that fraction, and ``name`` (the stream name, or ``SF-<id>`` if no track holds at least
    NAME_MIN_FRACTION of the members).
    """
    rows = []
    for sf_id, m in members.groupby("sf_id"):
        best = (None, 0.0, np.nan)
        for t in tracks:
            _, dphi2, dpm = t.offsets(m.ra.to_numpy(), m.dec.to_numpy(),
                                      m.pmra.to_numpy(), m.pmdec.to_numpy())
            on = np.abs(dphi2) < t.half_width
            if t.pmra is not None:
                on &= dpm < NAME_MAX_DPM
            frac = float(np.mean(on))
            if frac > best[1]:
                best = (t, frac, float(np.median(dpm[on])) if t.pmra is not None else np.nan)
        t, frac, dpm = best
        named = t is not None and frac >= NAME_MIN_FRACTION
        rows.append({"sf_id": sf_id, "n_members": len(m),
                     "track": t.name if t else None, "fraction_in_track": round(frac, 3),
                     "median_dpm": dpm,
                     "name": t.stream if named else f"SF-{sf_id}"})
    names = pd.DataFrame(rows)
    # two STREAMFINDER ids can land on the same track (e.g. a stream and its extension)
    dup = names.name.duplicated(keep=False) & ~names.name.str.startswith("SF-")
    names.loc[dup, "name"] = names[dup].name + " (SF-" + names[dup].sf_id.astype(str) + ")"
    return names


def dr3_to_dr4(dr3_ids: np.ndarray) -> pd.DataFrame:
    """DR4 counterparts of DR3 sources from ``gaiadr4.dr3_neighbourhood`` (archive upload)."""
    from astropy.table import Table

    up = Table({"dr3_source_id": np.asarray(dr3_ids, dtype=np.int64)})
    adql = ("SELECT n.dr3_source_id, n.source_id AS dr4_source_id, n.angular_distance, "
            "n.magnitude_difference, n.probable_match FROM gaiadr4.dr3_neighbourhood AS n "
            "JOIN tap_upload.ids AS u ON n.dr3_source_id = u.dr3_source_id")
    df = archive.query(adql, name="sf_dr3_to_dr4", upload=up, upload_name="ids").to_pandas()
    df.columns = [c.lower() for c in df.columns]
    return df


def best_dr4_match(nb: pd.DataFrame) -> pd.DataFrame:
    """One DR4 id per DR3 id: the probable match, else the nearest neighbour."""
    nb = nb.assign(_pm=nb.probable_match.astype(bool))
    nb = nb.sort_values(["dr3_source_id", "_pm", "angular_distance"],
                        ascending=[True, False, True])
    return nb.drop_duplicates("dr3_source_id").drop(columns="_pm")


def member_labels(tracks: list[Track] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """STREAMFINDER members with DR4 ids, stream names and halo-sample flags."""
    import duckdb

    tracks = tracks or load_tracks()
    sf = load_streamfinder()
    names = name_streams(sf, tracks)
    sf = sf.merge(names[["sf_id", "name"]], on="sf_id")
    nb = best_dr4_match(dr3_to_dr4(sf.dr3_source_id.unique()))
    sf = sf.merge(nb[["dr3_source_id", "dr4_source_id", "angular_distance", "probable_match"]],
                  on="dr3_source_id", how="left")
    for rel, col in (("dr3", "dr3_source_id"), ("dr4", "dr4_source_id")):
        ids = pd.DataFrame({"source_id": sf[col].dropna().astype("int64").unique()})
        duckdb.register("ids", ids)
        hit = duckdb.sql(
            f"SELECT h.source_id FROM read_parquet('{RAW}/halo/{rel}/hpx{halo.LEVEL}_*.parquet') h "
            "JOIN ids USING (source_id)").df().source_id
        duckdb.unregister("ids")
        sf[f"in_{rel}_sample"] = sf[col].isin(hit)
    return sf, names
