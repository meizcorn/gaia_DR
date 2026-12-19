"""Phase 3: build the known-stream label sets and their summary (docs/labels.md).

    python scripts/build_labels.py

Writes, under data/processed/labels/:
  streamfinder_members.parquet   STREAMFINDER DR3 members with DR4 ids, names, sample flags
  streamfinder_names.parquet     STREAMFINDER stream id -> galstreams track / name
  footprint_<release>.parquet    halo stars inside galstreams footprints (star x track rows)
The member cross-match needs the Gaia archive (one upload query); footprints are local.
"""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import astropy.units as u  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.coordinates import SkyCoord  # noqa: E402

from gaiastreams import known  # noqa: E402

RELEASES = ["dr3", "dr4"]
IMG = ROOT / "docs" / "img"
SHOW = ["GD-1", "Pal5", "Orphan-Chenab", "Jhelum-b", "Ylgr", "NGC3201-Gjoll"]


def build():
    out = known.LABELS
    out.mkdir(parents=True, exist_ok=True)
    tracks = known.load_tracks()
    members_path = out / "streamfinder_members.parquet"
    names_path = out / "streamfinder_names.parquet"
    if members_path.exists():
        members, names = pd.read_parquet(members_path), pd.read_parquet(names_path)
    else:
        members, names = known.member_labels(tracks)
        members.to_parquet(members_path, index=False)
        names.to_parquet(names_path, index=False)
    feet = {}
    for r in RELEASES:
        path = out / f"footprint_{r}.parquet"
        if not path.exists():
            known.footprint_labels(r, tracks).to_parquet(path, index=False)
        feet[r] = pd.read_parquet(path)
    return tracks, members, names, feet


def galactic_lon(c):
    return -np.radians(c.galactic.l.wrap_at(180 * u.deg).deg), np.radians(c.galactic.b.deg)


def figure(tracks, members, feet):
    fig = plt.figure(figsize=(15, 10), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.5, 1])
    ax = fig.add_subplot(gs[0, :], projection="mollweide")
    for t in tracks:
        c = SkyCoord(phi1=t.phi1 * u.deg, phi2=t.phi2 * u.deg, frame=t.frame)
        lon, lat = galactic_lon(c)
        cut = np.where(np.abs(np.diff(lon)) > np.pi)[0] + 1  # break lines at the map edge
        lon, lat = np.insert(lon, cut, np.nan), np.insert(lat, cut, np.nan)
        ax.plot(lon, lat, color="0.6", lw=0.6)
    m = members[members.in_dr4_sample]
    lon, lat = galactic_lon(SkyCoord(m.ra.to_numpy() * u.deg, m.dec.to_numpy() * u.deg))
    codes = m.name.astype("category").cat.codes.to_numpy()
    ax.scatter(lon, lat, c=codes % 20, cmap="tab20", s=1.5, linewidths=0, rasterized=True)
    for b in (-30, 30):
        ax.axhline(np.radians(b), color="k", lw=0.8, ls="--")
    ax.set_xticklabels([])
    ax.grid(alpha=0.3)
    ax.set_title(f"{len(tracks)} galstreams tracks (grey) and {len(m):,} STREAMFINDER members in "
                 "the DR4 halo sample (colour = stream); dashed: |b| = 30°")

    for k, name in enumerate(SHOW):
        ax = fig.add_subplot(gs[1, k % 3]) if k < 3 else None
        if ax is None:
            break
        bins = np.linspace(0, known.FOOTPRINT_MAX_DPM, 61)
        for r in RELEASES:
            f = feet[r][(feet[r].stream == name) & feet[r].dpm.notna()]
            ax.hist(f.dpm, bins=bins, histtype="step", lw=1.5,
                    label=f"{r.upper()} footprint ({len(f):,})")
        mm = members[(members.name == name) & members.in_dr4_sample]
        ids = set(mm.dr4_source_id.astype("int64"))
        f4 = feet["dr4"][(feet["dr4"].stream == name) & feet["dr4"].source_id.isin(ids)]
        ax.hist(f4.dpm, bins=bins, histtype="stepfilled", alpha=0.4, color="k",
                label=f"STREAMFINDER members ({len(f4)})")
        ax.set(xlabel="|PM − track PM| [mas/yr]", ylabel="stars", title=name)
        ax.legend(fontsize=8)
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "labels.png", dpi=110)


def excess_table(feet, names, radius=0.5):
    """Per stream: footprint stars with |dPM| < radius in DR3 and DR4 (stream + background)."""
    rows = []
    for name in names.name[~names.name.str.startswith("SF-")]:
        stream = name.split(" (SF-")[0]
        row = {"stream": stream}
        for r in RELEASES:
            f = feet[r][feet[r].stream == stream]
            row[f"{r}_footprint (dpm<3)"] = int((f.dpm < 3).sum())
            row[f"{r}_pm<{radius:g}"] = int((f.dpm < radius).sum())
        rows.append(row)
    return pd.DataFrame(rows).drop_duplicates("stream")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        datefmt="%H:%M:%S")
    for name in ("astroquery", "astropy"):
        logging.getLogger(name).setLevel(logging.WARNING)
    tracks, members, names, feet = build()
    figure(tracks, members, feet)

    n_pm = sum(t.pmra is not None for t in tracks)
    named = names[~names.name.str.startswith("SF-")]
    changed = (members.dr4_source_id.notna()
               & (members.dr4_source_id != members.dr3_source_id)).sum()
    per = (members.groupby("sf_id")
           .agg(name=("name", "first"), members=("dr3_source_id", "size"),
                in_dr3_sample=("in_dr3_sample", "sum"), in_dr4_sample=("in_dr4_sample", "sum"))
           .merge(names[["sf_id", "track", "fraction_in_track"]], on="sf_id")
           .sort_values("in_dr4_sample", ascending=False))
    foot = pd.DataFrame({r.upper(): {"rows (star × track)": len(feet[r]),
                                     "unique stars": feet[r].source_id.nunique(),
                                     "tracks with stars": feet[r].track.nunique(),
                                     "rows with PM offset": int(feet[r].dpm.notna().sum())}
                         for r in RELEASES})
    text = [
        "# Phase 3: known-stream labels",
        "",
        "Two independent label sets for measuring recall in phases 4–6. Generated by",
        "`scripts/build_labels.py` (code in `src/gaiastreams/known.py`).",
        "",
        "![labels](img/labels.png)",
        "",
        "## 1. STREAMFINDER members (star-level labels)",
        "",
        f"Ibata et al. (2024, ApJ 967, 89), Table 1: {len(members):,} Gaia DR3 stars in "
        f"{members.sf_id.nunique()} streams, found with STREAMFINDER in DR3.",
        "",
        f"- **DR3 → DR4 ids** via `gaiadr4.dr3_neighbourhood` (one upload query): "
        f"{members.dr4_source_id.notna().sum():,} of {len(members):,} matched, "
        f"{int(members.probable_match.fillna(False).astype(bool).sum()):,} flagged as probable "
        "match, "
        f"{changed:,} with a changed source_id, median separation "
        f"{members.angular_distance.median():.1f} mas.",
        f"- **In our halo sample** (|b| > 30°, G < 20.5, ϖ < 1, RUWE < 1.4): "
        f"{int(members.in_dr3_sample.sum()):,} stars in DR3 and "
        f"{int(members.in_dr4_sample.sum()):,} in DR4. The rest are at low latitude or fail the "
        "cuts.",
        f"- **Names**: the paper's table gives only numeric stream ids. Each id is named by the "
        f"galstreams track that holds most of its members (within the track footprint and, if the "
        f"track has proper motions, within {known.NAME_MAX_DPM:g} mas/yr of it). "
        f"{len(named)} of {len(names)} ids get a name; the rest (fraction < "
        f"{known.NAME_MIN_FRACTION:g}) keep `SF-<id>`.",
        "",
        "Caveat: STREAMFINDER members are themselves a detection, made in DR3, so they are a "
        "DR3-biased reference set. Recall against them can favour methods that behave like "
        "STREAMFINDER, and DR4-only members are by construction missing.",
        "",
        "## 2. galstreams footprints (region labels)",
        "",
        f"{len(tracks)} default tracks from `galstreams` (Mateu 2023), {n_pm} with proper motions. "
        "Every halo star within a half-width of a track is kept with its offset across the track "
        "(`dphi2`) and in proper motion from the track (`dpm`). Half-width = 2 × published "
        f"`width_phi2`, clipped to {known.HALF_WIDTH_MIN:g}–{known.HALF_WIDTH_MAX:g}°. For tracks "
        f"with proper motions only stars with `dpm` < {known.FOOTPRINT_MAX_DPM:g} mas/yr are kept; "
        f"the {len(tracks) - n_pm} tracks without proper motions keep every star in the footprint.",
        "",
        foot.to_markdown(),
        "",
        "Footprints are mostly field stars. They mark where a method should find signal, and "
        "`dpm` lets a recall test require PM consistency. Below, footprint stars within "
        "0.5 mas/yr of the track PM for a few streams (stream + background). The histograms in "
        "the figure show the stream excess at small `dpm`, sharper in DR4 for GD-1:",
        "",
        excess_table(feet, names).set_index("stream").loc[SHOW].to_markdown(),
        "",
        "## Per-stream STREAMFINDER counts",
        "",
        per.to_markdown(index=False),
        "",
    ]
    (ROOT / "docs" / "labels.md").write_text("\n".join(text))
    print("\n".join(text[:40]))


if __name__ == "__main__":
    main()
