"""Phase 7: interactive 3D viewer of the results (docs/viewer.html, plotly, fully self-contained
so it opens offline).

    python scripts/build_viewer.py

Three linked-in-spirit views: the celestial sphere with phase 4 DR4 clusters and galstreams
tracks; the clusters placed in Galactocentric 3D at their phase 7 CMD distances; and the phase
5 DR4 integrals-of-motion space.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402

from gaiastreams import anomaly, known, vet  # noqa: E402
from gaiastreams.paths import DATA  # noqa: E402

N_BACKGROUND = 15000
N_IOM_BACKGROUND = 25000
LEGEND = {"itemsizing": "constant", "font": {"size": 10}, "orientation": "h",
          "yanchor": "top", "y": -0.02, "xanchor": "left", "x": 0}
PALETTE = ["#2a78d6", "#e8743b", "#19a979", "#c9483d", "#8a6bd1", "#c4a000", "#3aa8c1",
           "#d6589f", "#6b8e23", "#a0522d"]


def unit(ra, dec):
    ra, dec = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    return np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)


def r3(a):
    return np.round(np.asarray(a, float), 3)


def track_radec(t):
    import astropy.units as u
    from astropy.coordinates import ICRS, SkyCoord

    c = SkyCoord(t.phi1 * u.deg, t.phi2 * u.deg, frame=t.frame).transform_to(ICRS())
    return c.ra.deg, c.dec.deg


def sky_figure(stars, cands, vetting, tracks):
    fig = go.Figure()
    pool = stars[stars.cluster < 0]
    bg = pool.sample(min(N_BACKGROUND, len(pool)), random_state=0)
    x, y, z = unit(bg.ra, bg.dec)
    fig.add_trace(go.Scatter3d(x=r3(x), y=r3(y), z=r3(z), mode="markers", name="other z > 4",
                               marker={"size": 1, "color": "#b8b8b8"}, hoverinfo="skip"))
    for t in tracks:
        x, y, z = unit(*track_radec(t))
        fig.add_trace(go.Scatter3d(x=r3(x), y=r3(y), z=r3(z), mode="lines",
                                   line={"color": "rgba(80,80,80,0.35)", "width": 2},
                                   name=t.name, hovertext=t.name, hoverinfo="text",
                                   legendgroup="tracks", showlegend=False))
    verdict = vetting.set_index("cluster").verdict
    el = cands[cands.elongated]
    seen = set()
    for k, (_, c) in enumerate(el.sort_values("n", ascending=False).iterrows()):
        s = stars[stars.cluster == c.cluster]
        x, y, z = unit(s.ra, s.dec)
        label = c.match if c.known else f"candidate {c.cluster}: {verdict.get(c.cluster, '')}"
        colour = PALETTE[k % len(PALETTE)] if c.known else "#111111"
        fig.add_trace(go.Scatter3d(
            x=r3(x), y=r3(y), z=r3(z), mode="markers", name=label, legendgroup=label,
            showlegend=label not in seen,
            marker={"size": 2 if c.known else 2.5, "color": colour,
                    "symbol": "circle" if c.known else "diamond"},
            hovertext=f"{label}<br>{c.n} stars, PM ({c.pmra:.2f}, {c.pmdec:.2f})",
            hoverinfo="text"))
        seen.add(label)
    fig.update_layout(title="1. DR4 clusters on the sky (grey: galstreams)", **_layout(1.05))
    return fig


def galactocentric_figure(stars, vetting):
    import astropy.coordinates as coord
    import astropy.units as u

    fig = go.Figure()
    t = np.linspace(0, 2 * np.pi, 200)
    for r in (8.122, 15.0, 25.0):
        fig.add_trace(go.Scatter3d(x=r3(r * np.cos(t)), y=r3(r * np.sin(t)), z=np.zeros_like(t),
                                   mode="lines", line={"color": "#cccccc"}, hoverinfo="skip",
                                   showlegend=False))
    fig.add_trace(go.Scatter3d(x=[-8.122], y=[0], z=[0.021], mode="markers+text", text=["Sun"],
                               marker={"size": 4, "color": "#f2b600"}, name="Sun"))
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", text=["GC"],
                               marker={"size": 4, "color": "black"}, name="Galactic centre"))
    for k, (_, v) in enumerate(vetting.sort_values("n", ascending=False).iterrows()):
        s = stars[stars.cluster == v.cluster]
        c = coord.SkyCoord(ra=s.ra.to_numpy() * u.deg, dec=s.dec.to_numpy() * u.deg,
                           distance=np.full(len(s), v.distance_kpc) * u.kpc)
        g = c.transform_to(coord.Galactocentric())
        label = v.match if v.role == "control" else f"candidate {v.cluster}: {v.verdict}"
        fig.add_trace(go.Scatter3d(
            x=r3(g.x.to_value(u.kpc)), y=r3(g.y.to_value(u.kpc)), z=r3(g.z.to_value(u.kpc)),
            mode="markers", name=label,
            marker={"size": 2, "color": PALETTE[k % len(PALETTE)] if v.role == "control"
                    else "#111111"},
            hovertext=f"{label}<br>CMD distance {v.distance_kpc:.1f} kpc", hoverinfo="text"))
    fig.update_layout(title="2. Clusters at their CMD distances (kpc)",
                      **_layout(None))
    return fig


def iom_figure():
    base = DATA / "processed" / "iom" / "dr4"
    s = pd.read_parquet(base / "halo6d.parquet", columns=["E", "Lz", "Lperp", "significant",
                                                          "region", "cluster"])
    fig = go.Figure()
    bg = s[~s.significant].sample(min(N_IOM_BACKGROUND, (~s.significant).sum()), random_state=0)
    fig.add_trace(go.Scatter3d(x=r3(bg.Lz), y=r3(bg.Lperp), z=r3(bg.E / 1e3), mode="markers",
                               marker={"size": 1, "color": "#c0c0c0"}, name="halo, unclustered",
                               hoverinfo="skip"))
    for k, (region, g) in enumerate(s[s.significant].groupby("region")):
        fig.add_trace(go.Scatter3d(
            x=r3(g.Lz), y=r3(g.Lperp), z=r3(g.E / 1e3), mode="markers",
            marker={"size": 1.8, "color": PALETTE[k % len(PALETTE)]},
            name=f"{region} ({g.cluster.nunique()} clusters)",
            hovertext=[f"{region}, cluster {c}" for c in g.cluster], hoverinfo="text"))
    fig.update_layout(title="3. DR4 6D halo: integrals of motion",
                      scene={"xaxis_title": "L_z [kpc km/s]", "yaxis_title": "L_perp",
                             "zaxis_title": "E [10^3 km²/s²]"},
                      height=900, margin={"l": 0, "r": 0, "t": 40, "b": 0}, legend=LEGEND)
    return fig


def _layout(span):
    scene = {"aspectmode": "data"}
    if span:
        axis = {"range": [-span, span], "showticklabels": False, "title": ""}
        scene = {"xaxis": axis, "yaxis": axis, "zaxis": axis, "aspectmode": "cube"}
    return {"scene": scene, "height": 900, "margin": {"l": 0, "r": 0, "t": 40, "b": 0},
            "legend": LEGEND}


def main():
    stars = pd.read_parquet(anomaly.OUT / "dr4" / "anomalous_stars.parquet",
                            columns=["source_id", "ra", "dec", "cluster"])
    cands = pd.read_parquet(anomaly.OUT / "dr4" / "candidates.parquet")
    vetting = pd.read_parquet(vet.OUT / "vetting.parquet")
    tracks = known.load_tracks(step=0.5)
    figs = [sky_figure(stars, cands, vetting, tracks), galactocentric_figure(stars, vetting),
            iom_figure()]
    parts = [f.to_html(full_html=False, include_plotlyjs=(i == 0))
             for i, f in enumerate(figs)]
    html = ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<title>gaia_DR: stellar streams in Gaia DR4</title>"
            "<style>body{font-family:sans-serif;max-width:1200px;margin:auto;padding:1em}"
            "</style></head><body><h1>Stellar streams in Gaia DR4: interactive views</h1>"
            "<p>Drag to rotate, scroll to zoom, click legend entries to hide or isolate them. "
            "Black diamonds are unmatched candidates with their phase 7 verdict.</p>"
            + "".join(parts) + "</body></html>")
    out = ROOT / "docs" / "viewer.html"
    out.write_text(html)
    print(f"{out}: {out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
