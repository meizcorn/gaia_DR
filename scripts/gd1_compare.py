"""Phase 1: recover GD-1 in DR3 and DR4 with the same data-driven selection and compare.

Writes docs/gd1.md, docs/img/gd1_dr3_vs_dr4.png and data/processed/gd1_<release>_members.parquet.
"""

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gaiastreams import gd1, quality, select  # noqa: E402
from gaiastreams.paths import DATA  # noqa: E402

RELEASES = ["dr3", "dr4"]
RADII = np.round(np.arange(0.25, 3.01, 0.25), 2)
SHOW_RADIUS = 1.0
IMG = ROOT / "docs" / "img"


def pm_width(df, track, cmd, r_max=2.5):
    """Background-subtracted per-component PM dispersion of on-stream stars (mas/yr)."""
    on, off, ratio = select.bands(df, track)
    _, m1, m2 = track.at(df.phi1.to_numpy())
    d1, d2 = df.pm_phi1.to_numpy() - m1, df.pm_phi2.to_numpy() - m2
    r2 = d1**2 + d2**2
    base = cmd(df) & df.phi1.between(*track.phi1_range).to_numpy() & (r2 < r_max**2)
    w = np.where(on & base, 1.0, 0.0) - np.where(off & base, 1 / ratio, 0.0)
    n = w.sum()
    return dict(
        sigma_pm=float(np.sqrt(max((w * d1**2).sum() / n, 0))),
        sigma_pm_phi2=float(np.sqrt(max((w * d2**2).sum() / n, 0))),
    )


def analyse(release):
    raw = gd1.load(release)
    df = quality.clean(raw, release)
    track, cmd = select.fit(df)
    sweep = pd.DataFrame([select.significance(df, track, cmd, r) for r in RADII])
    on, _, _ = select.bands(df, track)
    sel = select.pm_mask(df, track, SHOW_RADIUS) & cmd(df)
    members = df[sel & on & df.phi1.between(*track.phi1_range).to_numpy()]
    members.to_parquet(DATA / "processed" / f"gd1_{release}_members.parquet", index=False)
    best = sweep.loc[sweep.snr.idxmax()]
    summary = dict(
        release=release, n_raw=len(raw), n_clean=len(df),
        phi1_range=track.phi1_range, best_radius=float(best.pm_radius),
        best_snr=float(best.snr), n_stream_best=float(best.n_stream),
        purity_best=float(best.purity),
        median_pm_err_members=float(np.median(np.hypot(members.pmra_error, members.pmdec_error)
                                              / np.sqrt(2))),
        median_plx_err_members=float(members.parallax_error.median()),
        n_rv_members=int(members.radial_velocity.notna().sum()),
        **pm_width(df, track, cmd),
    )
    return dict(df=df, track=track, cmd=cmd, sweep=sweep, sel=sel, summary=summary)


def figure(res):
    fig = plt.figure(figsize=(13, 12), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.8, 1, 1])
    bins = [np.arange(-100, 20.01, 0.4), np.arange(-8, 6.01, 0.2)]
    vmax = max(np.histogram2d(r["df"].phi1[r["sel"]], r["df"].phi2[r["sel"]], bins=bins)[0].max()
               for r in res.values())
    for k, (rel, r) in enumerate(res.items()):
        ax = fig.add_subplot(gs[0, k])
        d = r["df"][r["sel"]]
        ax.hist2d(d.phi1, d.phi2, bins=bins, cmap="Greys", vmax=0.6 * vmax)
        x = np.linspace(*r["track"].phi1_range, 100)
        ax.plot(x, r["track"].at(x)[0] - 1.2, "C3", lw=0.6, alpha=0.6)
        ax.plot(x, r["track"].at(x)[0] + 1.2, "C3", lw=0.6, alpha=0.6)
        title = f"{rel.upper()}: PM (r<{SHOW_RADIUS}) + CMD selected, {r['sel'].sum():,} stars"
        ax.set(title=title, xlabel="φ1 [deg]", ylabel="φ2 [deg]")

        ax = fig.add_subplot(gs[1, k])
        df, t = r["df"], r["track"]
        on, off, ratio = select.bands(df, t)
        mid = df.phi1.between(-60, -20).to_numpy() & r["cmd"](df)
        _, m1, m2 = t.at(df.phi1.to_numpy())
        b = [np.arange(-2, 2.01, 0.05)] * 2
        h_on, *_ = np.histogram2d((df.pm_phi1 - m1)[on & mid], (df.pm_phi2 - m2)[on & mid], b)
        h_off, *_ = np.histogram2d((df.pm_phi1 - m1)[off & mid], (df.pm_phi2 - m2)[off & mid], b,
                                   weights=1 / ratio[off & mid])
        ax.imshow((h_on - h_off).T, origin="lower", extent=[-2, 2, -2, 2], cmap="magma",
                  vmin=0, vmax=None)
        ax.set(title=f"{rel.upper()}: on − off stream, PM relative to track (−60<φ1<−20)",
               xlabel="Δμ_φ1 [mas/yr]", ylabel="Δμ_φ2 [mas/yr]")

    ax = fig.add_subplot(gs[2, 0])
    for rel, r in res.items():
        ax.plot(r["sweep"].pm_radius, r["sweep"].snr, "o-", label=rel.upper())
    ax.set(xlabel="PM selection radius [mas/yr]", ylabel="stream S/N  (N_stream / √N_bg)",
           title="Detection significance vs PM window")
    ax.legend()
    ax = fig.add_subplot(gs[2, 1])
    for rel, r in res.items():
        ax.plot(r["sweep"].pm_radius, r["sweep"].purity, "o-", label=f"{rel.upper()} purity")
        ax.plot(r["sweep"].pm_radius, r["sweep"].n_stream / r["sweep"].n_stream.max(), "--",
                color=ax.lines[-1].get_color(), label=f"{rel.upper()} N_stream (norm.)")
    ax.set(xlabel="PM selection radius [mas/yr]", title="Purity and completeness proxy")
    ax.legend(fontsize=8)
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "gd1_dr3_vs_dr4.png", dpi=130)


def report(res):
    s = pd.DataFrame([r["summary"] for r in res.values()]).set_index("release").T
    sweep = pd.concat({rel.upper(): r["sweep"].set_index("pm_radius")[["n_stream", "snr", "purity"]]
                       for rel, r in res.items()}, axis=1).round(2)
    text = [
        "# Phase 1: GD-1 in DR3 vs DR4",
        "",
        "Same strip, same server-side cuts, same data-driven selection (PM track, CMD mask and φ2",
        "track learned from on-stream minus off-stream counts), run independently on each release.",
        "Generated by `scripts/gd1_compare.py`.",
        "",
        "![GD-1 DR3 vs DR4](img/gd1_dr3_vs_dr4.png)",
        "",
        "## Summary",
        "",
        s.to_markdown(),
        "",
        "## Significance vs PM window",
        "",
        sweep.to_markdown(),
        "",
    ]
    (ROOT / "docs" / "gd1.md").write_text("\n".join(text))
    (DATA / "processed" / "gd1_summary.json").write_text(
        json.dumps([r["summary"] for r in res.values()], indent=2, default=float))
    print(s.to_string())


def main():
    logging.basicConfig(level=logging.INFO)
    (DATA / "processed").mkdir(parents=True, exist_ok=True)
    res = {rel: analyse(rel) for rel in RELEASES}
    figure(res)
    report(res)


if __name__ == "__main__":
    main()
