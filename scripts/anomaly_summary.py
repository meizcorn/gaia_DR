"""Phase 4 summary: candidates and recall for DR3 and DR4 (docs/anomaly.md, docs/img/anomaly.png).

Run after scripts/run_anomaly.py has scored both releases.
"""

import json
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

from gaiastreams import anomaly, candidates, known  # noqa: E402

RELEASES = ["dr3", "dr4"]
IMG = ROOT / "docs" / "img"
OUT = anomaly.OUT


def mollweide(ax, ra, dec, **kw):
    c = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg).galactic
    return ax.scatter(-np.radians(c.l.wrap_at(180 * u.deg).deg), np.radians(c.b.deg),
                      linewidths=0, rasterized=True, **kw)


def main():
    members = pd.read_parquet(known.LABELS / "streamfinder_members.parquet")
    res = {}
    for r in RELEASES:
        df, labels, cands, recall = candidates.run(r, members)
        cands.to_parquet(OUT / r / "candidates.parquet", index=False)
        recall.to_parquet(OUT / r / "recall.parquet", index=False)
        df.assign(cluster=labels).to_parquet(OUT / r / "anomalous_stars.parquet", index=False)
        meta = pd.DataFrame([json.loads(p.read_text())
                             for p in sorted((OUT / r / "meta").glob("*.json"))])
        res[r] = {"df": df, "labels": labels, "cands": cands, "recall": recall, "meta": meta}

    fig = plt.figure(figsize=(15, 10), layout="constrained")
    for k, r in enumerate(RELEASES):
        ax = fig.add_subplot(2, 2, k + 1, projection="mollweide")
        d, lab, cands = res[r]["df"], res[r]["labels"], res[r]["cands"]
        mollweide(ax, d.ra, d.dec, s=0.3, c="0.75")
        for known_, colour in ((True, "C0"), (False, "C3")):
            ids = cands[cands.elongated & (cands.known == known_)].cluster
            sel = np.isin(lab, ids)
            mollweide(ax, d.ra[sel], d.dec[sel], s=1.2, c=colour,
                      label=f"{'known' if known_ else 'unmatched'} elongated ({len(ids)})")
        ax.set_xticklabels([])
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", fontsize=8, markerscale=6)
        ax.set_title(f"{r.upper()}: {len(d):,} stars with z > {candidates.Z_MIN:g}, "
                     f"{len(cands)} clusters")
    both = res["dr3"]["recall"].merge(res["dr4"]["recall"], on="stream", suffixes=("_dr3", "_dr4"))
    for k, (col, label) in enumerate((("recall_z", f"member recall at z > {candidates.Z_MIN:g}"),
                                      ("auc", "AUC (members vs all stars)"))):
        ax = fig.add_subplot(2, 2, 3 + k)
        ax.scatter(both[f"{col}_dr3"], both[f"{col}_dr4"], s=8 + both.members_scored_dr4 / 5,
                   alpha=0.6)
        lo = 0 if col == "recall_z" else 0.35
        ax.plot([lo, 1], [lo, 1], "k--", lw=0.8)
        for _, row in both.nlargest(8, "members_scored_dr4").iterrows():
            ax.annotate(row.stream, (row[f"{col}_dr3"], row[f"{col}_dr4"]), fontsize=7)
        ax.set(xlabel=f"DR3 {label}", ylabel=f"DR4 {label}", xlim=(lo, 1), ylim=(lo, 1),
               title=f"Per STREAMFINDER stream: {label}")
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "anomaly.png", dpi=110)

    head = {}
    for r in RELEASES:
        c, rec, meta = res[r]["cands"], res[r]["recall"], res[r]["meta"]
        el = c[c.elongated]
        head[r.upper()] = {
            "patches": len(meta), "stars scored": f"{int(meta.core.sum()):,}",
            "median time per patch [s]": round(meta.seconds.median()),
            f"stars with z > {candidates.Z_MIN:g}": f"{len(res[r]['df']):,}",
            "clusters (≥ 10 stars)": len(c), "elongated": len(el),
            "elongated, matched to a known stream": int(el.known.sum()),
            "elongated, unmatched": int((~el.known).sum()),
            "  of which Magellanic periphery / Sagittarius": int(
                ((~el.known) & (el.note != "")).sum()),
            "streams with ≥ 10 scored members": len(rec),
            "streams detected (a cluster holds ≥ 5 members)": int(rec.detected.sum()),
            "median member recall at z > 4": round(rec.recall_z.median(), 3),
            "median AUC": round(rec.auc.median(), 3),
        }
    head = pd.DataFrame(head)
    new = (res["dr4"]["cands"].query("elongated and not known")
           .sort_values("n", ascending=False).head(15)
           [["n", "ra", "dec", "l", "b", "length", "width", "pmra", "pmdec", "pm_spread",
             "g_median", "z_median", "note"]].round(2))
    n = len(both)
    better_recall = int((both.recall_z_dr4 > both.recall_z_dr3).sum())
    worse_recall = int((both.recall_z_dr4 < both.recall_z_dr3).sum())
    better_auc = int((both.auc_dr4 > both.auc_dr3).sum())
    gained = both[both.detected_dr4 & ~both.detected_dr3].stream.tolist()
    lost = both[~both.detected_dr4 & both.detected_dr3].stream.tolist()
    low_auc = both[both.auc_dr4 < 0.6].stream.tolist()
    per = both[["stream", "members_scored_dr4", "recall_z_dr3", "recall_z_dr4", "auc_dr3",
                "auc_dr4", "detected_dr3", "detected_dr4"]].round(3)
    text = [
        "# Phase 4: proper-motion anomaly detection",
        "",
        "Method A of the roadmap, a lightweight Via Machinae-style search. Code:",
        "`src/gaiastreams/anomaly.py` (scoring) and `src/gaiastreams/candidates.py` (clustering,",
        "recall); run with `scripts/run_anomaly.py <release>` then `scripts/anomaly_summary.py`.",
        "",
        "## Method",
        "",
        "Each of the 124 level-2 HEALPix pixels of the halo sample is a patch (stars of the",
        "neighbouring pixels within 1° are context, so boxes at the edge are complete).",
        "",
        "1. **Background**: a conditional neural-spline flow (`zuko`, 3 transforms, 64×64)",
        "   learns q(μ | ξ, η), the proper-motion distribution as a smooth function of position",
        "   in a tangent frame at the patch centre. It is trained on all stars of the patch; it is",
        "   too smooth to follow ~1° structure, so it models the background.",
        f"2. **Score**: for each star, n = neighbours within ±{anomaly.R_SKY:g}° on the sky and",
        f"   ±{anomaly.R_PM:g} mas/yr in PM; expected E = (stars in the sky box) × (flow",
        "   probability of the PM box). z = Poisson significance of n given E.",
        f"3. **Candidates**: stars with z > {candidates.Z_MIN:g} are clustered over the whole sky",
        f"   with DBSCAN ({candidates.SKY_SCALE:g}° and {candidates.PM_SCALE:g} mas/yr per unit,",
        f"   ε = {candidates.EPS:g}, min_samples = {candidates.MIN_SAMPLES}); clusters of",
        f"   ≥ {candidates.MIN_STARS} stars are kept and called elongated if longer than",
        f"   {candidates.STREAM_LENGTH:g}° and 3× their width.",
        "4. **Recall**: against the phase 3 labels. A candidate matches a known stream if it",
        f"   holds ≥ {candidates.MATCH_MIN} STREAMFINDER members or galstreams footprint stars",
        f"   (|ΔPM| < {candidates.FOOT_DPM:g} mas/yr).",
        "",
        "Same settings for both releases. Sources with |μ|/σ_μ < 3 are removed first: galaxies",
        "and quasars cluster on the sky at μ ≈ 0 and were the main false positives (more in DR4,",
        "which measures more faint sources).",
        "",
        "![anomaly](img/anomaly.png)",
        "",
        "## Headline",
        "",
        head.to_markdown(disable_numparse=True),
        "",
        "## DR3 vs DR4",
        "",
        f"Over the {n} STREAMFINDER streams with ≥ 10 scored members, DR4 has higher member "
        f"recall for {better_recall} (lower for {worse_recall}) and a higher AUC for "
        f"{better_auc}. Detected only in DR4: {', '.join(gained) or 'none'}. Detected only in "
        f"DR3: {', '.join(lost) or 'none'}.",
        "",
        "- The comparison is conservative for DR4: the reference members were selected in DR3, "
        "so stars that only DR4 places in a stream count as false positives.",
        f"- AUC < 0.6 in DR4 for {len(low_auc)} streams ({', '.join(low_auc)}). They include "
        "the nearby, wide streams (Phlegethon, Slidr, Sylgr, M68-Fjorm, NGC3201-Gjoll; "
        "3–6 kpc), whose proper motion changes quickly along and across the track so a fixed "
        f"±{anomaly.R_SKY:g}° × ±{anomaly.R_PM:g} mas/yr box holds few members, and globular-"
        "cluster tails and small streams with few scored members, where the AUC is noisy. "
        "Multi-scale boxes are the obvious next step.",
        "- Per-star recall is low in absolute terms because faint members are buried in the "
        "background at this box size; detection only needs a coherent core.",
        "",
        "## Largest unmatched elongated candidates (DR4)",
        "",
        "Input for vetting in phase 7. `note` flags candidates within "
        f"{candidates.MC_MARGIN:g}° of the",
        f"Magellanic mask, and those within {candidates.SGR_DIST:g}° and "
        f"{candidates.SGR_DPM:g} mas/yr of the Sagittarius",
        "track (Sgr is wider than the 3° footprint cap). The rest are not yet checked against",
        "globular clusters, dwarf galaxies or scanning-law artefacts.",
        "",
        new.to_markdown(index=False),
        "",
        "## Per-stream recall (STREAMFINDER streams with ≥ 10 scored members)",
        "",
        per.to_markdown(index=False),
        "",
    ]
    (ROOT / "docs" / "anomaly.md").write_text("\n".join(text))
    print("\n".join(text[:60]))


if __name__ == "__main__":
    main()
