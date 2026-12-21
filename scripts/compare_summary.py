"""Phase 6: DR3 vs DR4 with the identical pipeline and the error-degraded DR4 control
(docs/comparison.md, docs/img/comparison.png).

    python scripts/run_anomaly.py dr4_dr3err      # the control, ~1 h
    python scripts/compare_summary.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gaiastreams import anomaly, candidates, compare, known  # noqa: E402
from gaiastreams.degrade import CONTROL  # noqa: E402
from gaiastreams.paths import DATA  # noqa: E402

RELEASES = compare.RELEASES
LABEL = {"dr3": "DR3", CONTROL: "DR4 with DR3 errors", "dr4": "DR4"}
OUT = DATA / "processed" / "comparison"
IMG = ROOT / "docs" / "img"


def anomaly_results():
    members = pd.read_parquet(known.LABELS / "streamfinder_members.parquet")
    common = compare.common_members()
    res = {}
    for r in RELEASES:
        df, labels, cands, recall = candidates.run(r, members)
        zall = candidates.load_all_z(r)
        rc = candidates.stream_recall(r, common, zall, df, labels)
        (anomaly.OUT / r).mkdir(parents=True, exist_ok=True)
        cands.to_parquet(anomaly.OUT / r / "candidates.parquet", index=False)
        recall.to_parquet(anomaly.OUT / r / "recall.parquet", index=False)
        meta = pd.DataFrame([json.loads(p.read_text())
                             for p in sorted((anomaly.OUT / r / "meta").glob("*.json"))])
        res[r] = {"n_z4": len(df), "cands": cands, "recall": recall, "common": rc, "meta": meta}
    return res


def headline(res):
    rows = {}
    for r in RELEASES:
        c, rec, rc = res[r]["cands"], res[r]["recall"], res[r]["common"]
        el = c[c.elongated]
        rows[LABEL[r]] = {
            "patches scored": int((~res[r]["meta"].get("skipped", pd.Series(False))
                                   .fillna(False).astype(bool)).sum()),
            "stars with z > 4": f"{res[r]['n_z4']:,}",
            "clusters / elongated / elongated known": f"{len(c)} / {len(el)} / "
                                                      f"{int(el.known.sum())}",
            "streams detected (own sample)": f"{int(rec.detected.sum())} / {len(rec)}",
            "streams detected (common members)": f"{int(rc.detected.sum())} / {len(rc)}",
            "median member recall, common members": f"{rc.recall_z.median():.3f}",
            "median AUC, common members": f"{rc.auc.median():.3f}",
        }
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = anomaly_results()
    widths = compare.pm_widths()
    widths.to_parquet(OUT / "pm_widths.parquet", index=False)
    stab, n_common6d = compare.iom_stability()

    # ---- per-stream table on common members
    per = None
    for r in RELEASES:
        t = res[r]["common"][["stream", "members_scored", "recall_z", "auc", "detected"]]
        t = t.rename(columns={c: f"{c}_{r}" for c in t.columns if c != "stream"})
        per = t if per is None else per.merge(t, on="stream", how="outer")
    per = per.fillna({c: False for c in per.columns if c.startswith("detected")})
    per.to_parquet(OUT / "per_stream.parquet", index=False)
    det = {r: set(per.stream[per[f"detected_{r}"].astype(bool)]) for r in RELEASES}
    gain_total = det["dr4"] - det["dr3"]
    gain_sources = det[CONTROL] - det["dr3"]
    gain_precision = det["dr4"] - det[CONTROL]
    lost = det["dr3"] - det["dr4"]
    lost_control = det["dr3"] - det[CONTROL]
    rec = per.set_index("stream")
    d_src = (rec[f"recall_z_{CONTROL}"] - rec.recall_z_dr3).median()
    d_prec = (rec.recall_z_dr4 - rec[f"recall_z_{CONTROL}"]).median()

    w = widths.assign(ci=((widths.hi_pmra - widths.lo_pmra)
                          + (widths.hi_pmdec - widths.lo_pmdec)) / 2)
    wp = w.pivot(index="stream", columns="release")
    thin = wp.index[wp.sigma.dr4 < wp.median_err.dr3]
    ci_gain_thin = float(np.median(wp.ci.dr3[thin] / wp.ci.dr4[thin]))
    ci_gain_all = float(np.median(wp.ci.dr3 / wp.ci.dr4))
    sigma_ratio = float(np.median(wp.sigma.dr4 / wp.sigma.dr3))

    # ---- figure
    fig, axs = plt.subplots(2, 2, figsize=(14, 11), layout="constrained")
    ax = axs[0, 0]
    x = rec.recall_z_dr3
    for r, mk, colour in ((CONTROL, "s", "C1"), ("dr4", "o", "C0")):
        ax.scatter(x, rec[f"recall_z_{r}"], s=12 + rec.members_scored_dr4 / 6, marker=mk,
                   alpha=0.6, color=colour, label=LABEL[r])
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    for s in rec.nlargest(7, "members_scored_dr4").index:
        ax.annotate(s, (x[s], rec.recall_z_dr4[s]), fontsize=7)
    ax.set(xlabel="DR3 member recall (z > 4)", ylabel="member recall (z > 4)", xlim=(0, 1),
           ylim=(0, 1), title="Phase 4 recall per stream, same member stars")
    ax.legend()

    ax = axs[0, 1]
    counts = [len(det[r]) for r in RELEASES]
    ax.bar([LABEL[r] for r in RELEASES], counts, color=["C7", "C1", "C0"])
    for i, c in enumerate(counts):
        ax.text(i, c + 0.3, str(c), ha="center")
    ax.set(ylabel=f"streams detected (of {len(per)})",
           title="Detections: sources/reduction vs precision")

    ax = axs[1, 0]
    for r, colour in ((CONTROL, "C1"), ("dr4", "C0")):
        yerr = np.vstack([wp.sigma[r] - (wp.lo_pmra[r] + wp.lo_pmdec[r]) / 2,
                          (wp.hi_pmra[r] + wp.hi_pmdec[r]) / 2 - wp.sigma[r]]).clip(0)
        ax.errorbar(wp.sigma.dr3, wp.sigma[r], yerr=yerr, fmt="o", ms=3, alpha=0.6,
                    color=colour, label=LABEL[r])
    ax.plot([0.005, 3], [0.005, 3], "k--", lw=0.8)
    ax.axvline(wp.median_err.dr3.median(), color="C7", ls=":", lw=1,
               label="median DR3 per-star PM error")
    ax.axvline(wp.median_err.dr4.median(), color="C0", ls=":", lw=1,
               label="median DR4 per-star PM error")
    ax.set(xscale="log", yscale="log", xlim=(0.01, 3), ylim=(0.01, 3),
           xlabel="DR3 intrinsic PM dispersion [mas/yr]",
           ylabel="intrinsic PM dispersion [mas/yr]",
           title="Intrinsic PM width per stream, same stars (95% intervals)")
    ax.legend(fontsize=8)

    ax = axs[1, 1]
    s = stab.set_index("region")
    pos = np.arange(len(s))
    a = s["of which in DR4 clusters"].str.rstrip("%").replace("–", np.nan).astype(float)
    b = s["of which in DR3 clusters"].str.rstrip("%").replace("–", np.nan).astype(float)
    ax.bar(pos - 0.2, a, 0.4, label="DR3 cluster stars also clustered in DR4")
    ax.bar(pos + 0.2, b, 0.4, label="DR4 cluster stars also clustered in DR3")
    ax.set_xticks(pos, s.index, rotation=20)
    ax.set(ylabel="%", ylim=(0, 100), title=f"IoM clusters: same {n_common6d:,} stars in both "
                                            "6D halo samples")
    ax.legend(fontsize=8)
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "comparison.png", dpi=110)

    # ---- text
    head = headline(res)
    wtab = (wp.sigma.join(wp.median_err, lsuffix="", rsuffix="_err")
            [["dr3", "dr4", "dr3_err", "dr4_err"]].round(3))
    wtab.columns = ["σ_int DR3", "σ_int DR4", "median error DR3", "median error DR4"]
    wtab = wtab.loc[thin].sort_values("σ_int DR4")
    pert = per[["stream", "members_scored_dr4", "recall_z_dr3", f"recall_z_{CONTROL}",
                "recall_z_dr4", "detected_dr3", f"detected_{CONTROL}", "detected_dr4"]]
    pert = pert.sort_values("members_scored_dr4", ascending=False).round(3)
    pert.columns = ["stream", "members", "recall DR3", "recall DR4(DR3 err)", "recall DR4",
                    "det. DR3", "det. DR4(DR3 err)", "det. DR4"]
    fmt = ", ".join
    text = [
        "# Phase 6: what DR4 adds over DR3",
        "",
        "The phase 4 and phase 5 pipelines run unchanged on both releases. To separate *why* DR4",
        "does better, phase 4 is also run on a control release, **DR4 with DR3 errors**",
        "(`src/gaiastreams/degrade.py`): DR4 sources with Gaussian noise added to parallax and",
        "proper motion so each star's errors equal the median DR3 error at its G magnitude and",
        "sky position (level-2 HEALPix pixel, which carries the scanning-law pattern). On 13,213",
        "STREAMFINDER stars present in both releases the degraded errors are within 2–5% of",
        "their DR3 errors, and the noise is a fixed function of source_id. So",
        "",
        "- DR3 → DR4 with DR3 errors: different sources and the new reduction, same precision;",
        "- DR4 with DR3 errors → DR4: precision alone, same stars.",
        "",
        "Comparisons below use the same STREAMFINDER member stars in every release (members",
        "with a probable DR4 match in both halo samples), so changes are not from member lists.",
        "",
        "![comparison](img/comparison.png)",
        "",
        "## Result",
        "",
        f"**The gain comes from precision, not from new sources.** With DR3-level errors, DR4 "
        f"detects {len(det[CONTROL])} streams against {len(det['dr3'])} in DR3; with its own "
        f"errors, {len(det['dr4'])}. Of the {len(gain_total)} streams DR4 adds, "
        f"{len(gain_total & gain_precision)} need DR4 precision. Elongated clusters go "
        f"{int(res['dr3']['cands'].elongated.sum())} → "
        f"{int(res[CONTROL]['cands'].elongated.sum())} → "
        f"{int(res['dr4']['cands'].elongated.sum())}. "
        "This is the expected outcome, since DR4's proper-motion errors are ~2.9× smaller while "
        "its source list in the halo sample is only 4% longer, and it is the result phase 4 "
        "alone could not prove.",
        "",
        "## Phase 4 (proper-motion anomalies)",
        "",
        head.to_markdown(disable_numparse=True),
        "",
        f"- Streams detected in DR4 but not DR3 ({len(gain_total)}): "
        f"{fmt(sorted(gain_total)) or 'none'}. Lost: {fmt(sorted(lost)) or 'none'}.",
        f"- Already detected with DR3 errors on DR4 sources ({len(gain_sources)}): "
        f"{fmt(sorted(gain_sources)) or 'none'}.",
        f"- Detected only once DR4 precision is added ({len(gain_precision)}): "
        f"{fmt(sorted(gain_precision)) or 'none'}"
        + (f" (of these, {fmt(sorted(lost_control))} is also found in DR3 but lost in the "
           "control: a borderline case)" if lost_control else "") + ".",
        f"- Median change in member recall: {d_src:+.3f} from sources/reduction, "
        f"{d_prec:+.3f} from precision.",
        "",
        "## Proper-motion widths",
        "",
        f"Intrinsic PM dispersion around a cubic track, fitted by maximum likelihood with each "
        f"star's own error, on the same {int(wp.n.dr3.median())} (median) stars per stream "
        f"for {len(wp)} streams with ≥ {compare.MIN_MEMBERS} common members. Intrinsic widths "
        f"should not depend on the release, and they do not: the median DR4/DR3 ratio is "
        f"{sigma_ratio:.2f}. Most STREAMFINDER widths here (median "
        f"{wp.sigma.dr4.median():.2f} mas/yr) are larger than DR3 errors, because they include "
        "distance spread along the stream, track misfit and contaminants, so DR3 already "
        "resolves them; for those the interval narrows by only "
        f"{ci_gain_all:.2f}× (median), as it is limited by the number of members.",
        "",
        f"The gain is in the {len(thin)} streams whose width is below the typical DR3 per-star "
        f"error. There the 95% interval on the width is {ci_gain_thin:.1f}× narrower in DR4:",
        "",
        wtab.to_markdown(),
        "",
        "## Phase 5 (integrals of motion)",
        "",
        "Phase 5 has no degraded control (it would need degraded radial velocities too); its "
        "comparison is in [iom.md](iom.md): 2.1× more 6D halo stars and 1.6× tighter "
        "integrals in DR4. Stability of significant clusters on the "
        f"{n_common6d:,} stars that are in both 6D halo samples:",
        "",
        stab.to_markdown(index=False),
        "",
        "The Helmi streams are stable across releases. GSE clusters are not: HDBSCAN splits GSE "
        "into small pieces whose boundaries move with the data, so the stable unit is the "
        "region, not the individual cluster.",
        "",
        "## Per stream (phase 4, common members)",
        "",
        pert.to_markdown(index=False),
        "",
    ]
    (ROOT / "docs" / "comparison.md").write_text("\n".join(text))
    print("\n".join(text[18:40]))


if __name__ == "__main__":
    main()
