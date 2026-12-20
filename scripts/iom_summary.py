"""Phase 5: integrals-of-motion clustering of the 6D halo sample, DR3 vs DR4 (docs/iom.md).

    python scripts/iom_summary.py
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gaiastreams import iom, known  # noqa: E402
from gaiastreams.paths import DATA  # noqa: E402

RELEASES = ["dr3", "dr4"]
OUT = DATA / "processed" / "iom"
IMG = ROOT / "docs" / "img"
N_NULL = 2
N_MC_STARS = 5000


READING = """\
## Reading the result

- **GSE** dominates: its radial, low-L_z debris is split by HDBSCAN into many small clusters
  stacked in energy, which is a known behaviour of density-based clustering on GSE.
- **Helmi streams** come out as one clean, significant clump at L_z ≈ 1100, L_⊥ ≈ 2100 in
  both releases, with 1.6× the members in DR4 and a higher significance.
- **Sequoia / retrograde high-energy debris** (L_z < −1500): 2 clusters in DR3, 6 in DR4,
  reaching L_z ≈ −2900, where DR3 has no significant group. **Thamnos** appears only in DR4.
- **"other"** clusters are mostly prograde, eccentric and low-L_⊥ (L_z 900–1600). That is where
  thick-disc stars leaking through the Toomre cut sit, so they are not claimed as new structures.
- The significance distribution of clusters in the artificial halos stays below ~3σ, so the
  3σ threshold costs a handful of false clusters per release (the 'expected false' row).

"""


def potential():
    path = DATA / "processed" / "mcmillan17_grid.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    pot = iom.Potential.build()
    path.write_bytes(pickle.dumps(pot))
    return pot


def null_calibration(release, pot):
    """Significances of clusters found in artificial halos (scored against the others)."""
    df = iom.load_rv(release)
    g = iom.galactocentric(df.ra, df.dec, df.parallax_corr, df.pmra, df.pmdec, df.radial_velocity)
    halo = df[iom.is_halo(g)].reset_index(drop=True)
    art = iom.artificial_halos(halo, pot, n=iom.N_ARTIFICIAL + N_NULL, seed=1)
    sigs = [iom.significance(art[j], iom.hdbscan_labels(art[j]), art[N_NULL:]).sig.to_numpy()
            for j in range(N_NULL)]
    return np.concatenate(sigs)


def stream_check(stars, members, release):
    """STREAMFINDER members in the 6D halo sample: how many share one significant cluster."""
    col = f"{release}_source_id"
    m = members.dropna(subset=[col]).assign(source_id=lambda d: d[col].astype("int64"))
    hit = stars.merge(m[["source_id", "name"]], on="source_id")
    sig = set(stars.loc[stars.significant, "cluster"])
    rows = []
    for name, s in hit.groupby("name"):
        in_sig = s[s.cluster.isin(sig)]
        best = int(in_sig.cluster.value_counts().iloc[0]) if len(in_sig) else 0
        rows.append({"stream": name, "in_6d_halo": len(s), "in_significant": len(in_sig),
                     "largest_shared_cluster": best})
    return pd.DataFrame(rows).sort_values("in_6d_halo", ascending=False)


def main():
    pot = potential()
    members = pd.read_parquet(known.LABELS / "streamfinder_members.parquet")
    res = {}
    for r in RELEASES:
        out = iom.run(r, pot)
        cl = iom.describe_clusters(out["stars"], out["clusters"])
        stars = out["stars"].merge(cl[["cluster", "significant", "region"]], on="cluster",
                                   how="left")
        stars["significant"] = stars.significant.fillna(False).astype(bool)
        (OUT / r).mkdir(parents=True, exist_ok=True)
        stars.to_parquet(OUT / r / "halo6d.parquet", index=False)
        cl.to_parquet(OUT / r / "clusters.parquet", index=False)
        null = null_calibration(r, pot)
        res[r] = {**out, "stars": stars, "clusters": cl, "null": null,
                  "streams": stream_check(stars, members, r)}

    # precision: the same stars in both releases
    common = np.intersect1d(res["dr3"]["stars"].source_id, res["dr4"]["stars"].source_id)
    pick = np.random.default_rng(0).choice(common, min(N_MC_STARS, len(common)), replace=False)
    err = {}
    for r in RELEASES:
        s = res[r]["stars"].set_index("source_id").loc[pick].reset_index()
        err[r] = iom.monte_carlo_errors(s, pot)

    # ---- figure
    fig, axs = plt.subplots(2, 3, figsize=(17, 10), layout="constrained")
    for row, r in enumerate(RELEASES):
        s, cl = res[r]["stars"], res[r]["clusters"]
        sig = s[s.significant]
        for col, (xk, yk) in enumerate((("Lz", "E"), ("Lz", "Lperp"))):
            ax = axs[row, col]
            ax.scatter(s[xk], s[yk], s=0.3, c="0.8", rasterized=True)
            ax.scatter(sig[xk], sig[yk], s=1.5, c=sig.cluster % 20, cmap="tab20",
                       rasterized=True)
            ax.set(xlabel="L_z [kpc km/s] (prograde > 0)",
                   ylabel="E [km²/s²]" if yk == "E" else "L_⊥ [kpc km/s]",
                   xlim=(-4500, 4500), ylim=iom.SCALE[yk],
                   title=f"{r.upper()}: {len(s):,} halo stars, "
                         f"{int(cl.significant.sum())} clusters > {iom.SIG_MIN:g}σ")
    ax = axs[0, 2]
    for r in RELEASES:
        ax.hist(np.log10(err[r].sigma_Lz), bins=60, histtype="step", lw=1.5, label=r.upper())
    ax.set(xlabel="log10 σ(L_z) [kpc km/s]", ylabel="stars",
           title=f"L_z uncertainty, same {len(pick):,} stars")
    ax.legend()
    ax = axs[1, 2]
    bins = np.linspace(-4, 8, 49)
    for r in RELEASES:
        ax.hist(res[r]["clusters"].sig, bins=bins, histtype="step", lw=1.5,
                label=f"{r.upper()} data", density=True)
        ax.hist(res[r]["null"], bins=bins, histtype="step", ls="--", lw=1,
                label=f"{r.upper()} artificial halo", density=True)
    ax.axvline(iom.SIG_MIN, color="k", lw=0.8)
    ax.set(xlabel="cluster significance [σ]", ylabel="density",
           title="Clusters in data vs in smooth artificial halos")
    ax.legend(fontsize=8)
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "iom.png", dpi=110)

    # ---- text
    head = {}
    for r in RELEASES:
        cl, null, s = res[r]["clusters"], res[r]["null"], res[r]["stars"]
        head[r.upper()] = {
            "6D stars (plx/σ > 5, σ_RV < 10 km/s)": f"{res[r]['n_rv']:,}",
            "halo (\\|v − v_LSR\\| > 210 km/s)": f"{res[r]['n_halo']:,}",
            "in clusters": f"{int((s.cluster >= 0).sum()):,}",
            "HDBSCAN clusters": len(cl),
            f"significant (> {iom.SIG_MIN:g}σ)": int(cl.significant.sum()),
            "expected false (from artificial halos)":
                f"{(null > iom.SIG_MIN).sum() / N_NULL:.1f}",
            "median σ(E) [km²/s²], common stars": f"{err[r].sigma_E.median():,.0f}",
            "median σ(L_z) [kpc km/s], common stars": f"{err[r].sigma_Lz.median():.1f}",
            "median σ(L_⊥) [kpc km/s], common stars": f"{err[r].sigma_Lperp.median():.1f}",
        }
    head = pd.DataFrame(head)
    regions = pd.DataFrame({
        r.upper(): res[r]["clusters"][res[r]["clusters"].significant].groupby("region").agg(
            clusters=("cluster", "size"), stars=("members", "sum")).astype(int)
            .apply(lambda x: f"{x.clusters} ({x.stars:,} stars)", axis=1)
        for r in RELEASES}).fillna("0")
    streams = res["dr3"]["streams"].merge(res["dr4"]["streams"], on="stream", how="outer",
                                          suffixes=("_dr3", "_dr4")).fillna(0)
    streams = streams[(streams.in_6d_halo_dr4 >= 3) | (streams.in_6d_halo_dr3 >= 3)]
    streams = streams.sort_values("in_6d_halo_dr4", ascending=False).astype(
        {c: int for c in streams.columns if c != "stream"})
    gain = {k: (err["dr3"][f"sigma_{k}"] / err["dr4"][f"sigma_{k}"]).median()
            for k in iom.FEATURES}
    text = [
        "# Phase 5: integrals-of-motion clustering (6D sample)",
        "",
        "Method B of the roadmap. Code: `src/gaiastreams/iom.py`; run with",
        "`scripts/iom_summary.py`.",
        "",
        "## Method",
        "",
        f"- **Sample**: halo-sample stars with a Gaia RV, ϖ/σ_ϖ > {iom.PLX_SNR_MIN:g} after the "
        f"parallax-bias correction and σ_RV < {iom.RV_ERR_MAX:g} km/s; distance = 1/ϖ. "
        f"Halo: |v − v_LSR| > {iom.V_HALO:g} km/s.",
        "- **Integrals**: E, L_z (prograde > 0), L_⊥ in the McMillan (2017) potential "
        "(galpy, tabulated on an (R, z) grid); J_R, J_z and eccentricity from the Stäckel fudge.",
        f"- **Clustering**: HDBSCAN (leaf, min_cluster_size {iom.MIN_CLUSTER}, min_samples "
        f"{iom.MIN_SAMPLES}) in (E, L_z, L_⊥) with fixed scales, identical for both releases.",
        f"- **Significance**: for each cluster, stars inside its Mahalanobis region "
        f"(d < {iom.MAHA:g}) in the data vs in {iom.N_ARTIFICIAL} artificial halos, in which "
        "radial velocities are shuffled among stars at similar sky position and distance "
        "(same level-2 HEALPix pixel and distance tercile). This keeps the geometry and the PM "
        "field and erases clumping in IoM. A global shuffle was tried first and rejected: it "
        "broadens the artificial halo and makes most clusters look significant.",
        f"- **Calibration**: HDBSCAN run on {N_NULL} artificial halos and scored the same way "
        "gives the significance of clusters found in structureless data; the 'expected false' "
        "row below is the number of such clusters above threshold per halo.",
        "",
        "![iom](img/iom.png)",
        "",
        "## Headline",
        "",
        head.to_markdown(disable_numparse=True),
        "",
        f"On the same {len(pick):,} stars, DR4 integrals are more precise by a median factor "
        f"{gain['E']:.1f} in E, {gain['Lz']:.1f} in L_z and {gain['Lperp']:.1f} in L_⊥.",
        "",
        "## Significant clusters by region",
        "",
        "Approximate literature regions in L_z, L_⊥ and eccentricity (Koppelman+2019, "
        "Naidu+2020, Lövdal+2022, Ruiz-Lara+2022), not fitted here. One structure such as GSE "
        "is split into many HDBSCAN clusters; grouping clusters into structures is left for "
        "phase 6.",
        "",
        regions.to_markdown(),
        "",
        "## STREAMFINDER streams in the 6D halo sample",
        "",
        "Members with a Gaia RV that pass the 6D and halo cuts, how many sit in significant "
        "clusters, and the largest number sharing one cluster. Most thin streams are too faint "
        "for Gaia RVs, so this is a weak test; DR4's deeper RV limit is what makes it possible "
        "at all.",
        "",
        streams.to_markdown(index=False),
        "",
        *READING.split("\n"),
        "## Caveats",
        "",
        "- Distances are 1/ϖ with ϖ/σ > 5, so the sample is local (median ~1–3 kpc beyond the "
        "phase 2 cut ϖ < 1 mas) and the distance bias is a few percent.",
        "- The Toomre cut removes halo stars on disc-like orbits and keeps some thick-disc stars.",
        "- Region labels are rough boxes; energies are potential-dependent and not used for "
        "labels.",
        "",
    ]
    (ROOT / "docs" / "iom.md").write_text("\n".join(text))
    print("\n".join(text[25:]))


if __name__ == "__main__":
    main()
