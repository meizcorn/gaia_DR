"""Phase 7: vet the DR4 phase 4 candidates (docs/vetting.md, docs/img/vetting.png).

    python scripts/vet_candidates.py

Unmatched elongated candidates are vetted together with the elongated clusters that match
known streams (positive controls) using the same tests. Archive extras (one upload query and
one RR Lyrae query) are cached in data.nosync/processed/vetting/.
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

from gaiastreams import anomaly, archive, vet  # noqa: E402

ANOM = anomaly.OUT / "dr4"
IMG = ROOT / "docs" / "img"
N_FIELD_ARCHIVE = 600       # field stars per candidate sent to the archive
RRL_DPM = 0.5               # mas/yr, RR Lyrae PM match to a candidate (plus their PM error)
RRL_SKY = 0.3               # deg, RR Lyrae within this distance of a member star


def build_sets():
    cands = pd.read_parquet(ANOM / "candidates.parquet")
    stars = pd.read_parquet(ANOM / "anomalous_stars.parquet")
    sel = cands[cands.elongated].copy()
    sel["role"] = np.where(sel.known, "control", "candidate")
    return sel, stars


def members_and_fields(sel, stars):
    path = vet.OUT / "members_fields.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    hi = stars.source_id.unique()
    out = {}
    for cid in sel.cluster:
        m = vet.by_ids(stars[stars.cluster == cid].source_id.unique())
        out[cid] = (m, vet.field_sample(m, exclude=hi))
    path.write_bytes(pickle.dumps(out))
    return out


def archive_extras(mf):
    """XP astrophysical parameters and scan-angle statistics for members and a field subset."""
    path = vet.OUT / "archive_extras.parquet"
    if path.exists():
        return pd.read_parquet(path)
    from astropy.table import Table

    ids = set()
    for m, f in mf.values():
        ids |= set(m.source_id) | set(f.source_id[:N_FIELD_ARCHIVE])
    up = Table({"source_id": np.array(sorted(ids), dtype=np.int64)})
    t = archive.query(
        "SELECT u.source_id, x.mh_gspphot, x.mh_gspphot_lower, x.mh_gspphot_upper, "
        "x.teff_gspphot, x.logg_gspphot, s.astro_scanangle_ampl35_over_error, "
        "s.astro_scanangle_red_chi2 "
        "FROM tap_upload.ids AS u "
        "LEFT JOIN gaiadr4.ap_xp AS x ON x.source_id = u.source_id "
        "LEFT JOIN gaiadr4.spurious_signal AS s ON s.source_id = u.source_id",
        "vet_extras", timeout=3600, upload=up, upload_name="ids")
    df = t.to_pandas()
    df.to_parquet(path, index=False)
    return df


def rr_lyrae():
    path = vet.OUT / "rrlyrae_halo.parquet"
    if path.exists():
        return pd.read_parquet(path)
    t = archive.query(
        "SELECT r.source_id, g.ra, g.dec, g.pmra, g.pmra_error, g.pmdec, g.pmdec_error, "
        "r.int_average_g, r.metallicity, r.metallicity_error, r.pf "
        "FROM gaiadr4.vari_rrlyrae AS r JOIN gaiadr4.gaia_source AS g "
        "ON g.source_id = r.source_id WHERE ABS(g.b) > 28", "vet_rrl", timeout=3600)
    df = t.to_pandas()
    df.to_parquet(path, index=False)
    return df


def rrl_test(m, cand, rrl, ext):
    """RR Lyrae near the members' sky positions with the candidate's PM; distance moduli from
    M_G = 0.32 [Fe/H] + 1.11 (Muraveva+2018), [Fe/H] = -1.6 where not measured."""
    from scipy.spatial import cKDTree

    def unit(ra, dec):
        ra, dec = np.radians(ra), np.radians(dec)
        return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

    near = cKDTree(unit(m.ra, m.dec)).query(unit(rrl.ra, rrl.dec),
                                            distance_upper_bound=np.radians(RRL_SKY))[0]
    pm_tol = RRL_DPM + np.hypot(rrl.pmra_error, rrl.pmdec_error)
    r = rrl[np.isfinite(near) & (np.hypot(rrl.pmra - cand.pmra, rrl.pmdec - cand.pmdec) < pm_tol)]
    if not len(r):
        return {"n_rrl": 0, "dm_rrl": np.nan, "feh_rrl": np.nan}
    feh = r.metallicity.fillna(-1.6)
    a0 = ext.a0(r.ra.to_numpy(), r.dec.to_numpy())
    dm = r.int_average_g - vet.A_G * a0 - (0.32 * feh + 1.11)
    return {"n_rrl": len(r), "dm_rrl": float(np.median(dm)),
            "feh_rrl": float(np.median(r.metallicity)) if r.metallicity.notna().any()
            else np.nan}


def metallicity_test(m, f, extras):
    """GSP-Phot [M/H] of members vs PM-matched field: medians, robust spreads and coverage."""
    x = extras.drop_duplicates("source_id").set_index("source_id")
    mm = x.reindex(m.source_id).mh_gspphot.dropna()
    ff = x.reindex(f.source_id[:N_FIELD_ARCHIVE]).mh_gspphot.dropna()

    def spread(v):
        return float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) > 4 else np.nan

    return {"n_mh": len(mm), "mh_cov": len(mm) / max(len(m), 1),
            "mh_med": float(mm.median()) if len(mm) else np.nan, "mh_spread": spread(mm),
            "mh_field_med": float(ff.median()) if len(ff) else np.nan,
            "mh_field_spread": spread(ff)}


def artefact_test(m, f, extras):
    x = extras.drop_duplicates("source_id").set_index("source_id")
    sm = x.reindex(m.source_id).astro_scanangle_ampl35_over_error
    sf = x.reindex(f.source_id[:N_FIELD_ARCHIVE]).astro_scanangle_ampl35_over_error
    return {"ecl_lat": float(m.ecl_lat.median()), "ruwe_med": float(m.ruwe.median()),
            "ruwe_field": float(f.ruwe.median()),
            "scan_cov": float(sm.notna().mean()),
            "scan_sig_frac": float((sm > 5).mean()) if sm.notna().any() else np.nan,
            "scan_sig_frac_field": float((sf > 5).mean()) if sf.notna().any() else np.nan}


def dr3_scores(ids) -> pd.Series:
    """Phase 4 DR3 z of the given source_ids (read once, filtered while reading)."""
    import duckdb

    duckdb.register("ids_", pd.DataFrame({"sid": np.asarray(sorted(ids), dtype="int64")}))
    z = duckdb.sql(f"""SELECT source_id, MAX(z) AS z
        FROM read_parquet('{anomaly.OUT}/dr3/z/*.parquet')
        WHERE source_id IN (SELECT sid FROM ids_) GROUP BY source_id""").df()
    return z.set_index("source_id").z


def dr3_persistence(m, f, z3):
    """Phase 4 DR3 scores of the same source_ids: fraction with z > 2, members vs field."""
    zm = z3.reindex(m.source_id).dropna()
    zf = z3.reindex(f.source_id).dropna()
    return {"dr3_z2": float((zm > 2).mean()) if len(zm) else np.nan,
            "dr3_z2_field": float((zf > 2).mean()) if len(zf) else np.nan}


def is_disc_like(row) -> bool:
    lo, hi = vet.DISC_VPHI
    return lo < row.vphi < hi and row.vtan_residual_kms < vet.DISC_RESID


def verdict(row) -> str:
    if row.note:
        return f"known structure ({row.note.split(' (')[0]})"
    if row.p_cmd > 0.01 or row.z_cmd < 5:
        return "rejected: CMD not distinct from field"
    if abs(row.plx_pull) > 3:
        return "rejected: parallax disagrees with CMD distance"
    if is_disc_like(row):
        return "disc-like kinematics (not a halo stream)"
    return "survives"


def main():
    vet.OUT.mkdir(parents=True, exist_ok=True)
    ext = vet.Extinction(pd.read_parquet(vet.OUT / "tge_a0.parquet"))
    loci = [vet.build_locus(n) for n in vet.CLUSTERS]
    sel, stars = build_sets()
    mf = members_and_fields(sel, stars)
    extras = archive_extras(mf)
    rrl = rr_lyrae()
    z3 = dr3_scores(set().union(*(set(m.source_id) | set(f.source_id)
                                  for m, f in mf.values())))
    rows = []
    for _, cand in sel.iterrows():
        m, f = mf[cand.cluster]
        r = {"cluster": int(cand.cluster), "role": cand.role, "match": cand.match,
             "note": cand.note or "", "n": int(cand.n), "ra": cand.ra, "dec": cand.dec,
             "l": cand.l, "b": cand.b, "length": cand.length, "pmra": cand.pmra,
             "pmdec": cand.pmdec, "n_field": len(f)}
        r |= vet.cmd_test(m, f, ext, loci)
        locus = next(lc for lc in loci if lc.name == r["locus"])
        r |= vet.parallax_test(m, r["dm"], ext, locus)
        r |= vet.implied_rotation(cand.ra, cand.dec, cand.pmra, cand.pmdec, r["dm"])
        r |= rrl_test(m, cand, rrl, ext)
        r |= metallicity_test(m, f, extras)
        r |= artefact_test(m, f, extras)
        r |= dr3_persistence(m, f, z3)
        rows.append(r)
    res = pd.DataFrame(rows)
    res["note"] = res.note.fillna("")
    res["verdict"] = res.apply(verdict, axis=1)
    res.to_parquet(vet.OUT / "vetting.parquet", index=False)
    write_doc(res, mf, ext, loci)


def write_doc(res, mf, ext, loci):
    ctrl, cand = res[res.role == "control"], res[res.role == "candidate"]
    # ---- figure: CMDs of controls and candidates that are not known structures
    demo = ctrl[ctrl.match.isin(["GD-1", "Pal5", "ACS"])].sort_values("n", ascending=False)
    show = pd.concat([demo.drop_duplicates("match"),
                      cand[cand.note == ""].sort_values("n", ascending=False)])
    ncol = 4
    nrow = int(np.ceil(len(show) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.4 * nrow), layout="constrained",
                            squeeze=False)
    for ax, (_, r) in zip(axs.flat, show.iterrows(), strict=False):
        m, f = mf[r.cluster]
        g0, c0 = vet.deredden(m, ext)
        fg, fc = vet.deredden(f, ext)
        ax.scatter(fc, fg, s=1, c="0.8", rasterized=True)
        ax.scatter(c0, g0, s=4, c="C3", rasterized=True)
        lc = next(x for x in loci if x.name == r.locus)
        ax.plot(lc.colour, lc.mg + r.dm, "C0-", lw=1.2, label=f"{r.locus}, DM {r.dm:.2f}")
        dm_plx = 5 * np.log10(1000 / r.plx_mean) - 5 if r.plx_mean > 0 else np.nan
        if np.isfinite(dm_plx):
            ax.plot(lc.colour, lc.mg + dm_plx, "C2--", lw=1, label=f"parallax DM {dm_plx:.2f}")
        name = r.match if r.role == "control" else f"candidate {r.cluster}"
        ax.set(xlim=(-0.2, 1.8), ylim=(20.7, 14), xlabel="(BP−RP)₀", ylabel="G₀",
               title=f"{name} (n={r.n})\n{r.verdict}")
        ax.title.set_fontsize(9)
        ax.legend(fontsize=7, loc="lower left")
    for ax in axs.flat[len(show):]:
        ax.axis("off")
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / "vetting.png", dpi=100)

    ok = ctrl[(ctrl.p_cmd <= 0.01) & (ctrl.z_cmd >= 5)]
    disc_ctrl = ctrl[ctrl.apply(is_disc_like, axis=1)]
    rr = ctrl[ctrl.n_rrl >= 3]
    rr_ok = int(((rr.dm - rr.dm_rrl).abs() < 0.5).sum())
    persist = int((ctrl.dr3_z2 > 2 * ctrl.dr3_z2_field).sum())
    mh_tight = int((ctrl.mh_spread < ctrl.mh_field_spread).sum())
    surv = cand[cand.verdict == "survives"]
    plx_ok = ok[ok.plx_pull.abs() <= 3]
    cols = ["cluster", "n", "ra", "dec", "length", "pmra", "pmdec", "z_cmd", "dm",
            "distance_kpc", "plx_pull", "vphi", "vtan_residual_kms", "n_rrl", "dm_rrl",
            "n_mh", "mh_med", "mh_spread", "mh_field_spread", "dr3_z2", "dr3_z2_field",
            "verdict"]
    ctab = ctrl.sort_values("n", ascending=False)[["match"] + cols[1:]]
    text = [
        "# Phase 7: vetting the DR4 candidates",
        "",
        "Code: `src/gaiastreams/vet.py`, `scripts/vet_candidates.py`. Every test is run on the "
        f"{len(ctrl)} elongated DR4 clusters that match known streams (positive controls) and "
        f"on the {len(cand)} unmatched ones, against field stars from the same sky region with "
        f"proper motions within {vet.FIELD_DPM} mas/yr of the candidate (excluding all high-z "
        "stars).",
        "",
        "## Tests",
        "",
        "- **CMD**: dereddened members against an empirical old, metal-poor locus built from M92 "
        "and M13 members in the DR4 halo sample, scanning the distance modulus (13–19). "
        "Statistic: the largest binomial excess of members inside the locus band over the "
        f"field rate; p-value from {vet.N_RANDOM} random field subsets of the same size scanned "
        "the same way. Extinction: DR4 total Galactic extinction map (level 7), minus a "
        f"{vet.A0_FLOOR} mag floor measured on M92, M13 and |b| > 60°.",
        f"- **Parallax**: weighted mean (bias-corrected, {vet.PLX_SYS} mas systematic floor) of "
        "members inside the locus band vs the CMD distance.",
        "- **Kinematics**: the Galactocentric v_φ that best reproduces the mean PM at the CMD "
        f"distance if v_R = v_z = 0. {vet.DISC_VPHI[0]:g} < v_φ < {vet.DISC_VPHI[1]:g} km/s "
        "with a tangential residual "
        f"< {vet.DISC_RESID:g} km/s is flagged as disc-like rotation.",
        "- **RR Lyrae** (DR4 `vari_rrlyrae`) within 0.3° of a member and matching the PM: "
        "distance from M_G = 0.32 [Fe/H] + 1.11.",
        "- **Metallicity**: DR4 GSP-Phot [M/H] (`ap_xp`) of members vs the PM-matched field.",
        "- **Artefacts**: scan-angle amplitude significance (`spurious_signal`), RUWE, "
        "ecliptic latitude.",
        "- **DR3 persistence**: fraction of the same source_ids with DR3 phase 4 z > 2 "
        "(members vs field).",
        "",
        "## Positive controls",
        "",
        f"{len(ok)} of {len(ctrl)} known-stream clusters pass the CMD test (p ≤ 0.01, z ≥ 5) "
        f"and {len(plx_ok)} of those also pass the parallax test (|pull| ≤ 3). These rates "
        "set how far a failed test can be trusted: a candidate that fails is not rejected "
        "with certainty, but it fails a test most real streams pass.",
        "",
        "Calibration of each test on the controls:",
        "",
        f"- CMD: {len(ok)}/{len(ctrl)} pass; parallax: {len(plx_ok)}/{len(ok)} of those.",
        f"- Distance: for the {len(rr)} controls with ≥ 3 matched RR Lyrae, the CMD and RR "
        f"Lyrae moduli agree within 0.5 mag in {rr_ok} (median |Δ| "
        f"{(rr.dm - rr.dm_rrl).abs().median():.2f} mag). The CMD distance is the weakest "
        "test: beyond ~15 kpc only the turnoff region is above G = 20.5 and the fit is "
        "degenerate with the locus choice, and metal-rich Sagittarius debris does not fit "
        "either metal-poor locus.",
        f"- Disc-like kinematics flags {len(disc_ctrl)}: "
        f"{', '.join(disc_ctrl.match)} (the Anticenter Stream is of disc origin).",
        f"- DR3 persistence: members of {persist}/{len(ctrl)} controls have at least twice the "
        "field rate of DR3 z > 2.",
        f"- Metallicity: GSP-Phot [M/H] is not discriminating at G ≈ 19–20: members are tighter "
        f"than the field in only {mh_tight}/{len(ctrl)} controls, and absolute values are "
        "biased high for metal-poor stars (GD-1 comes out at ≈ −1). It is reported but not "
        "used in the verdict.",
        "",
        ctab.round(2).to_markdown(index=False),
        "",
        "## Candidates",
        "",
        cand.sort_values("n", ascending=False)[cols].round(2).to_markdown(index=False),
        "",
        "![vetting](img/vetting.png)",
        "",
        "## Survivors",
        "",
        *([f"- **Candidate {r.cluster}** at (α, δ) = ({r.ra:.2f}, {r.dec:.2f}), (l, b) = "
           f"({r.l:.1f}, {r.b:.1f}): {r.n} stars over {r.length:.1f}°, PM ({r.pmra:.2f}, "
           f"{r.pmdec:.2f}) mas/yr. CMD z = {r.z_cmd:.1f} with the {r.locus} locus at "
           f"{r.distance_kpc:.1f} kpc, parallax pull {r.plx_pull:+.1f}, implied v_φ "
           f"{r.vphi:.0f} km/s (not disc-like), [M/H] spread {r.mh_spread:.2f} vs field "
           f"{r.mh_field_spread:.2f}, DR3 persistence {r.dr3_z2:.2f} vs field "
           f"{r.dr3_z2_field:.2f}. Not in galstreams 1.2.1 or STREAMFINDER DR3; it still needs "
           "a literature check and spectroscopy before it can be called a new stream."
           for r in surv.itertuples()] or ["None."]),
        "",
        "## Verdicts",
        "",
        cand.verdict.value_counts().rename_axis("verdict").reset_index().to_markdown(
            index=False),
        "",
    ]
    (ROOT / "docs" / "vetting.md").write_text("\n".join(text))
    print("\n".join(text[30:]))


if __name__ == "__main__":
    main()
