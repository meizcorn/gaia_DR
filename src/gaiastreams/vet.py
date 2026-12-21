"""Phase 7: vetting stream candidates from the phase 4 DR4 run.

Each candidate (a DBSCAN group of high-z stars) is compared with field stars from the same
part of the sky, and every test is run on the same pipeline's clusters that match known streams
(positive controls), so a test is only trusted where it passes real streams.

* **CMD**: members against an empirical old, metal-poor locus (M92 or M13 members from the DR4
  halo sample itself, dereddened), scanning the distance modulus. Statistic: the largest binomial
  excess of members inside the locus band over field stars; p-value from random field subsets of
  the same size, scanned the same way (so the distance search is paid for).
* **Parallax**: members' weighted mean parallax vs the one implied by the best distance modulus.
* **Artefacts, metallicity, RR Lyrae**: from DR4 archive tables, see ``archive_extras``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .paths import DATA, RAW

OUT = DATA / "processed" / "vetting"
DM_GRID = np.arange(13.0, 19.51, 0.05)
MG_BINS = np.arange(-2.0, 6.01, 0.25)
FIELD_N = 4000
N_RANDOM = 300
W_FLOOR = 0.04        # mag, minimum half-width of the locus band in BP-RP
W_SCALE = 2.0         # band half-width = W_SCALE x robust colour scatter at that magnitude
A_G, E_BPRP = 0.86, 0.45  # per unit A0 (Gaia DR3 documentation, typical old star)
A0_FLOOR = 0.125      # DR4 TGE map exceeds 3.1 E(B-V) of M92 and M13 by 0.13 / 0.12 mag, and
#                       its median at |b| > 60 deg is 0.134: a floor, subtracted (clipped at 0)
PLX_SYS = 0.01        # mas, added in quadrature to the mean-parallax error (DR4 systematics)
DISC_VPHI = (170.0, 260.0)  # km/s; above ~260 no disc orbit fits
DISC_RESID = 40.0     # km/s
FIELD_DPM = 1.5       # mas/yr: field stars are drawn from this PM disc around the candidate
CLUSTERS = {  # name: ra, dec, pmra, pmdec, distance modulus, E(B-V) (Harris 2010; Vasiliev &
    # Baumgardt 2021)
    "M92": (259.2808, 43.1359, -4.93, -0.57, 14.59, 0.02),
    "M13": (250.4218, 36.4598, -3.15, -2.57, 14.33, 0.02),
}


# --------------------------------------------------------------------------- data access

def halo_rows(where: str, columns: str | None = None) -> pd.DataFrame:
    import duckdb

    cols = columns or ("source_id, ra, dec, l, b, parallax, parallax_error, pmra, pmra_error, "
                       "pmdec, pmdec_error, ruwe, phot_g_mean_mag, phot_bp_mean_mag, "
                       "phot_rp_mean_mag, nu_eff_used_in_astrometry, pseudocolour, ecl_lat, "
                       "astrometric_params, tentative_parallax_bias")
    return duckdb.sql(f"SELECT {cols} FROM read_parquet('{RAW}/halo/dr4/hpx2_*.parquet') "
                      f"WHERE {where}").df()


def by_ids(ids) -> pd.DataFrame:
    import duckdb

    duckdb.register("ids_", pd.DataFrame({"sid": np.asarray(ids, dtype="int64")}))
    df = halo_rows("source_id IN (SELECT sid FROM ids_)")
    duckdb.unregister("ids_")
    return df


def sky_box(ra, dec, radius: float) -> str:
    """SQL condition for a box enclosing a circle (refined later by exact separation)."""
    cosd = max(np.cos(np.radians(min(abs(dec) + radius, 89.0))), 0.02)
    dra = min(radius / cosd, 180.0)
    cond = f"dec BETWEEN {dec - radius} AND {dec + radius}"
    lo, hi = ra - dra, ra + dra
    if dra >= 180 or dec + radius > 89 or dec - radius < -89:
        return cond
    if lo < 0:
        return f"{cond} AND (ra > {lo + 360} OR ra < {hi})"
    if hi > 360:
        return f"{cond} AND (ra > {lo} OR ra < {hi - 360})"
    return f"{cond} AND ra BETWEEN {lo} AND {hi}"


def separation(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = (np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def field_sample(members: pd.DataFrame, n: int = FIELD_N, seed: int = 0,
                 dpm: float = FIELD_DPM, exclude=None) -> pd.DataFrame:
    """Random stars of the DR4 halo sample in the members' sky region with proper motion within
    ``dpm`` of the members' median PM, excluding the members and ``exclude`` (e.g. all high-z
    stars). Region: circle around the members' centroid out to the farthest member + 0.5 deg.

    Matching the PM matters: a field with any PM is dominated by the disc, and any halo-PM
    selection would then look old and metal-poor."""
    ra0, dec0 = circular_mean(members.ra, members.dec)
    rad = float(separation(members.ra, members.dec, ra0, dec0).max()) + 0.5
    df = halo_rows(sky_box(ra0, dec0, rad))
    pm0 = members.pmra.median(), members.pmdec.median()
    drop = set(members.source_id) | set(exclude if exclude is not None else [])
    df = df[(separation(df.ra, df.dec, ra0, dec0) < rad)
            & (np.hypot(df.pmra - pm0[0], df.pmdec - pm0[1]) < dpm)
            & ~df.source_id.isin(drop)]
    df = df.dropna(subset=["phot_bp_mean_mag", "phot_rp_mean_mag"])
    return df.sample(min(n, len(df)), random_state=seed).reset_index(drop=True)


def circular_mean(ra, dec):
    ra, dec = np.radians(np.asarray(ra)), np.radians(np.asarray(dec))
    v = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]).mean(0)
    return float(np.degrees(np.arctan2(v[1], v[0])) % 360), float(
        np.degrees(np.arcsin(v[2] / np.linalg.norm(v))))


# --------------------------------------------------------------------------- extinction

@dataclass
class Extinction:
    """DR4 total Galactic extinction map (A0), optimum HEALPix level per region."""

    table: pd.DataFrame  # healpix_level, healpix_id, a0

    def a0(self, ra, dec) -> np.ndarray:
        import astropy.units as u
        from astropy_healpix import HEALPix

        out = np.full(len(np.atleast_1d(ra)), np.nan)
        for level, t in self.table.groupby("healpix_level"):
            hp = HEALPix(nside=2**int(level), order="nested")
            pix = hp.lonlat_to_healpix(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg)
            look = pd.Series(t.a0.to_numpy(), index=t.healpix_id.to_numpy())
            val = look.reindex(pix).to_numpy()
            out = np.where(np.isnan(out), val, out)
        return np.clip(np.nan_to_num(out, nan=A0_FLOOR) - A0_FLOOR, 0, None)


def deredden(df: pd.DataFrame, ext: Extinction | None, ebv: float | None = None):
    """Dereddened G and BP-RP. ``ebv`` overrides the map (for the reference clusters)."""
    g = df.phot_g_mean_mag.to_numpy(np.float64)
    c = (df.phot_bp_mean_mag - df.phot_rp_mean_mag).to_numpy(np.float64)
    a0 = np.full(len(df), 3.1 * ebv) if ebv is not None else ext.a0(df.ra, df.dec)
    return g - A_G * a0, c - E_BPRP * a0


# --------------------------------------------------------------------------- locus

@dataclass
class Locus:
    """Ridge line BP-RP(M_G) of a cluster and the colour scatter vs apparent G."""

    name: str
    mg: np.ndarray
    colour: np.ndarray
    g_app: np.ndarray
    scatter: np.ndarray

    def colour_at(self, mg):
        return np.interp(mg, self.mg, self.colour, left=np.nan, right=np.nan)

    def width_at(self, g):
        return np.maximum(W_SCALE * np.interp(g, self.g_app, self.scatter), W_FLOOR)


def build_locus(name: str) -> Locus:
    """Members within 0.04-0.2 deg (core avoided: crowding) and 0.5 mas/yr of the cluster PM.
    Ridge: median colour per M_G bin; brighter than M_G = 2 only stars redder than 0.45 are
    used, so the blue horizontal branch does not pull the giant branch."""
    ra, dec, pmra, pmdec, dm, ebv = CLUSTERS[name]
    d = halo_rows(sky_box(ra, dec, 0.25))
    r = separation(d.ra, d.dec, ra, dec)
    m = d[(r > 0.04) & (r < 0.2) & (np.hypot(d.pmra - pmra, d.pmdec - pmdec) < 0.5)]
    m = m.dropna(subset=["phot_bp_mean_mag", "phot_rp_mean_mag"])
    g0, c0 = deredden(m, None, ebv)
    mg = g0 - dm
    keep = ~((mg < 2) & (c0 < 0.45))
    mg, c0 = mg[keep], c0[keep]
    centres, ridge, scat, gapp = [], [], [], []
    for lo in MG_BINS[:-1]:
        s = (mg >= lo) & (mg < lo + 0.25)
        if s.sum() < 15:
            continue
        med = np.median(c0[s])
        centres.append(lo + 0.125)
        ridge.append(med)
        scat.append(1.4826 * np.median(np.abs(c0[s] - med)))
        gapp.append(lo + 0.125 + dm)
    ridge = pd.Series(ridge).rolling(3, center=True, min_periods=1).median().to_numpy()
    return Locus(name, np.array(centres), ridge, np.array(gapp), np.array(scat))


# --------------------------------------------------------------------------- tests

def in_band(g0, c0, g_app, dm, locus: Locus) -> np.ndarray:
    pred = locus.colour_at(g0 - dm)
    return np.abs(c0 - pred) < locus.width_at(g_app)


def scan_dm(g0, c0, g_app, field, locus: Locus) -> tuple[np.ndarray, np.ndarray]:
    """Binomial z of in-band members over the field rate, per distance modulus."""
    fg0, fc0, fg = field
    n = len(g0)
    z = np.full(len(DM_GRID), -np.inf)
    k_all = np.zeros(len(DM_GRID))
    for i, dm in enumerate(DM_GRID):
        covered = np.isfinite(locus.colour_at(g0 - dm))
        if covered.sum() < max(5, 0.5 * n):
            continue
        fcov = np.isfinite(locus.colour_at(fg0 - dm))
        p = in_band(fg0[fcov], fc0[fcov], fg[fcov], dm, locus).mean()
        p = min(max(p, 1.0 / fcov.sum()), 0.999)
        k = in_band(g0[covered], c0[covered], g_app[covered], dm, locus).sum()
        m = covered.sum()
        z[i] = (k - m * p) / np.sqrt(m * p * (1 - p))
        k_all[i] = k / m
    return z, k_all


def cmd_test(members: pd.DataFrame, field: pd.DataFrame, ext: Extinction, loci: list[Locus],
             n_random: int = N_RANDOM, seed: int = 0) -> dict:
    """Best locus and distance modulus, the max z, and its p-value against random field
    subsets of the same size (the same scan over loci and DM)."""
    m = members.dropna(subset=["phot_bp_mean_mag", "phot_rp_mean_mag"])
    g0, c0 = deredden(m, ext)
    g = m.phot_g_mean_mag.to_numpy()
    fg0, fc0 = deredden(field, ext)
    f = (fg0, fc0, field.phot_g_mean_mag.to_numpy())
    best = {"z_cmd": -np.inf}
    for locus in loci:
        z, frac = scan_dm(g0, c0, g, f, locus)
        i = int(np.argmax(z))
        if z[i] > best["z_cmd"]:
            best = {"z_cmd": float(z[i]), "dm": float(DM_GRID[i]), "locus": locus.name,
                    "in_band": float(frac[i])}
    rng = np.random.default_rng(seed)
    null = np.empty(n_random)
    n = len(m)
    for j in range(n_random):
        idx = rng.choice(len(field), size=min(n, len(field) // 2), replace=False)
        rest = np.setdiff1d(np.arange(len(field)), idx)
        ff = (fg0[rest], fc0[rest], f[2][rest])
        null[j] = max(np.max(scan_dm(fg0[idx], fc0[idx], f[2][idx], ff, lc)[0]) for lc in loci)
    best["p_cmd"] = float((1 + (null >= best["z_cmd"]).sum()) / (1 + n_random))
    best["n_cmd"] = n
    return best


def parallax_test(members: pd.DataFrame, dm: float, ext: Extinction, locus: Locus) -> dict:
    """Weighted mean parallax (DR4 bias-corrected) of the members inside the locus band at the
    best distance modulus, vs the parallax implied by that modulus. Members off the band are
    mostly field stars at the same PM and are left out."""
    from . import quality

    m = members.dropna(subset=["phot_bp_mean_mag", "phot_rp_mean_mag"])
    g0, c0 = deredden(m, ext)
    band = in_band(g0, c0, m.phot_g_mean_mag.to_numpy(), dm, locus)
    m = m[band]
    plx = m.parallax - quality.parallax_bias(m, "dr4")
    w = 1 / m.parallax_error**2
    mean = float((plx * w).sum() / w.sum())
    err = float(np.hypot(1 / np.sqrt(w.sum()), PLX_SYS))
    pred = 1 / (10 ** (dm / 5 + 1) / 1000)  # mas
    return {"n_band": int(band.sum()), "plx_mean": mean, "plx_err": err, "plx_pred": pred,
            "plx_pull": (mean - pred) / err}


def tangential_velocity(pmra, pmdec, dm) -> float:
    """km/s (heliocentric, not corrected for solar reflex)."""
    d_kpc = 10 ** (dm / 5 + 1) / 1000
    return float(4.74047 * np.hypot(pmra, pmdec) * d_kpc)


def implied_rotation(ra, dec, pmra, pmdec, dm) -> dict:
    """Galactocentric v_phi that best reproduces the observed PM at the CMD distance, assuming
    v_R = v_z = 0 (radial velocity unknown), and the PM residual of that fit. Halo debris
    usually has |v_phi| well below disc rotation; v_phi within DISC_VPHI with a residual below
    DISC_RESID points to (thick-)disc stars: disc substructure or a failure of the smooth
    background, not a halo stream. On the positive controls this flags the Anticenter Stream
    (disc origin) and PS1-D, and not Pal 5 or Phoenix (which a looser cut did).
    """
    import astropy.coordinates as coord
    import astropy.units as u

    d = 10 ** (dm / 5 + 1) / 1000
    c = coord.SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=d * u.kpc)
    g = c.transform_to(coord.Galactocentric())
    x, y = g.x.to_value(u.kpc), g.y.to_value(u.kpc)
    R = np.hypot(x, y)
    vphi = np.arange(-400.0, 400.1, 5.0)
    # astropy frame: disc rotation is +y at the Sun (x < 0), i.e. clockwise seen from +z
    vx = vphi * (y / R)
    vy = vphi * (-x / R)
    gal = coord.SkyCoord(x=np.full_like(vphi, x) * u.kpc, y=np.full_like(vphi, y) * u.kpc,
                         z=np.full_like(vphi, g.z.to_value(u.kpc)) * u.kpc,
                         v_x=vx * u.km / u.s, v_y=vy * u.km / u.s,
                         v_z=np.zeros_like(vphi) * u.km / u.s, frame=coord.Galactocentric())
    icrs = gal.transform_to(coord.ICRS())
    res = np.hypot(icrs.pm_ra_cosdec.to_value(u.mas / u.yr) - pmra,
                   icrs.pm_dec.to_value(u.mas / u.yr) - pmdec)
    i = int(np.argmin(res))
    return {"vphi": float(vphi[i]), "vphi_pm_residual": float(res[i]),
            "vtan_residual_kms": float(4.74047 * res[i] * d), "distance_kpc": d}
