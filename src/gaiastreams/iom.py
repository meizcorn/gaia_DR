"""Phase 5, method B: clustering in integrals-of-motion space for the 6D (radial velocity) sample.

Debris from one accreted satellite keeps similar energy and angular momentum long after it has
spread over the sky, so halo substructure shows up as clumps in (E, L_z, L_perp).

* **Sample**: halo-sample stars with a Gaia radial velocity, parallax / error > PLX_SNR_MIN and
  RV error < RV_ERR_MAX; distance = 1 / bias-corrected parallax. No foreground cut: the local
  halo is where the 6D sample lives.
* **Frame**: astropy's Galactocentric defaults (R0 = 8.122 kpc, z_sun = 20.8 pc,
  v_sun = (12.9, 245.6, 7.78) km/s). L_z > 0 is prograde (rotating with the disc).
* **Halo**: Toomre selection |v - v_LSR| > V_HALO km/s.
* **Potential**: McMillan (2017) via galpy, tabulated on an (R, z) grid. Actions from the Staeckel
  fudge with the focal length also tabulated (galpy's per-star estimate is ~20 ms each).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import quality
from .paths import RAW

log = logging.getLogger(__name__)

PLX_SNR_MIN = 5.0
RV_ERR_MAX = 10.0    # km/s
V_HALO = 210.0       # km/s
V_LSR = 232.8        # km/s, circular speed at the Sun in McMillan (2017)
RO, VO = 8.122, 232.8  # galpy natural units: kpc, km/s


# --------------------------------------------------------------------------- sample

def load_rv(release: str) -> pd.DataFrame:
    """6D-capable halo-sample stars with bias-corrected parallaxes."""
    import duckdb

    extra = {"dr3": "astrometric_params_solved", "dr4":
             "tentative_parallax_bias, unreliable_astrometry"}[release]
    df = duckdb.sql(f"""
        SELECT source_id, ra, dec, parallax, parallax_error, pmra, pmra_error, pmdec,
               pmdec_error, pmra_pmdec_corr, radial_velocity, radial_velocity_error,
               phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, nu_eff_used_in_astrometry,
               pseudocolour, ecl_lat, {extra}
        FROM read_parquet('{RAW}/halo/{release}/hpx2_*.parquet')
        WHERE radial_velocity IS NOT NULL AND radial_velocity_error < {RV_ERR_MAX}
          AND parallax / parallax_error > {PLX_SNR_MIN}""").df()
    df["parallax_corr"] = df.parallax - quality.parallax_bias(df, release)
    keep = df.parallax_corr / df.parallax_error > PLX_SNR_MIN
    if release == "dr4":
        keep &= ~df.unreliable_astrometry.fillna(False).astype(bool)
    return df[keep].reset_index(drop=True)


def galactocentric(ra, dec, plx, pmra, pmdec, rv) -> dict[str, np.ndarray]:
    """Galactocentric Cartesian position (kpc) and velocity (km/s)."""
    import astropy.coordinates as coord
    import astropy.units as u

    c = coord.SkyCoord(ra=np.asarray(ra) * u.deg, dec=np.asarray(dec) * u.deg,
                       distance=(1 / np.asarray(plx)) * u.kpc,
                       pm_ra_cosdec=np.asarray(pmra) * u.mas / u.yr,
                       pm_dec=np.asarray(pmdec) * u.mas / u.yr,
                       radial_velocity=np.asarray(rv) * u.km / u.s)
    g = c.transform_to(coord.Galactocentric())
    return {"x": g.x.to_value(u.kpc), "y": g.y.to_value(u.kpc), "z": g.z.to_value(u.kpc),
            "vx": g.v_x.to_value(u.km / u.s), "vy": g.v_y.to_value(u.km / u.s),
            "vz": g.v_z.to_value(u.km / u.s)}


def is_halo(g: dict[str, np.ndarray]) -> np.ndarray:
    """Toomre halo selection. The disc rotates in +y at the Sun in astropy's frame."""
    return np.sqrt(g["vx"] ** 2 + (g["vy"] - V_LSR) ** 2 + g["vz"] ** 2) > V_HALO


# --------------------------------------------------------------------------- potential

@dataclass
class Potential:
    """McMillan17 potential and Staeckel focal length tabulated on (R, |z|)."""

    R: np.ndarray
    z: np.ndarray
    phi: np.ndarray     # (km/s)^2
    delta: np.ndarray   # natural units

    @classmethod
    def build(cls, r_max: float = 40.0, z_max: float = 40.0, n_phi: int = 120,
              n_delta: int = 30) -> Potential:
        from galpy.actionAngle import estimateDeltaStaeckel
        from galpy.potential import evaluatePotentials
        from galpy.potential.mwpotentials import McMillan17

        R = np.geomspace(0.05, r_max, n_phi)
        z = np.r_[0.0, np.geomspace(0.01, z_max, n_phi - 1)]
        RR, ZZ = np.meshgrid(R, z, indexing="ij")
        phi = evaluatePotentials(McMillan17, RR.ravel() / RO, ZZ.ravel() / RO,
                                 use_physical=False).reshape(RR.shape) * VO**2
        Rd = np.geomspace(0.5, r_max, n_delta)
        zd = np.r_[0.0, np.geomspace(0.1, z_max, n_delta - 1)]
        RRd, ZZd = np.meshgrid(Rd, zd, indexing="ij")
        delta = estimateDeltaStaeckel(McMillan17, RRd.ravel() / RO, ZZd.ravel() / RO,
                                      no_median=True).reshape(RRd.shape)
        pot = cls(R, z, phi, delta)
        pot._delta_grid = (Rd, zd)
        return pot

    def _interp(self, grid, values, R, z):
        from scipy.interpolate import RegularGridInterpolator

        f = RegularGridInterpolator(grid, values, bounds_error=False, fill_value=None)
        return f(np.column_stack([np.clip(R, grid[0][0], grid[0][-1]),
                                  np.clip(np.abs(z), grid[1][0], grid[1][-1])]))

    def phi_at(self, R, z):
        return self._interp((self.R, self.z), self.phi, R, z)

    def delta_at(self, R, z):
        return self._interp(self._delta_grid, self.delta, R, z)


def integrals(g: dict[str, np.ndarray], pot: Potential, actions: bool = True) -> pd.DataFrame:
    """E (km^2/s^2), L_z (prograde > 0), L_perp (kpc km/s); with ``actions`` also J_R, J_z
    (kpc km/s) and the orbital eccentricity (Staeckel)."""
    x, y, z, vx, vy, vz = (g[k] for k in ("x", "y", "z", "vx", "vy", "vz"))
    R = np.hypot(x, y)
    Lx, Ly, Lz = y * vz - z * vy, z * vx - x * vz, x * vy - y * vx
    out = pd.DataFrame({
        "E": pot.phi_at(R, z) + 0.5 * (vx**2 + vy**2 + vz**2),
        "Lz": -Lz,  # astropy frame: disc has L_z < 0; flip so prograde is positive
        "Lperp": np.hypot(Lx, Ly), "R": R, "zgc": z,
        "vR": (x * vx + y * vy) / R, "vphi": -(x * vy - y * vx) / R})
    if actions:
        from galpy.actionAngle import actionAngleStaeckel
        from galpy.potential.mwpotentials import McMillan17

        delta = pot.delta_at(R, z)
        aa = actionAngleStaeckel(pot=McMillan17, delta=0.45, c=True)
        bound = out.E.to_numpy() < 0
        jr = np.full(len(R), np.nan)
        jz = np.full(len(R), np.nan)
        ecc = np.full(len(R), np.nan)
        if bound.any():
            # galpy wants vT > 0 for prograde in a right-handed frame
            res = aa(R[bound] / RO, out.vR.to_numpy()[bound] / VO,
                     out.vphi.to_numpy()[bound] / VO, z[bound] / RO, vz[bound] / VO,
                     delta=delta[bound])
            jr[bound] = res[0] * RO * VO
            jz[bound] = res[2] * RO * VO
            ecc[bound] = aa.EccZmaxRperiRap(
                R[bound] / RO, out.vR.to_numpy()[bound] / VO, out.vphi.to_numpy()[bound] / VO,
                z[bound] / RO, vz[bound] / VO, delta=delta[bound])[0]
        out["JR"] = jr
        out["Jz"] = jz
        out["ecc"] = ecc
    return out


# --------------------------------------------------------------------------- clustering

# fixed scales so DR3 and DR4 live in the same clustering space
SCALE = {"E": (-2.8e5, 0.0), "Lz": (-4500.0, 4500.0), "Lperp": (0.0, 5000.0)}
FEATURES = list(SCALE)
MIN_CLUSTER = 20
MIN_SAMPLES = 10
N_ARTIFICIAL = 20
MAHA = 2.13          # region of a cluster: Mahalanobis distance in scaled space
SIG_MIN = 3.0        # calibrated on clusters found in artificial halos (see docs/iom.md)


def in_box(iom: pd.DataFrame) -> np.ndarray:
    return np.all([(iom[k] > lo) & (iom[k] < hi) for k, (lo, hi) in SCALE.items()], axis=0)


def scaled(iom: pd.DataFrame) -> np.ndarray:
    return np.column_stack([(iom[k].to_numpy() - lo) / (hi - lo) * 2 - 1
                            for k, (lo, hi) in SCALE.items()])


def hdbscan_labels(x: np.ndarray) -> np.ndarray:
    from sklearn.cluster import HDBSCAN

    return HDBSCAN(min_cluster_size=MIN_CLUSTER, min_samples=MIN_SAMPLES,
                   cluster_selection_method="leaf").fit_predict(x)


def shuffle_groups(halo: pd.DataFrame) -> np.ndarray:
    """Group id per star: level-2 HEALPix pixel x distance tercile within that pixel."""
    from .halo import chunk_range

    pix = halo.source_id.to_numpy() // chunk_range(1)[0]
    dist = 1 / halo.parallax_corr.to_numpy()
    by_pix = pd.Series(dist).groupby(pix)
    rank = by_pix.rank(method="first").to_numpy() - 1
    tercile = (rank * 3 // by_pix.transform("size").to_numpy()).astype(int)
    return pix * 3 + tercile


def artificial_halos(halo: pd.DataFrame, pot: Potential, n: int = N_ARTIFICIAL,
                     seed: int = 0) -> list[np.ndarray]:
    """Scaled IoM of ``n`` smooth halos: radial velocities shuffled among halo stars at similar
    sky position and distance (``shuffle_groups``). This keeps the local geometry and the PM
    field but breaks the RV-PM correlation that makes debris clump in IoM. A global shuffle
    pairs stars with velocities that do not fit their location, gives a broader artificial halo
    and makes every cluster in a dense region look significant."""
    rng = np.random.default_rng(seed)
    groups = shuffle_groups(halo)
    order = np.argsort(groups, kind="stable")
    bounds = np.flatnonzero(np.diff(groups[order])) + 1
    rv0 = halo.radial_velocity.to_numpy()
    out = []
    for _ in range(n):
        rv = rv0.copy()
        for idx in np.split(order, bounds):
            rv[idx] = rv0[rng.permutation(idx)]
        g = galactocentric(halo.ra, halo.dec, halo.parallax_corr, halo.pmra, halo.pmdec, rv)
        io = integrals(g, pot, actions=False)
        out.append(scaled(io[in_box(io)]))
    return out


def significance(x: np.ndarray, labels: np.ndarray, art: list[np.ndarray]) -> pd.DataFrame:
    """Per cluster: stars of the data and of each artificial halo inside the cluster's
    Mahalanobis region; significance = (N - <N_art>) / sqrt(N + var(N_art))."""
    rows = []
    for k in np.unique(labels[labels >= 0]):
        m = x[labels == k]
        mu = m.mean(axis=0)
        icov = np.linalg.inv(np.cov(m.T) + 1e-9 * np.eye(x.shape[1]))

        def count(pts, mu=mu, icov=icov):
            d = pts - mu
            return int((np.einsum("ij,jk,ik->i", d, icov, d) < MAHA**2).sum())

        n = count(x)
        na = np.array([count(a) * len(x) / len(a) for a in art])  # same total as the data
        rows.append({"cluster": int(k), "members": int(len(m)), "n_region": n,
                     "n_art_mean": float(na.mean()), "n_art_std": float(na.std()),
                     "sig": float((n - na.mean()) / np.sqrt(n + na.var()))})
    return pd.DataFrame(rows)


def monte_carlo_errors(df: pd.DataFrame, pot: Potential, n_draw: int = 50,
                       seed: int = 0) -> pd.DataFrame:
    """Per-star std of E, L_z, L_perp from the astrometric and RV errors (PM correlation kept)."""
    rng = np.random.default_rng(seed)
    n = len(df)
    draws = {k: np.empty((n_draw, n)) for k in FEATURES}
    cov = np.zeros((n, 2, 2))
    cov[:, 0, 0] = df.pmra_error**2
    cov[:, 1, 1] = df.pmdec_error**2
    cov[:, 0, 1] = cov[:, 1, 0] = df.pmra_pmdec_corr * df.pmra_error * df.pmdec_error
    chol = np.linalg.cholesky(cov + 1e-12 * np.eye(2))
    for i in range(n_draw):
        pm = np.einsum("nij,nj->ni", chol, rng.standard_normal((n, 2)))
        plx = df.parallax_corr + df.parallax_error * rng.standard_normal(n)
        rv = df.radial_velocity + df.radial_velocity_error * rng.standard_normal(n)
        g = galactocentric(df.ra, df.dec, np.clip(plx, 0.05, None), df.pmra + pm[:, 0],
                           df.pmdec + pm[:, 1], rv)
        io = integrals(g, pot, actions=False)
        for k in FEATURES:
            draws[k][i] = io[k].to_numpy()
    return pd.DataFrame({f"sigma_{k}": draws[k].std(axis=0) for k in FEATURES},
                        index=df.source_id.to_numpy())


def run(release: str, pot: Potential) -> dict:
    """Halo 6D sample with integrals, HDBSCAN labels and cluster significances."""
    df = load_rv(release)
    g = galactocentric(df.ra, df.dec, df.parallax_corr, df.pmra, df.pmdec, df.radial_velocity)
    h = is_halo(g)
    halo = df[h].reset_index(drop=True)
    io = integrals({k: v[h] for k, v in g.items()}, pot)
    keep = in_box(io)
    art = artificial_halos(halo, pot)
    halo, io = halo[keep].reset_index(drop=True), io[keep].reset_index(drop=True)
    x = scaled(io)
    labels = hdbscan_labels(x)
    sig = significance(x, labels, art)
    stars = pd.concat([halo, io], axis=1).assign(cluster=labels)
    return {"stars": stars, "clusters": sig, "n_rv": len(df), "n_halo": int(h.sum())}


# --------------------------------------------------------------------------- labels

# Approximate literature regions (Koppelman+2019, Naidu+2020, Lovdal+2022, Ruiz-Lara+2022),
# written in L_z, L_perp and eccentricity only, since energies depend on the potential.
REGIONS = [
    ("Helmi streams", lambda c: (c.Lz > 800) & (c.Lz < 1600) & (c.Lperp > 1600) & (c.Lperp < 3200)),
    ("GSE", lambda c: (c.Lz.abs() < 700) & (c.ecc > 0.7)),
    ("Sequoia", lambda c: (c.Lz < -1500) & (c.ecc > 0.4)),
    ("Thamnos", lambda c: (c.Lz < -300) & (c.Lz >= -1500) & (c.ecc < 0.6)),
    ("prograde disc-like", lambda c: (c.Lz > 1500) & (c.ecc < 0.4)),
]


def describe_clusters(stars: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    """Median integrals per cluster and an approximate region label."""
    med = (stars[stars.cluster >= 0].groupby("cluster")
           [["E", "Lz", "Lperp", "JR", "Jz", "ecc"]].median().reset_index())
    out = clusters.merge(med, on="cluster")
    out["region"] = "other"
    for name, sel in reversed(REGIONS):
        out.loc[sel(out).to_numpy(), "region"] = name
    out["significant"] = out.sig > SIG_MIN
    return out
