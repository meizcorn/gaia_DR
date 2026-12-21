"""Phase 4, method A: proper-motion anomaly detection in sky patches (Via Machinae-style).

A stream is a set of stars that are close on the sky *and* share a proper motion. The background
(the smooth halo plus thick disc) also varies across the sky, but slowly. So, per patch:

1. **Background model.** A conditional normalizing flow ``q(mu | xi, eta)`` learns the proper-motion
   distribution as a smooth function of position in a local tangent frame (xi, eta) around the
   patch centre. The flow is small and trained on all stars, so it cannot follow structure on the
   ~1 deg scale of a thin stream: it models the background.
2. **Local overdensity.** For each star, count neighbours in a box of half-width ``R_SKY`` on the
   sky and ``R_PM`` in proper motion (``n``), and the stars in the sky box alone (``N``). The flow
   predicts ``E = (N - 1) * P_box``, with ``P_box`` the flow probability of the PM box
   (3x3 quadrature). The score is the Poisson significance of ``n - 1`` given ``E``, as a z-score.

Patches are the level-2 HEALPix pixels of the halo sample; each star is scored once, in the
patch of its own pixel, using stars of the neighbouring pixels as context so that boxes near
the patch edge are complete. Both releases run with identical settings.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import halo, quality
from .paths import RAW

log = logging.getLogger(__name__)

R_SKY = 0.5        # deg, half-width of the sky box
R_PM = 0.5         # mas/yr, half-width of the proper-motion box
PM_CLIP = 30.0     # mas/yr; flow is trained on |mu - median| < PM_CLIP
CONTEXT = 1.0      # deg of context kept beyond the patch pixel
# Magellanic Clouds (centre ra, dec; radius deg): their discs are not stream territory and their
# ~10^7 stars would dominate both run time and the anomaly list, so they are masked.
MASKS = (((80.894, -69.756), 15.0), ((13.187, -72.829), 8.0))
PM_SNR_MIN = 3.0   # drop sources with PM consistent with zero: galaxies and QSOs cluster on the
                   # sky at mu = 0 and are the main false positives, mostly at G ~ 20
COLUMNS = ["source_id", "ra", "dec", "parallax", "parallax_error", "pmra", "pmra_error", "pmdec",
           "pmdec_error", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag",
           "nu_eff_used_in_astrometry", "pseudocolour", "ecl_lat"]
RELEASE_COLUMNS = {"dr3": ["astrometric_params_solved"],
                   "dr4": ["tentative_parallax_bias", "unreliable_astrometry"]}


# --------------------------------------------------------------------------- patch data

def _hp():
    from astropy_healpix import HEALPix

    return HEALPix(nside=2**halo.LEVEL, order="nested", frame="icrs")


def patch_centre(pixel: int):
    return _hp().healpix_to_skycoord(np.array([pixel]))[0]


def patch_radius(pixel: int) -> float:
    """Distance (deg) from the pixel centre to its furthest boundary point, plus CONTEXT."""
    hp = _hp()
    edge = hp.boundaries_skycoord(np.array([pixel]), step=16)[0]
    return float(edge.separation(patch_centre(pixel)).deg.max()) + CONTEXT


def in_mask(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra * u.deg, dec * u.deg)
    out = np.zeros(len(c), bool)
    for (r0, d0), radius in MASKS:
        out |= c.separation(SkyCoord(r0 * u.deg, d0 * u.deg)).deg < radius
    return out


def touches_mask(pixel: int) -> bool:
    """True if the patch (including its context) overlaps a masked region."""
    from astropy.coordinates import SkyCoord

    c = patch_centre(pixel)
    return any(c.separation(SkyCoord(r0, d0, unit="deg")).deg < radius + patch_radius(pixel)
               for (r0, d0), radius in MASKS)


def load_patch(release: str, pixel: int) -> pd.DataFrame:
    """Cleaned stars within ``patch_radius`` of the pixel centre, in the local frame.

    Adds xi, eta (deg), mu_xi, mu_eta (mas/yr), pm_err and ``core`` (star is in ``pixel``).
    Sources with proper motion below PM_SNR_MIN sigma are removed. Release ``dr4_dr3err`` reads
    DR4 and degrades its astrometry to DR3 precision (``degrade.py``) before any cut.
    """
    import astropy.units as u
    import pyarrow.parquet as pq
    from astropy.coordinates import SkyCoord

    from . import degrade

    data = degrade.data_release(release)
    hp = _hp()
    nb = hp.neighbours(pixel)
    pixels = sorted({pixel, *[int(p) for p in nb if p >= 0]})
    centre = patch_centre(pixel)
    radius = patch_radius(pixel)
    frames = []
    for p in pixels:  # filter each chunk as it is read: keeps peak memory near one chunk
        path = halo.chunk_path(data, p)
        if not path.exists():
            continue
        part = pq.read_table(path, columns=COLUMNS + RELEASE_COLUMNS[data]).to_pandas()
        sep = SkyCoord(part.ra.to_numpy() * u.deg, part.dec.to_numpy() * u.deg).separation(
            centre).deg
        part = part[sep < radius]
        frames.append(part[~in_mask(part.ra.to_numpy(), part.dec.to_numpy())])
    df = pd.concat(frames, ignore_index=True)
    if release != data:
        df = degrade.degrade(df)
    df = quality.clean(df, data)
    c = SkyCoord(ra=df.ra.to_numpy() * u.deg, dec=df.dec.to_numpy() * u.deg,
                 pm_ra_cosdec=df.pmra.to_numpy(np.float64) * u.mas / u.yr,
                 pm_dec=df.pmdec.to_numpy(np.float64) * u.mas / u.yr)
    local = c.transform_to(centre.skyoffset_frame())
    df["xi"] = local.lon.wrap_at(180 * u.deg).deg
    df["eta"] = local.lat.deg
    df["mu_xi"] = local.pm_lon_coslat.to_value(u.mas / u.yr)
    df["mu_eta"] = local.pm_lat.to_value(u.mas / u.yr)
    df["pm_err"] = np.sqrt((df.pmra_error**2 + df.pmdec_error**2) / 2)
    df = df[np.hypot(df.pmra / df.pmra_error, df.pmdec / df.pmdec_error) > PM_SNR_MIN]
    df["core"] = df.source_id.to_numpy() // halo.chunk_range(1)[0] == pixel
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- background flow

@dataclass
class FlowConfig:
    transforms: int = 3
    hidden: tuple[int, ...] = (64, 64)
    epochs: int = 12
    batch: int = 4096
    lr: float = 2e-3
    max_train: int = 600_000
    seed: int = 0


class BackgroundFlow:
    """Conditional neural-spline flow q(mu_xi, mu_eta | xi, eta) on standardised variables."""

    def __init__(self, config: FlowConfig | None = None):
        self.config = config or FlowConfig()

    def fit(self, pos: np.ndarray, pm: np.ndarray) -> BackgroundFlow:
        import torch
        import zuko

        cfg = self.config
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        med = np.median(pm, axis=0)
        ok = np.all(np.abs(pm - med) < PM_CLIP, axis=1)
        pos, pm = pos[ok], pm[ok]
        if len(pm) > cfg.max_train:
            idx = rng.choice(len(pm), cfg.max_train, replace=False)
            pos, pm = pos[idx], pm[idx]
        self.pos_scale = np.abs(pos).max(axis=0) + 1e-9
        self.pm_mean, self.pm_std = pm.mean(axis=0), pm.std(axis=0)
        x = torch.as_tensor(self._pm(pm), dtype=torch.float32)
        c = torch.as_tensor(pos / self.pos_scale, dtype=torch.float32)
        perm = rng.permutation(len(x))
        n_val = len(x) // 10
        val, train = perm[:n_val], perm[n_val:]
        self.flow = zuko.flows.NSF(features=2, context=2, transforms=cfg.transforms,
                                   hidden_features=cfg.hidden)
        opt = torch.optim.Adam(self.flow.parameters(), lr=cfg.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
        best, best_state = np.inf, None
        self.history = []
        for epoch in range(cfg.epochs):
            self.flow.train()
            order = torch.as_tensor(rng.permutation(train))
            for i in range(0, len(order), cfg.batch):
                b = order[i:i + cfg.batch]
                loss = -self.flow(c[b]).log_prob(x[b]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            self.flow.eval()
            with torch.no_grad():
                v = float(-self.flow(c[val]).log_prob(x[val]).mean())
            self.history.append(v)
            if v < best:
                best = v
                best_state = {k: t.clone() for k, t in self.flow.state_dict().items()}
            log.debug("epoch %d val nll %.4f", epoch, v)
        self.flow.load_state_dict(best_state)
        self.flow.eval()
        self.val_nll = best
        return self

    def _pm(self, pm):
        return (pm - self.pm_mean) / self.pm_std

    def log_density(self, pos: np.ndarray, pm: np.ndarray, chunk: int = 200_000) -> np.ndarray:
        """log q(mu | position) in (mas/yr)^-2."""
        import torch

        out = np.empty(len(pm))
        jac = np.log(self.pm_std).sum()
        with torch.no_grad():
            for i in range(0, len(pm), chunk):
                c = torch.as_tensor(pos[i:i + chunk] / self.pos_scale, dtype=torch.float32)
                x = torch.as_tensor(self._pm(pm[i:i + chunk]), dtype=torch.float32)
                out[i:i + chunk] = self.flow(c).log_prob(x).numpy()
        return out - jac

    def box_probability(self, pos: np.ndarray, pm: np.ndarray, half: float = R_PM) -> np.ndarray:
        """Flow probability of the PM box of half-width ``half`` around ``pm`` (3x3 midpoint)."""
        offsets = (np.arange(3) - 1) * (2 * half / 3)
        total = np.zeros(len(pm))
        for dx in offsets:
            for dy in offsets:
                total += np.exp(self.log_density(pos, pm + [dx, dy]))
        return total / 9 * (2 * half) ** 2


# --------------------------------------------------------------------------- scoring

SKY_CELL = 0.05   # deg, grid cell of the summed-area table used for sky-box counts


def sky_box_counts(pos: np.ndarray, query: np.ndarray, r_sky: float = R_SKY,
                   cell: float = SKY_CELL) -> np.ndarray:
    """Stars in the sky box of half-width ``r_sky`` around each query (area-weighted estimate).

    Uses a summed-area table on a ``cell`` grid, interpolated bilinearly, which is the exact count
    if stars are uniform within each cell. O(N), against O(N x neighbours) for a tree query,
    which dominated the run time in dense patches. It only feeds the background expectation;
    the signal count stays exact.
    """
    lo = pos.min(axis=0) - r_sky - cell
    shape = np.ceil((pos.max(axis=0) + r_sky + cell - lo) / cell).astype(int)
    idx = np.floor((pos - lo) / cell).astype(int)
    grid = np.zeros(shape)
    np.add.at(grid, (idx[:, 0], idx[:, 1]), 1.0)
    sat = np.zeros((shape[0] + 1, shape[1] + 1))
    sat[1:, 1:] = grid.cumsum(0).cumsum(1)

    def cum(x, y):  # stars with coordinates below (x, y): bilinear in the summed-area table
        gx = np.clip((x - lo[0]) / cell, 0, shape[0])
        gy = np.clip((y - lo[1]) / cell, 0, shape[1])
        i = np.minimum(gx.astype(int), shape[0] - 1)
        j = np.minimum(gy.astype(int), shape[1] - 1)
        fx, fy = gx - i, gy - j
        return ((1 - fx) * (1 - fy) * sat[i, j] + fx * (1 - fy) * sat[i + 1, j]
                + (1 - fx) * fy * sat[i, j + 1] + fx * fy * sat[i + 1, j + 1])

    x, y = pos[query, 0], pos[query, 1]
    return (cum(x + r_sky, y + r_sky) - cum(x - r_sky, y + r_sky)
            - cum(x + r_sky, y - r_sky) + cum(x - r_sky, y - r_sky))


def box_counts(pos: np.ndarray, pm: np.ndarray, query: np.ndarray,
               r_sky: float = R_SKY, r_pm: float = R_PM,
               workers: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Sky-box count (area-weighted estimate, see ``sky_box_counts``) and exact sky x PM box
    count of each query, both including the star itself."""
    from scipy.spatial import cKDTree

    n_sky = sky_box_counts(pos, query, r_sky)
    full = cKDTree(np.hstack([pos / r_sky, pm / r_pm]))
    q = np.hstack([pos[query] / r_sky, pm[query] / r_pm])
    n_box = full.query_ball_point(q, r=1.0, p=np.inf, return_length=True, workers=workers)
    return n_sky, n_box


def poisson_z(n: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """One-sided significance of observing >= n given a Poisson mean, as a z-score."""
    from scipy.special import ndtri
    from scipy.stats import poisson

    logsf = poisson.logsf(n - 1, np.maximum(expected, 1e-12))   # P(X >= n)
    p = np.exp(np.clip(logsf, -700, 0))
    z = -ndtri(np.clip(p, 1e-300, 1.0))
    return np.where(n > 0, z, -np.inf)


def score_patch(df: pd.DataFrame, config: FlowConfig | None = None,
                r_sky: float = R_SKY, r_pm: float = R_PM):
    """Score the core stars of one patch. Returns (scores DataFrame, fitted flow)."""
    pos = df[["xi", "eta"]].to_numpy()
    pm = df[["mu_xi", "mu_eta"]].to_numpy()
    t0 = time.time()
    flow = BackgroundFlow(config).fit(pos, pm)
    t1 = time.time()
    core = np.flatnonzero(df.core.to_numpy())
    n_sky, n_box = box_counts(pos, pm, core, r_sky, r_pm)
    p_box = flow.box_probability(pos[core], pm[core], r_pm)
    expected = (n_sky - 1) * p_box
    z = poisson_z(n_box - 1, expected)
    log.info("patch: %d stars (%d core), flow %.0fs (val nll %.3f), scoring %.0fs",
             len(df), len(core), t1 - t0, flow.val_nll, time.time() - t1)
    out = df.loc[core, ["source_id", "ra", "dec", "xi", "eta", "mu_xi", "mu_eta", "pmra",
                        "pmdec", "pm_err", "phot_g_mean_mag", "bp_rp"]].reset_index(drop=True)
    out["n_sky"] = n_sky
    out["n_box"] = n_box
    out["expected"] = expected
    out["z"] = z.astype("float32")
    return out, flow


Z_KEEP = 2.0       # full rows are stored for stars above this score; all stars keep (id, z)
OUT = RAW.parent / "processed" / "anomaly"


def out_paths(release: str, pixel: int, root=None) -> dict:
    base = (root or OUT) / release
    stem = f"hpx{halo.LEVEL}_{pixel:03d}"
    return {"z": base / "z" / f"{stem}.parquet", "hi": base / "hi" / f"{stem}.parquet",
            "meta": base / "meta" / f"{stem}.json"}


def run_patch(release: str, pixel: int, root=None, threads: int = 2) -> dict:
    """Score one patch and write its outputs (skipped if they exist). Returns the meta record."""
    import json

    import torch

    paths = out_paths(release, pixel, root)
    if paths["meta"].exists():
        return json.loads(paths["meta"].read_text())
    torch.set_num_threads(threads)
    t0 = time.time()
    df = load_patch(release, pixel)
    if df.core.sum() < 1000:  # (almost) entirely masked
        meta = {"release": release, "pixel": pixel, "stars": len(df),
                "core": int(df.core.sum()), "skipped": True, "seconds": 0.0}
        paths["meta"].parent.mkdir(parents=True, exist_ok=True)
        paths["meta"].write_text(json.dumps(meta))
        return meta
    scores, flow = score_patch(df)
    for p in paths.values():
        p.parent.mkdir(parents=True, exist_ok=True)
    scores[["source_id", "z"]].to_parquet(paths["z"], index=False)
    scores[scores.z > Z_KEEP].to_parquet(paths["hi"], index=False)
    meta = {"release": release, "pixel": pixel, "stars": len(df), "core": int(df.core.sum()),
            "val_nll": flow.val_nll, "nll_history": flow.history,
            "n_z3": int((scores.z > 3).sum()), "n_z4": int((scores.z > 4).sum()),
            "seconds": round(time.time() - t0, 1)}
    paths["meta"].write_text(json.dumps(meta))
    return meta


def run(release: str, workers: int = 3, threads: int = 2, pixels=None, root=None) -> None:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    pixels = pixels or halo.halo_pixels()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_patch, release, p, root, threads): p for p in pixels}
        for i, f in enumerate(as_completed(futs), 1):
            m = f.result()
            log.info("%s pixel %3d done (%d/%d): %d core stars, %d with z>4, %.0fs", release,
                     m["pixel"], i, len(pixels), m["core"], m.get("n_z4", 0), m["seconds"])
