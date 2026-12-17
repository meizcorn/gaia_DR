"""Data-driven stream selection in a stream-aligned frame (phi1, phi2).

No hand-drawn polygons: every selection is learned from an on-stream band minus an off-stream
control band (area-normalised), so the same algorithm can run unchanged on DR3 and DR4.

    track  = Track.initial()
    for _ in range(3):
        track = fit_pm_track(df, track, cmd)        # PM peak of (on - off) per phi1 bin
        cmd   = fit_cmd_mask(df, track)             # Hess (on - off) excess bins
        track = fit_phi2_track(df, track, cmd)      # phi2 peak of selected stars per phi1 bin
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

PHI2_RANGE = (-8.0, 6.0)
ON_HALF = 0.75  # deg, half-width of the on-stream band
OFF = (2.0, 5.0)  # deg, |phi2 - track| range of the control band
PHI1_BIN = 10.0
FULL_RANGE = (-100.0, 20.0)  # phi1 range searched for the stream


@dataclass
class Track:
    """Polynomials in phi1 for phi2, pm_phi1, pm_phi2 (numpy.polyfit order)."""

    phi2: np.ndarray = field(default_factory=lambda: np.array([0.0]))
    pm1: np.ndarray | None = None
    pm2: np.ndarray | None = None
    phi1_range: tuple[float, float] = FULL_RANGE

    @classmethod
    def initial(cls) -> Track:
        return cls()

    def at(self, phi1: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        x = np.clip(phi1, *self.phi1_range)
        p2 = np.polyval(self.phi2, x)
        m1 = None if self.pm1 is None else np.polyval(self.pm1, x)
        m2 = None if self.pm2 is None else np.polyval(self.pm2, x)
        return p2, m1, m2


def bands(df: pd.DataFrame, track: Track) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Boolean on/off masks and per-star off/on area ratio (off band clipped to the strip)."""
    p2, _, _ = track.at(df.phi1.to_numpy())
    d = df.phi2.to_numpy() - p2
    on = np.abs(d) < ON_HALF
    off = (np.abs(d) > OFF[0]) & (np.abs(d) < OFF[1])
    lo, hi = PHI2_RANGE
    width_off = (
        np.clip(np.minimum(p2 - OFF[0], hi) - np.maximum(p2 - OFF[1], lo), 0, None)
        + np.clip(np.minimum(p2 + OFF[1], hi) - np.maximum(p2 + OFF[0], lo), 0, None)
    )
    ratio = width_off / (2 * ON_HALF)
    return on, off, ratio


def pm_mask(df: pd.DataFrame, track: Track, radius: float) -> np.ndarray:
    _, m1, m2 = track.at(df.phi1.to_numpy())
    return np.hypot(df.pm_phi1.to_numpy() - m1, df.pm_phi2.to_numpy() - m2) < radius


@dataclass
class CmdMask:
    edges_c: np.ndarray
    edges_g: np.ndarray
    keep: np.ndarray  # bool [n_colour, n_mag]

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        i = np.digitize(df.bp_rp.to_numpy(), self.edges_c) - 1
        j = np.digitize(df.phot_g_mean_mag.to_numpy(), self.edges_g) - 1
        ok = (i >= 0) & (i < self.keep.shape[0]) & (j >= 0) & (j < self.keep.shape[1])
        out = np.zeros(len(df), bool)
        out[ok] = self.keep[i[ok], j[ok]]
        return out


def _excess(values_on, values_off, w_off, bins, smooth):
    """Smoothed (on - scaled off) histogram and its Poisson error.

    Var(sum g_i x_i) = sum g_i^2 var_i; for a 2D Gaussian g of width s, g^2 is a Gaussian of width
    s/sqrt(2) scaled by 1 / (4 pi s^2).
    """
    w_off = np.asarray(w_off)
    h_on, *_ = np.histogram2d(*values_on, bins=bins)
    h_off, *_ = np.histogram2d(*values_off, bins=bins, weights=w_off)
    v_off, *_ = np.histogram2d(*values_off, bins=bins, weights=w_off**2)
    exc = gaussian_filter(h_on - h_off, smooth)
    one_count = 1 / (4 * np.pi * smooth**2)  # variance of a single smoothed count
    var = gaussian_filter(h_on + v_off, smooth / np.sqrt(2)) * one_count
    return exc, np.sqrt(np.maximum(var, one_count))


def robust_track_points(peaks: pd.DataFrame, deg: int, clip: float = 3.0,
                        floor: float = 1.0) -> pd.Series:
    """Boolean mask of PM peaks consistent with one smooth track (iterative MAD clipping).

    Peaks from unrelated structures (e.g. disc gradients near the strip end) land far from the
    stream's track. Start: PM distance from the median peak (robust while outliers are a
    minority). Then iterate: fit polynomials to the inliers and keep peaks whose PM distance is
    below max(median + clip * 1.4826 * MAD, floor) mas/yr.
    """

    def inliers(r: pd.Series, ref: pd.Series) -> pd.Series:
        med = np.median(r[ref])
        mad = np.median(np.abs(r[ref] - med))
        return r < max(med + clip * 1.4826 * mad, floor)

    r = np.hypot(peaks.pm1 - peaks.pm1.median(), peaks.pm2 - peaks.pm2.median())
    keep = inliers(r, pd.Series(True, index=peaks.index))
    for _ in range(10):
        p = peaks[keep]
        if len(p) < deg + 2:
            break
        r = np.hypot(peaks.pm1 - np.polyval(np.polyfit(p.phi1, p.pm1, deg), peaks.phi1),
                     peaks.pm2 - np.polyval(np.polyfit(p.phi1, p.pm2, deg), peaks.phi1))
        new = inliers(r, keep)
        if (new == keep).all():
            break
        keep = new
    return keep


def fit_pm_track(df: pd.DataFrame, track: Track, cmd: CmdMask | None = None,
                 deg: int = 3, min_snr: float = 5.0,
                 search: float = 3.0) -> tuple[Track, pd.DataFrame]:
    """Peak of the on-minus-off proper-motion excess in each phi1 bin, fitted with a polynomial.

    All phi1 bins of the strip are searched every iteration. Once a PM track exists the peak is
    looked for only within ``search`` mas/yr of it (track continuity), which lets the track grow
    into low-S/N ends without jumping to unrelated overdensities.
    """
    on, off, ratio = bands(df, track)
    sel = np.ones(len(df), bool) if cmd is None else cmd(df)
    bins = [np.arange(-20, 6, 0.25), np.arange(-10, 10.01, 0.25)]
    centres = [b[:-1] + 0.125 for b in bins]
    rows = []
    for lo in np.arange(*FULL_RANGE, PHI1_BIN):
        b = df.phi1.between(lo, lo + PHI1_BIN).to_numpy() & sel
        a, o = b & on, b & off
        if a.sum() < 20 or o.sum() < 20:
            continue
        exc, err = _excess(
            (df.pm_phi1[a], df.pm_phi2[a]), (df.pm_phi1[o], df.pm_phi2[o]),
            1 / ratio[o], bins, smooth=2,
        )
        snr = exc / err
        if track.pm1 is not None:
            _, m1, m2 = track.at(np.array([lo + PHI1_BIN / 2]))
            g1, g2 = np.meshgrid(centres[0] - m1[0], centres[1] - m2[0], indexing="ij")
            snr = np.where(np.hypot(g1, g2) < search, snr, -np.inf)
        k = np.unravel_index(np.argmax(snr), snr.shape)
        rows.append(dict(phi1=lo + PHI1_BIN / 2, pm1=centres[0][k[0]],
                         pm2=centres[1][k[1]], snr=float(snr[k])))
    peaks = pd.DataFrame(rows)
    good = peaks[peaks.snr >= min_snr]
    if len(good) < deg + 2:
        raise RuntimeError(f"PM track: only {len(good)} significant phi1 bins")
    good = good[robust_track_points(good, deg=min(deg, 2))]
    if len(good) < deg + 2:
        raise RuntimeError(f"PM track: only {len(good)} consistent phi1 bins")
    peaks["used"] = peaks.index.isin(good.index)
    w = np.sqrt(good.snr)
    new = Track(phi2=track.phi2,
                pm1=np.polyfit(good.phi1, good.pm1, deg, w=w),
                pm2=np.polyfit(good.phi1, good.pm2, deg, w=w),
                phi1_range=(float(good.phi1.min()), float(good.phi1.max())))
    return new, peaks


def fit_cmd_mask(df: pd.DataFrame, track: Track, pm_radius: float = 2.0,
                 min_snr: float = 2.0) -> CmdMask:
    """Colour-magnitude bins where PM-selected on-stream stars exceed the control band."""
    on, off, ratio = bands(df, track)
    pm = pm_mask(df, track, pm_radius)
    inside = df.phi1.between(*track.phi1_range).to_numpy()
    a, o = on & pm & inside, off & pm & inside
    ec, eg = np.arange(0.0, 1.61, 0.04), np.arange(14.0, 20.51, 0.2)
    exc, err = _excess((df.bp_rp[a], df.phot_g_mean_mag[a]),
                       (df.bp_rp[o], df.phot_g_mean_mag[o]), 1 / ratio[o], [ec, eg], smooth=1)
    return CmdMask(ec, eg, (exc / err) > min_snr)


def fit_phi2_track(df: pd.DataFrame, track: Track, cmd: CmdMask, pm_radius: float = 1.5,
                   deg: int = 3) -> tuple[Track, pd.DataFrame]:
    """Background-subtracted phi2 centroid of selected stars in each phi1 bin."""
    p2, _, _ = track.at(df.phi1.to_numpy())
    sel = pm_mask(df, track, pm_radius) & cmd(df)
    d = df.phi2.to_numpy() - p2
    rows = []
    for lo in np.arange(*track.phi1_range, PHI1_BIN / 2):
        b = sel & df.phi1.between(lo, lo + PHI1_BIN / 2).to_numpy()
        near = b & (np.abs(d) < 1.5)
        bg = b & (np.abs(d) > OFF[0]) & (np.abs(d) < OFF[1])
        if near.sum() < 10:
            continue
        # background is flat in d over the window: its centroid is 0, so subtract its count share
        n_bg = bg.sum() * 3.0 / (2 * (OFF[1] - OFF[0]))
        n_sig = near.sum() - n_bg
        if n_sig < 5:
            continue
        cen = d[near].sum() / n_sig
        rows.append(dict(phi1=lo + PHI1_BIN / 4, dphi2=cen, n_sig=n_sig))
    pts = pd.DataFrame(rows)
    if len(pts) < deg + 2:
        return track, pts
    phi2_pts = pts.dphi2 + np.polyval(track.phi2, np.clip(pts.phi1, *track.phi1_range))
    new = Track(phi2=np.polyfit(pts.phi1, phi2_pts, deg, w=np.sqrt(pts.n_sig)),
                pm1=track.pm1, pm2=track.pm2, phi1_range=track.phi1_range)
    return new, pts


def fit(df: pd.DataFrame, iterations: int = 3) -> tuple[Track, CmdMask]:
    track, cmd = Track.initial(), None
    for _ in range(iterations):
        track, _ = fit_pm_track(df, track, cmd)
        cmd = fit_cmd_mask(df, track)
        track, _ = fit_phi2_track(df, track, cmd)
    return track, cmd


def significance(df: pd.DataFrame, track: Track, cmd: CmdMask, pm_radius: float) -> dict:
    """Stream counts in the on band above the scaled control band, inside the fitted phi1 range."""
    on, off, ratio = bands(df, track)
    sel = pm_mask(df, track, pm_radius) & cmd(df) & df.phi1.between(*track.phi1_range).to_numpy()
    n_on = int((sel & on).sum())
    n_bg = float((1 / ratio[sel & off]).sum())
    n_sig = n_on - n_bg
    return dict(pm_radius=pm_radius, n_on=n_on, n_bg=n_bg, n_stream=n_sig,
                snr=n_sig / np.sqrt(max(n_bg, 1.0)), purity=n_sig / max(n_on, 1))
