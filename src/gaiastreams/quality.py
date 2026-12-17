"""Release-aware quality cuts and parallax-bias correction.

Both releases get the same server-side cuts (G < 20.5, raw parallax < 1 mas, RUWE < 1.4, full
astrometry and BP/RP photometry). Client-side:

* parallax bias: DR3 uses the Lindegren+2021 zero-point recipe (``gaiadr3-zeropoint``), DR4 its
  per-source ``tentative_parallax_bias`` column; corrected = catalogue - bias.
* DR4 ``unreliable_astrometry`` is dropped (DR3 has no equivalent flag).
* foreground: keep stars whose corrected parallax is consistent (2 sigma) with < ``plx_max``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd


def parallax_bias(df: pd.DataFrame, release: str) -> np.ndarray:
    if release == "dr4":
        return df.tentative_parallax_bias.fillna(0.0).to_numpy()
    if release == "dr3":
        from zero_point import zpt

        zpt.load_tables()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bias = zpt.get_zpt(
                df.phot_g_mean_mag.to_numpy(), df.nu_eff_used_in_astrometry.to_numpy(),
                df.pseudocolour.to_numpy(), df.ecl_lat.to_numpy(),
                df.astrometric_params_solved.to_numpy(), _warnings=False,
            )
        return np.nan_to_num(bias, nan=0.0)
    raise ValueError(release)


def clean(df: pd.DataFrame, release: str, plx_max: float = 0.5) -> pd.DataFrame:
    out = df.copy()
    out["parallax_corr"] = out.parallax - parallax_bias(out, release)
    keep = out.parallax_corr - 2 * out.parallax_error < plx_max
    if release == "dr4" and "unreliable_astrometry" in out:
        keep &= ~out.unreliable_astrometry.fillna(False).astype(bool)
    out["bp_rp"] = out.phot_bp_mean_mag - out.phot_rp_mean_mag
    keep &= out.bp_rp.between(-0.5, 3.0)
    return out[keep].reset_index(drop=True)
