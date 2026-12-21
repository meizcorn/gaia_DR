import numpy as np
import pandas as pd

from gaiastreams import compare, degrade


def curves(err=0.3):
    g = np.arange(80, 206)
    return pd.DataFrame({"pixel": 5, "gbin": g, "parallax_error": err, "pmra_error": err,
                         "pmdec_error": err, "n": 100})


def dr4_table(n=20000, err=0.1):
    sid = 5 * 2**35 * 4**10 + np.arange(n) * 7919
    return pd.DataFrame({"source_id": sid, "phot_g_mean_mag": np.full(n, 18.0),
                         "parallax": 0.0, "parallax_error": err, "pmra": 1.0, "pmra_error": err,
                         "pmdec": -1.0, "pmdec_error": err})


def test_data_release():
    assert degrade.data_release("dr4_dr3err") == "dr4"
    assert degrade.data_release("dr3") == "dr3"


def test_degrade_matches_target_error_and_noise():
    df = dr4_table()
    out = degrade.degrade(df, curves(0.3))
    assert np.allclose(out.pmra_error, 0.3)
    added = (out.pmra - df.pmra) / np.sqrt(0.3**2 - 0.1**2)
    assert abs(added.std() - 1) < 0.03 and abs(added.mean()) < 0.03
    # independent noise per component, deterministic per source_id
    assert abs(np.corrcoef(out.pmra - df.pmra, out.pmdec - df.pmdec)[0, 1]) < 0.03
    again = degrade.degrade(df.iloc[::-1].reset_index(drop=True), curves(0.3))
    assert np.allclose(np.sort(again.pmra), np.sort(out.pmra))


def test_degrade_leaves_less_precise_stars_alone():
    df = dr4_table(100, err=0.5)
    out = degrade.degrade(df, curves(0.3))
    assert np.allclose(out.pmra, df.pmra) and np.allclose(out.pmra_error, 0.5)


def test_profile_dispersion_recovers_intrinsic_width():
    rng = np.random.default_rng(0)
    err = rng.uniform(0.05, 0.3, 3000)
    r = rng.normal(0, np.hypot(0.2, err))
    best, lo, hi = compare.profile_dispersion(r, err)
    assert lo < 0.2 < hi and abs(best - 0.2) < 0.02
    best, lo, _ = compare.profile_dispersion(rng.normal(0, err), err)
    assert lo == 0.0


def test_stream_dispersion_removes_track():
    rng = np.random.default_rng(1)
    n = 400
    ra = np.linspace(150, 200, n)
    dec = 10 + 0.1 * (ra - 150)
    err = np.full(n, 0.1)
    df = pd.DataFrame({"ra": ra, "dec": dec,
                       "pmra": -5 + 0.05 * (ra - 150) + rng.normal(0, np.hypot(0.15, err)),
                       "pmdec": 2 - 0.001 * (ra - 150) ** 2 + rng.normal(0, np.hypot(0.15, err)),
                       "pmra_error": err, "pmdec_error": err})
    out = compare.stream_dispersion(df)
    assert abs(out["sigma"] - 0.15) < 0.03 and out["resolved"]
