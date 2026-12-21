import astropy.coordinates as coord
import astropy.units as u
import numpy as np
import pandas as pd
import pytest

from gaiastreams import vet


def toy_locus():
    mg = np.arange(0.0, 6.01, 0.25)
    colour = 1.0 - 0.07 * mg  # a simple monotonic ridge
    return vet.Locus("toy", mg, colour, mg + 15, np.full(len(mg), 0.02))


def test_separation_and_sky_box_wrap():
    assert vet.separation(0.0, 0.0, 90.0, 0.0) == pytest.approx(90.0)
    assert "OR" in vet.sky_box(1.0, 10.0, 2.0)
    assert "OR" in vet.sky_box(359.0, -10.0, 2.0)
    assert "ra BETWEEN" not in vet.sky_box(10.0, 88.5, 2.0)  # polar cap: dec range only


def test_scan_dm_recovers_distance_modulus():
    rng = np.random.default_rng(0)
    loc = toy_locus()
    mg = rng.uniform(1, 5, 300)
    dm = 16.0
    g0 = mg + dm
    c0 = loc.colour_at(mg) + rng.normal(0, 0.02, len(mg))
    fg = rng.uniform(15.5, 20.5, 5000)
    fc = rng.uniform(0.3, 1.5, 5000)
    z, frac = vet.scan_dm(g0, c0, g0, (fg, fc, fg), loc)
    assert vet.DM_GRID[np.argmax(z)] == pytest.approx(dm, abs=0.15)
    assert frac[np.argmax(z)] > 0.9


def test_implied_rotation_round_trip():
    """A star co-rotating at 200 km/s is recognised as v_phi ~ 200 with a small residual."""
    ra, dec, dm = 227.0, 60.0, 14.0
    d = 10 ** (dm / 5 + 1) / 1000
    g = coord.SkyCoord(ra=ra * u.deg, dec=dec * u.deg, distance=d * u.kpc).transform_to(
        coord.Galactocentric())
    x, y = g.x.to_value(u.kpc), g.y.to_value(u.kpc)
    R = np.hypot(x, y)
    star = coord.SkyCoord(x=x * u.kpc, y=y * u.kpc, z=g.z, v_x=200 * y / R * u.km / u.s,
                          v_y=-200 * x / R * u.km / u.s, v_z=0 * u.km / u.s,
                          frame=coord.Galactocentric()).transform_to(coord.ICRS())
    out = vet.implied_rotation(ra, dec, star.pm_ra_cosdec.to_value(u.mas / u.yr),
                               star.pm_dec.to_value(u.mas / u.yr), dm)
    assert out["vphi"] == pytest.approx(200, abs=5)
    assert out["vtan_residual_kms"] < 5


def test_extinction_floor_and_clip():
    t = pd.DataFrame({"healpix_level": [0] * 12, "healpix_id": np.arange(12),
                      "a0": np.r_[0.1, np.full(11, 0.5)]})
    ext = vet.Extinction(t)
    a0 = ext.a0(np.array([45.0, 0.0]), np.array([60.0, -60.0]))
    assert (a0 >= 0).all()
    assert np.isclose(a0, 0.5 - vet.A0_FLOOR).any() or np.isclose(a0, 0.0).any()


def test_in_band_width_floor():
    loc = toy_locus()
    assert loc.width_at(16.0) == pytest.approx(max(vet.W_SCALE * 0.02, vet.W_FLOOR))
    assert vet.in_band(np.array([18.0]), np.array([loc.colour_at(2.0)]), np.array([18.0]),
                       16.0, loc)[0]
