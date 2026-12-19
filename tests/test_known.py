import numpy as np
import pandas as pd
import pytest

from gaiastreams import known


@pytest.fixture(scope="module")
def tracks():
    return known.load_tracks()


@pytest.fixture(scope="module")
def gd1(tracks):
    return next(t for t in tracks if t.stream == "GD-1")


def test_half_width_clipping():
    assert known.half_width(0.1) == known.HALF_WIDTH_MIN
    assert known.half_width(1.0) == 2.0
    assert known.half_width(6.0) == known.HALF_WIDTH_MAX
    assert known.half_width(-9.0) == known.half_width(np.nan) == known.HALF_WIDTH_MIN


def test_track_offsets_are_zero_on_the_track(gd1):
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    i = len(gd1.phi1) // 2
    c = SkyCoord(phi1=gd1.phi1[i] * u.deg, phi2=gd1.phi2[i] * u.deg, frame=gd1.frame).icrs
    phi1, dphi2, dpm = gd1.offsets(np.array([c.ra.deg]), np.array([c.dec.deg]),
                                   gd1.pmra[[i]], gd1.pmdec[[i]])
    assert abs(phi1[0] - gd1.phi1[i]) < 1e-6
    assert abs(dphi2[0]) < 1e-6 and dpm[0] < 1e-6


def test_offsets_outside_track_extent_are_infinite(gd1):
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    c = SkyCoord(phi1=(gd1.phi1[-1] + 5) * u.deg, phi2=0 * u.deg, frame=gd1.frame).icrs
    _, dphi2, _ = gd1.offsets(np.array([c.ra.deg]), np.array([c.dec.deg]),
                              np.zeros(1), np.zeros(1))
    assert np.isinf(dphi2[0])


def test_track_pixels_cover_the_track(gd1):
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy_healpix import HEALPix

    pix = set(known.track_pixels(gd1))
    hp = HEALPix(nside=2**known.PIX_LEVEL, order="nested", frame="icrs")
    c = SkyCoord(phi1=gd1.phi1 * u.deg, phi2=(gd1.phi2 + gd1.half_width * 0.9) * u.deg,
                 frame=gd1.frame).icrs
    assert set(hp.skycoord_to_healpix(c).tolist()) <= pix


def test_name_streams_names_by_track_and_rejects_off_pm(gd1):
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(gd1.phi1), 50)
    c = SkyCoord(phi1=gd1.phi1[idx] * u.deg, phi2=gd1.phi2[idx] * u.deg, frame=gd1.frame).icrs
    on = pd.DataFrame({"sf_id": 1, "ra": c.ra.deg, "dec": c.dec.deg,
                       "pmra": gd1.pmra[idx], "pmdec": gd1.pmdec[idx]})
    off_pm = on.assign(sf_id=2, pmra=on.pmra + 8)  # on the GD-1 sky track, wrong motion
    names = known.name_streams(pd.concat([on, off_pm]), [gd1]).set_index("sf_id")
    assert names.loc[1, "name"] == "GD-1" and names.loc[1, "fraction_in_track"] == 1.0
    assert names.loc[2, "name"] == "SF-2"


def test_best_dr4_match_prefers_probable_match_then_nearest():
    nb = pd.DataFrame({"dr3_source_id": [1, 1, 2, 2], "dr4_source_id": [10, 11, 20, 21],
                       "angular_distance": [5.0, 1.0, 3.0, 2.0],
                       "probable_match": [True, False, False, False]})
    best = known.best_dr4_match(nb).set_index("dr3_source_id").dr4_source_id
    assert best[1] == 10 and best[2] == 21
