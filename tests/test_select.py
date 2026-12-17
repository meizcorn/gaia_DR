import numpy as np
import pandas as pd

from gaiastreams import gd1, select


def fake_field(seed=0, n_bg=120_000, n_stream=1_500):
    """Uniform background + a thin stream with a curved phi2 and PM track and a narrow CMD."""
    rng = np.random.default_rng(seed)
    bg = pd.DataFrame(dict(
        phi1=rng.uniform(-100, 20, n_bg), phi2=rng.uniform(-8, 6, n_bg),
        pm_phi1=rng.normal(-3, 4, n_bg), pm_phi2=rng.normal(0, 4, n_bg),
        bp_rp=rng.uniform(0.0, 1.6, n_bg), phot_g_mean_mag=rng.uniform(14, 20.5, n_bg),
    ))
    phi1 = rng.uniform(-90, 0, n_stream)
    g = rng.uniform(17.5, 20.3, n_stream)
    st = pd.DataFrame(dict(
        phi1=phi1, phi2=0.5 * np.sin(phi1 / 30) + rng.normal(0, 0.2, n_stream),
        pm_phi1=-12 + 0.05 * (phi1 + 45) + rng.normal(0, 0.3, n_stream),
        pm_phi2=-3 + rng.normal(0, 0.3, n_stream),
        bp_rp=0.75 - 0.08 * (g - 19) + rng.normal(0, 0.03, n_stream), phot_g_mean_mag=g,
    ))
    return pd.concat([bg, st], ignore_index=True)


def test_recovers_injected_stream():
    df = fake_field()
    track, cmd = select.fit(df)
    x = np.linspace(-80, -10, 8)
    p2, m1, m2 = track.at(x)
    assert np.max(np.abs(m1 - (-12 + 0.05 * (x + 45)))) < 0.5
    assert np.max(np.abs(m2 + 3)) < 0.5
    assert np.max(np.abs(p2 - 0.5 * np.sin(x / 30))) < 0.3
    sig = select.significance(df, track, cmd, pm_radius=1.0)
    assert sig["snr"] > 20
    assert 0.6 * 1500 < sig["n_stream"] < 1.2 * 1500


def test_no_stream_no_track():
    df = fake_field(n_stream=0)
    try:
        select.fit(df)
    except RuntimeError:
        return
    raise AssertionError("fitted a track to pure background")


def test_off_band_area_ratio_clipped_at_strip_edge():
    df = pd.DataFrame(dict(phi1=[0.0], phi2=[0.0]))
    t = select.Track(phi2=np.array([5.0]))  # track 1 deg from the top edge
    _, _, ratio = select.bands(df, t)
    # below: 3 deg available; above: nothing -> 3 / 1.5
    assert np.isclose(ratio[0], 3.0 / (2 * select.ON_HALF))


def test_segments_tile_strip_and_polygons_close():
    segs = gd1.segments()
    assert segs[0][0] == gd1.PHI1[0] and segs[-1][1] == gd1.PHI1[1]
    assert all(a[1] == b[0] for a, b in zip(segs[:-1], segs[1:], strict=True))
    verts = gd1.polygon(*segs[0])
    assert len(verts) == 6
    assert "POLYGON('ICRS'" in gd1.adql("dr4", *segs[0])
    assert "tentative_parallax_bias" in gd1.adql("dr4", *segs[0])
    assert "astrometric_params_solved" in gd1.adql("dr3", *segs[0])


def test_ignores_contaminating_clump_at_strip_end():
    """A strong unrelated PM clump at phi1 < -80 (like the disc near GD-1's end) must not bend
    the track."""
    rng = np.random.default_rng(1)
    df = fake_field()
    n = 800
    clump = pd.DataFrame(dict(
        phi1=rng.uniform(-100, -80, n), phi2=rng.normal(0, 0.4, n),
        pm_phi1=rng.normal(0, 0.4, n), pm_phi2=rng.normal(3, 0.4, n),
        bp_rp=rng.uniform(0.6, 0.9, n), phot_g_mean_mag=rng.uniform(17.5, 20.3, n),
    ))
    track, _ = select.fit(pd.concat([df, clump], ignore_index=True))
    x = np.linspace(-70, -10, 7)
    _, m1, m2 = track.at(x)
    assert np.max(np.abs(m1 - (-12 + 0.05 * (x + 45)))) < 0.5
    assert np.max(np.abs(m2 + 3)) < 0.5
