import numpy as np
import pandas as pd
import pytest

from gaiastreams import iom


@pytest.fixture(scope="module")
def pot():
    return iom.Potential.build(n_phi=40, n_delta=6)


def sun_like(vy=iom.V_LSR, vz=0.0):
    return {"x": np.array([-8.122]), "y": np.array([0.0]), "z": np.array([0.02]),
            "vx": np.array([0.0]), "vy": np.array([vy]), "vz": np.array([vz])}


def test_circular_orbit_is_prograde_and_cold(pot):
    io = iom.integrals(sun_like(), pot)
    assert io.Lz.iloc[0] == pytest.approx(8.122 * iom.V_LSR, rel=1e-3)
    assert io.Lperp.iloc[0] < 10
    assert io.JR.iloc[0] < 5 and io.Jz.iloc[0] < 5
    assert io.ecc.iloc[0] < 0.05
    assert io.E.iloc[0] < 0


def test_retrograde_and_halo_cut(pot):
    g = sun_like(vy=-100.0)
    assert io_lz(g, pot) < 0
    assert iom.is_halo(g)[0]
    assert not iom.is_halo(sun_like(vy=200.0))[0]


def io_lz(g, pot):
    return iom.integrals(g, pot, actions=False).Lz.iloc[0]


def test_energy_increases_with_speed(pot):
    e = [iom.integrals(sun_like(vz=v), pot, actions=False).E.iloc[0] for v in (0, 100, 300)]
    assert e[0] < e[1] < e[2]


def test_galactocentric_sun_at_origin_of_heliocentric():
    g = iom.galactocentric([0.0], [0.0], [1e6], [0.0], [0.0], [0.0])  # 1 nas -> at the Sun
    assert g["x"][0] == pytest.approx(-8.122, abs=1e-3)
    assert g["vy"][0] == pytest.approx(245.6, abs=0.1)


def test_significance_finds_injected_clump_not_noise():
    rng = np.random.default_rng(1)
    bg = rng.uniform(-1, 1, (4000, 3))
    clump = rng.normal([0.2, -0.3, 0.1], 0.02, (80, 3))
    x = np.vstack([bg, clump])
    labels = np.full(len(x), -1)
    labels[-80:] = 0
    labels[:80] = 1  # a random "cluster" of background stars
    art = [rng.uniform(-1, 1, (len(x), 3)) for _ in range(10)]
    sig = iom.significance(x, labels, art).set_index("cluster").sig
    assert sig[0] > 5
    assert sig[1] < 3


def test_shuffle_groups_keep_pixel():
    pixel = np.array([5, 5, 5, 7, 7, 7])
    df = pd.DataFrame({"source_id": pixel * 2**35 * 4**10 + 1,
                       "parallax_corr": [1, 0.5, 0.2, 1, 0.5, 0.2]})
    groups = iom.shuffle_groups(df)
    assert len(set(groups[:3])) == 3 and len(set(groups[3:])) == 3
    assert not set(groups[:3]) & set(groups[3:])
