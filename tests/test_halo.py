import numpy as np

from gaiastreams import halo


def test_chunk_ranges_tile_source_id_space():
    width = 2**35 * 4**10
    assert halo.chunk_range(0) == (0, width - 1)
    assert halo.chunk_range(1)[0] == halo.chunk_range(0)[1] + 1
    assert halo.chunk_range(191)[1] == 12 * 4**12 * 2**35 - 1


def test_chunk_contains_known_source():
    # DR4 source with healpix_id 7022320101311 (level 12) -> level-2 pixel 7*16 + 0*4 + 2 = 114
    sid = 4133217766782700672
    lo, hi = halo.chunk_range(114)
    assert lo <= sid <= hi


def test_halo_pixels_cover_both_caps_only():
    pix = halo.halo_pixels()
    assert len(pix) == 124
    from astropy_healpix import HEALPix

    hp = HEALPix(nside=4, order="nested", frame="icrs")
    b = hp.healpix_to_skycoord(np.array(pix)).galactic.b.deg
    assert (b > 0).any() and (b < 0).any()
    plane = [p for p in range(192) if p not in pix]
    assert np.abs(hp.healpix_to_skycoord(np.array(plane)).galactic.b.deg).max() < 30


def test_adql_uses_index_range_and_same_cuts_as_gd1():
    q = halo.adql("dr4", 114)
    lo, hi = halo.chunk_range(114)
    assert f"source_id BETWEEN {lo} AND {hi}" in q
    assert "ABS(b) > 30" in q and "ruwe < 1.4" in q and "tentative_parallax_bias" in q
