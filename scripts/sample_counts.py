"""Estimate halo-sample sizes in Gaia DR3/DR4 from 0.1% random_index samples (anonymous TAP).

    python scripts/sample_counts.py

Multiply the counts by 1000 for full-catalogue estimates. Used for docs/DR3_vs_DR4.md.
"""

import concurrent.futures as cf
import urllib.parse
import urllib.request

URL = "https://gea.esac.esa.int/tap-server/tap/sync"
CUTS = [
    "",
    "AND ABS(b)>30",
    "AND ABS(b)>30 AND parallax<1 AND phot_g_mean_mag<20.5 AND ruwe<1.4",
    "AND ABS(b)>20 AND parallax<1 AND phot_g_mean_mag<20.5 AND ruwe<1.4",
    "AND radial_velocity IS NOT NULL",
    "AND ABS(b)>30 AND parallax<1 AND radial_velocity IS NOT NULL",
]
TABLES = [("gaiadr4.gaia_source", 2_000_033), ("gaiadr3.gaia_source", 1_811_709)]


def q(t, n, c):
    data = urllib.parse.urlencode(
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "csv",
            "QUERY": f"SELECT COUNT(*) FROM {t} WHERE random_index < {n} {c}",
        }
    ).encode()
    try:
        r = urllib.request.urlopen(URL, data, timeout=170).read().decode()
    except Exception as e:
        r = f"ERR {e}"
    lines = r.strip().splitlines()
    return t, c, lines[-1] if len(lines) == 2 else r[:300]


with cf.ThreadPoolExecutor(4) as ex:
    for t, c, r in ex.map(lambda a: q(*a), [(t, n, c) for t, n in TABLES for c in CUTS]):
        print(f"{t} | {c or 'ALL'} | {r}")
