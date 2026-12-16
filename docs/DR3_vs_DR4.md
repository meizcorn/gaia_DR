# Gaia DR3 vs DR4 for a stellar-stream search

Research notes, 2026-12-16 (DR4 was released 2026-12-02). Figures are from the DR4 papers
(arXiv:2612.06191, 2612.02808) unless marked **measured**: those come from queries against the
live archive and CDN (`scripts/sample_counts.py`, 0.1% `random_index` samples, scaled ×1000).

## What changes for stream finding

| | DR3 | DR4 | Why it matters for streams |
|---|---|---|---|
| Baseline | 34 months | **66 months** (Jul 2014 – Jan 2020) | |
| Sources in `gaia_source` | 1.81 B | **2.00 B** (curated; 2.8 B in `all_source_*`) | |
| Proper-motion errors | 1× | **×0.38** (2.6× better), "achieved or exceeded" at all G | Streams are thin in PM space; at 20 kpc, 0.1 mas/yr ≈ 9.5 km/s. Distant halo streams become separable |
| Parallax errors | 1× | ×0.72 | Distance filtering of foreground disk stars |
| Systematics | ~10 µas | 7–8 µas (>1°), 3–4 µas small scales | |
| Parallax bias | Lindegren+21 zero point | per-source `tentative_parallax_bias`, median **−46 µas** | Must be applied; larger than DR3 |
| Radial velocities | 33.8 M, G_RVS ≲ 14 | **85 M reliable** (250 M total), G_RVS ≲ 16 | 6D phase space, orbits, integrals of motion |
| RVs in halo cut (\|b\|>30°, ϖ<1 mas) | **1.4 M (measured)** | **4.6 M (measured)**: 3.4× more | Directly enlarges the 6D halo sample |
| Metallicity | GSP-Phot (known biases) | [M/H] for ~1 B (XP-based), 21 species from RVS | Chemical tagging of stream members |
| Epoch astrometry/photometry | small samples | for all 2.8 B sources | (not needed for streams) |
| Reference epoch | J2016.0 | J2017.5 | DR3 to DR4 matching needs epoch propagation; `dr3_neighbourhood` table exists |

## Pros and cons

### DR4
**Pros**
- 2.6× better proper motions: the single most important quantity for stream detection.
  Methods such as Via Machinae and STREAMFINDER are PM-limited at faint magnitudes.
- 3.4× more radial velocities in the halo, 2 mag deeper, which enables 6D integral-of-motion
  clustering on a much larger sample.
- Novelty: two weeks old, with almost no stream papers on it yet. A careful "what DR4 adds" result
  is publishable (RNAAS).
- Bulk files are Parquet with HEALPix partitioning (DR3 bulk is csv.gz), so column pruning works.

**Cons / risks**
- Brand new: caveats are still being discovered. The papers already list underestimated
  uncertainties (×1.03–1.3 inflation needed), an inhomogeneous `gaia_source` (multiple
  pipelines), ~3 M sources without astrometry, and a rescaled `ruwe`.
- No precomputed external cross-matches (no Pan-STARRS/Legacy Survey join tables, unlike DR3).
- Archive under load: complex counts on DR4 **timed out (HTTP 408)** in our tests, while the same
  queries on DR3 succeeded.
- Validation labels (stream member lists, `galstreams` tracks) are DR3/DR2-based and must be
  cross-matched (`dr3_neighbourhood`, 2″, epoch difference 1.5 yr).
- Fewer tutorials and community tools; `gaia_source_lite` no longer exists.

### DR3
**Pros**
- Mature: well-understood systematics, large literature, published benchmarks (e.g.
  STREAMFINDER catalogue of ~87 streams, Via Machinae on DR2), stable archive.
- External cross-matches built in (PS1, SDSS, 2MASS, ...).
- Every known-stream member list is natively in DR3 source IDs.

**Cons**
- Proper motions 2.6× worse; fewer and shallower RVs.
- Little novelty: a DR3 stream search re-does published work.
- Bulk download is csv.gz (753 GB, **measured**), so no column pruning.

## Recommendation

**DR4 as the primary dataset, and DR3 as a controlled baseline.** Run the identical pipeline on
both releases over the same sky. This turns DR4's newness from a risk into the project's main
result: *"how much more stream signal does DR4 give?"* (recall of known streams, detection
significance, track width in PM space). Development starts on a small field (GD-1) where both
releases are cheap to download.

## Dataset size: does it fit on this machine?

Machine: Apple M3, 16 GB RAM, ~160 GB free disk. CDN throughput **measured** at ~1.25 MB/s.

| Option | Rows | Size | Download @1.25 MB/s |
|---|---|---|---|
| Full DR4 `gaia_source`, all 123 columns | 2.00 B | 581 GB Parquet (**measured**, 2,814 files) | ~5 days, does not fit |
| Full DR3 `gaia_source` | 1.81 B | 753 GB csv.gz (**measured**) | does not fit |
| DR4, ~20 needed columns, all sky | 2.00 B | ~150 GB (75 of 297 B/row, **measured**) | ~33 h, impractical |
| DR4 `GaiaSourceWithRv` (6D subset, all columns) | ~85 M | 28.7 GB (**measured**) | ~6.5 h |
| **DR4 halo, \|b\|>30°, 20 columns** | ~146 M (**measured**) | **~11 GB** | ~2.5 h |
| **DR4 halo clean**: \|b\|>30°, ϖ<1 mas, G<20.5, RUWE<1.4 | ~70 M (DR3 same cut: 68.7 M, **measured**) | **~5 GB** | ~1.2 h |
| DR4 6D halo: \|b\|>30°, ϖ<1, with RV | ~4.6 M (**measured**) | ~0.4 GB | minutes |
| GD-1 development field (~60°×20° strip) | ~1–3 M | ~0.2 GB | minutes |

In memory, the 70 M-row halo sample is ~5.6 GB as float32 (20 columns). That fits in 16 GB, but
the pipeline must not load it whole into pandas. Plan: Parquet on disk, DuckDB/Polars for
selection, and processing in sky patches (Via Machinae uses ~15° patches anyway), each patch a
few hundred thousand stars.

**Verdict:** the halo subset (5–11 GB) fits comfortably. The full catalogue does not, and isn't
needed.

## Access routes

1. **ADQL async, authenticated (preferred):** row and column filtering happens server-side,
   so only the ~5 GB we need is transferred. Authenticated limits: unlimited rows, 120 min
   async timeout, 20 GB job storage, 5 concurrent jobs. Anonymous: 50 000 rows/query, 1 min
   async timeout, which is unusable for this. Requires a free ESA Gaia archive account.
   Chunk by HEALPix to stay under the 20 GB / 120 min limits.
2. **CDN Parquet with column pruning (no account):** read only the needed column chunks of the
   files whose HEALPix regions overlap |b|>30° via HTTP range requests (~11 GB). Fallback if the
   archive stays overloaded.

## Sources
- Gaia Collaboration, Brown et al. 2026, *Gaia DR4: Content and Properties*, arXiv:2612.06191
- de Bruijne et al. 2026, *Gaia DR4: The Gaia ESA archive*, arXiv:2612.02808
- Gaia DR4 page: https://www.cosmos.esa.int/en/web/gaia/data-release-4
- Bulk repository: https://cdn.gea.esac.esa.int/Gaia/gdr4/
