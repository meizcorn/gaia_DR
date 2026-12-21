# gaia_DR

Machine-learning search for stellar streams in the Milky Way halo with **Gaia DR4** (released
2026-12-02), with DR3 as a controlled baseline: the same pipeline runs on both releases, so the
project measures how much stream signal the new data release adds.

Stellar streams are the tidal debris of dwarf galaxies and globular clusters that the Milky Way
has torn apart. They trace the Galaxy's gravitational potential, and gaps in them may reveal dark
matter subhalos. DR4 has 2.6× more precise proper motions and 3.4× more halo radial velocities
than DR3, which should make fainter and more distant streams separable.

**[Interactive 3D viewer](https://meizcorn.github.io/gaia_DR/viewer.html)**: DR4 stream clusters on the sky, in Galactocentric 3D,
and in integrals-of-motion space. **Headline result:** with DR3-level errors DR4 finds 21 known
streams, with its own errors 29 (DR3: 20), so the gain is precision, not new sources
([comparison](docs/comparison.md)).

## Status

| Phase | What | State |
|---|---|---|
| 0 | DR3 vs DR4 research, data volume and access measurements | done |
| 1 | [GD-1 development field in DR3 and DR4](docs/gd1.md) | done |
| 2 | [Halo sample](docs/halo.md): \|b\| > 30°, 66.6 M (DR3) / 69.1 M (DR4) stars, HEALPix-chunked Parquet + DuckDB | done |
| 3 | [Known-stream labels](docs/labels.md): STREAMFINDER DR3 members mapped to DR4, galstreams footprints | done |
| 4 | [PM anomaly detection](docs/anomaly.md): flow background + local overdensity; DR4 detects 31 of 69 known streams vs 22 in DR3 | done |
| 5 | [6D integrals-of-motion clustering](docs/iom.md): HDBSCAN in (E, L_z, L_⊥) with a local-shuffle null; DR4 has 2.1× the 6D halo stars, 1.6× tighter integrals, 217 vs 93 significant clusters | done |
| 6 | [DR3 vs DR4](docs/comparison.md) with a control run (DR4 degraded to DR3 errors): 20 → 21 → 29 streams detected, so the gain is precision, not new sources | done |
| 7 | [Candidate vetting](docs/vetting.md) (CMD, parallax, rotation, RR Lyrae, XP [M/H], DR3 persistence; calibrated on 40 known-stream clusters), [3D viewer](https://meizcorn.github.io/gaia_DR/viewer.html), [research-note draft](docs/rnaas_draft.md): 1 of 22 unmatched DR4 candidates survives | done |

## First result: GD-1 in DR3 vs DR4

The GD-1 strip (φ1 −100°…+20°, φ2 −8°…+6°; 7.2 M DR3 and 7.5 M DR4 stars with G < 20.5,
ϖ < 1 mas, RUWE < 1.4) was run through one data-driven selection on each release. The selection
learns a proper-motion track, a colour–magnitude mask and a sky track from on-stream minus
off-stream counts, with no hand-drawn polygons.

![GD-1 DR3 vs DR4](docs/img/gd1_dr3_vs_dr4.png)

| | DR3 | DR4 |
|---|---|---|
| Peak detection S/N | 149 (at 0.5 mas/yr) | **290** (at 0.25 mas/yr) |
| Stream stars at 0.5 mas/yr window | 798 (97% pure) | **1,087** (98% pure) |
| Median PM error of members | 0.27 mas/yr | **0.11 mas/yr** |
| Observed PM spread, along / across stream | 0.46 / 0.51 mas/yr | **0.24 / 0.15** mas/yr |

- **DR4 nearly doubles GD-1's significance.** Its proper motions are tight enough that a 0.25 mas/yr
  window keeps 780 stream stars at 99% purity; in DR3 the same window keeps only 382.
- **The stream's PM spread in DR3 is dominated by measurement error.** In DR4 the spread across the
  stream (0.15 mas/yr) is close to the errors, so the remaining along-stream spread (0.24 mas/yr)
  starts to resolve the stream's own velocity gradient and dispersion.
- **Wide windows erase the difference.** At ≥1.5 mas/yr both releases give the same S/N, because
  background dominates. A search tuned for DR3 would not see DR4's advantage. This matters for the
  halo-wide search in phases 4–6.
- Caveat: the PM track and CMD mask are learned from the same stars they score, so absolute S/N
  values are optimistic. The DR3/DR4 comparison is fair because both get the identical procedure.

Details: [docs/gd1.md](docs/gd1.md).

- [docs/DR3_vs_DR4.md](docs/DR3_vs_DR4.md): release comparison, dataset sizes, access routes
- [docs/ROADMAP.md](docs/ROADMAP.md): full plan

## Setup

```bash
python3 -m venv .venv.nosync && ln -s .venv.nosync .venv   # .nosync: keep out of iCloud
.venv/bin/pip install -e ".[dev]"
```

Bulk queries need a free [Gaia archive](https://gea.esac.esa.int/archive/) account. Put the
user name on line 1 and password on line 2 of `~/.gaia_credentials` (`chmod 600`, outside the
repo; override the path with `$GAIA_CREDENTIALS`).

```bash
python scripts/download_gd1.py dr3      # ~1 GB each, resumable, 24 async jobs
python scripts/download_gd1.py dr4
python scripts/gd1_compare.py           # docs/gd1.md + docs/img/gd1_dr3_vs_dr4.png
python scripts/download_halo.py dr3     # phase 2: 124 HEALPix chunks, ~2 workers per release
python scripts/download_halo.py dr4
python scripts/build_labels.py          # phase 3: known-stream labels (one archive query)
python scripts/run_anomaly.py dr4       # phase 4: ~1 min per patch, 2 workers; then dr3
python scripts/anomaly_summary.py
python scripts/iom_summary.py           # phase 5: IoM clustering of the 6D sample, ~15 min
python scripts/run_anomaly.py dr4_dr3err  # phase 6 control: DR4 with DR3 errors, ~1 h
python scripts/compare_summary.py       # phase 6: docs/comparison.md
python scripts/vet_candidates.py        # phase 7: docs/vetting.md (two archive queries, cached)
python scripts/build_viewer.py          # phase 7: docs/viewer.html (served by GitHub Pages)
pytest
```

Data lives in `data.nosync/` (override with `$GAIA_DR_DATA`).
