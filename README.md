# gaia_DR

Machine-learning search for stellar streams in the Milky Way halo with **Gaia DR4** (released
2026-12-02), with DR3 as a controlled baseline: the same pipeline runs on both releases, so the
project measures how much stream signal the new data release adds.

Stellar streams are the tidal debris of dwarf galaxies and globular clusters that the Milky Way
has torn apart. They trace the Galaxy's gravitational potential, and gaps in them may reveal dark
matter subhalos. DR4 has 2.6× more precise proper motions and 3.4× more halo radial velocities
than DR3, which should make fainter and more distant streams separable.

## Status

| Phase | What | State |
|---|---|---|
| 0 | DR3 vs DR4 research, data volume and access measurements | done |
| 1 | GD-1 development field in DR3 and DR4 | next |
| 2 | Halo sample (~70 M stars, ~5 GB Parquet) | |
| 3 | Known-stream labels for validation | |
| 4 | Anomaly detection in proper-motion space (Via Machinae-style) | |
| 5 | 6D integral-of-motion clustering on the RV sample | |
| 6 | DR3 vs DR4 comparison | |
| 7 | Candidate vetting, write-up, interactive viewer | |

- [docs/DR3_vs_DR4.md](docs/DR3_vs_DR4.md): release comparison, dataset sizes, access routes
- [docs/ROADMAP.md](docs/ROADMAP.md): full plan

## Setup

```bash
python3 -m venv .venv.nosync && ln -s .venv.nosync .venv   # .nosync: keep out of iCloud
.venv/bin/pip install -e ".[dev]"
```

Data lives in `data.nosync/` (override with `$GAIA_DR_DATA`).
