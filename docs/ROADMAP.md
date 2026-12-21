# Roadmap

Goal: find and characterise stellar streams in the Milky Way halo with machine learning on
Gaia DR4, validated by recovering known streams, and measure what DR4 adds over DR3 by running
the same pipeline on both releases.

| # | Phase | Output | Key skills |
|---|---|---|---|
| 0 | **Research and access**: DR3 vs DR4 trade-offs, data volume, archive limits | [DR3_vs_DR4.md](DR3_vs_DR4.md) | Scoping, measuring before building |
| 1 | **Development field (GD-1)**: download the GD-1 strip from DR3 and DR4, apply quality cuts, parallax bias (uncertainty inflation deferred to phase 2, where errors enter the model); stream-aligned coordinates (φ1, φ2); recover GD-1 with a simple PM + CMD filter | **done**: [gd1.md](gd1.md), DR4 S/N 290 vs DR3 149 | ADQL, astropy coordinates, data cleaning |
| 2 | **Halo sample**: \|b\|>30°, ϖ<1 mas, G<20.5, RUWE<1.4, HEALPix-chunked async download to Parquet (~5 GB), DuckDB catalogue | **done**: [halo.md](halo.md); 66.6 M / 69.1 M stars, 14.7 GB, DR4 PM errors 2.9× smaller | Big-data engineering on a laptop |
| 3 | **Labels for validation**: `galstreams` tracks + published member lists, cross-matched to DR4 (`dr3_neighbourhood`) | **done**: [labels.md](labels.md); 24,540 STREAMFINDER members (13.5 k in the DR4 halo sample, 73 of 87 streams named) + 141 galstreams footprints | Building an evaluation set |
| 4 | **Method A: anomaly detection (Via Machinae-style)**: normalizing flow / density estimate of PM given position+photometry in sky patches; flag overdense line-like structures (Hough/RANSAC) | **done**: [anomaly.md](anomaly.md); conditional NSF background + Poisson box score; DR4 detects 31/69 known streams vs DR3 22, higher member recall for 38/68 | Deep generative models, anomaly detection |
| 5 | **Method B: 6D clustering**: orbits with `galpy`/`agama` for the RV sample; HDBSCAN in (E, L_z, J_R) | **done**: [iom.md](iom.md); 168 k (DR4) vs 82 k (DR3) 6D halo stars in McMillan17; Helmi streams, Sequoia, GSE, Thamnos recovered; 217 vs 93 clusters > 3σ | Physics-informed features, clustering |
| 6 | **DR3 vs DR4**: identical pipeline on both; recall, significance, PM width per stream | **done**: [comparison.md](comparison.md); control run on DR4 degraded to DR3 errors: 20 → 21 → 29 streams detected, 19 → 21 → 62 elongated clusters; the gain is precision. PM widths agree across releases; 17 thin streams get 1.7× tighter width intervals | Controlled comparison |
| 7 | **Candidate vetting + write-up**: isochrone consistency, metallicity coherence, interactive 3D sky viewer, RNAAS note | **done**: [vetting.md](vetting.md), [viewer.html](viewer.html), [rnaas_draft.md](rnaas_draft.md); tests calibrated on 40 known-stream clusters (30 pass CMD); of 22 unmatched candidates 15 are Sgr/Magellanic, 5 fail CMD/parallax, 1 rotates with the disc, 1 survives (346.8°, −9.7°, ~12.6 kpc) | Scientific validation, communication |

## Validation principle

Recall on known streams comes first. A new candidate is only interesting once the pipeline
demonstrably recovers GD-1, Pal 5, Orphan-Chenab, etc. at a known false-positive rate.
