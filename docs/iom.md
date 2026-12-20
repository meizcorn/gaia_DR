# Phase 5: integrals-of-motion clustering (6D sample)

Method B of the roadmap. Code: `src/gaiastreams/iom.py`; run with
`scripts/iom_summary.py`.

## Method

- **Sample**: halo-sample stars with a Gaia RV, ϖ/σ_ϖ > 5 after the parallax-bias correction and σ_RV < 10 km/s; distance = 1/ϖ. Halo: |v − v_LSR| > 210 km/s.
- **Integrals**: E, L_z (prograde > 0), L_⊥ in the McMillan (2017) potential (galpy, tabulated on an (R, z) grid); J_R, J_z and eccentricity from the Stäckel fudge.
- **Clustering**: HDBSCAN (leaf, min_cluster_size 20, min_samples 10) in (E, L_z, L_⊥) with fixed scales, identical for both releases.
- **Significance**: for each cluster, stars inside its Mahalanobis region (d < 2.13) in the data vs in 20 artificial halos, in which radial velocities are shuffled among stars at similar sky position and distance (same level-2 HEALPix pixel and distance tercile). This keeps the geometry and the PM field and erases clumping in IoM. A global shuffle was tried first and rejected: it broadens the artificial halo and makes most clusters look significant.
- **Calibration**: HDBSCAN run on 2 artificial halos and scored the same way gives the significance of clusters found in structureless data; the 'expected false' row below is the number of such clusters above threshold per halo.

![iom](img/iom.png)

## Headline

|                                        | DR3       | DR4       |
|:---------------------------------------|:----------|:----------|
| 6D stars (plx/σ > 5, σ_RV < 10 km/s)   | 1,134,374 | 3,133,105 |
| halo (\|v − v_LSR\| > 210 km/s)        | 81,569    | 167,970   |
| in clusters                            | 8,421     | 18,413    |
| HDBSCAN clusters                       | 221       | 491       |
| significant (> 3σ)                     | 93        | 217       |
| expected false (from artificial halos) | 4.5       | 8.0       |
| median σ(E) [km²/s²], common stars     | 1,775     | 1,149     |
| median σ(L_z) [kpc km/s], common stars | 69.1      | 41.1      |
| median σ(L_⊥) [kpc km/s], common stars | 50.8      | 30.6      |

On the same 5,000 stars, DR4 integrals are more precise by a median factor 1.6 in E, 1.6 in L_z and 1.7 in L_⊥.

## Significant clusters by region

Approximate literature regions in L_z, L_⊥ and eccentricity (Koppelman+2019, Naidu+2020, Lövdal+2022, Ruiz-Lara+2022), not fitted here. One structure such as GSE is split into many HDBSCAN clusters; grouping clusters into structures is left for phase 6.

| region        | DR3              | DR4               |
|:--------------|:-----------------|:------------------|
| GSE           | 87 (3,819 stars) | 196 (8,651 stars) |
| Helmi streams | 1 (156 stars)    | 1 (254 stars)     |
| Sequoia       | 2 (90 stars)     | 6 (384 stars)     |
| Thamnos       | 0                | 1 (43 stars)      |
| other         | 3 (236 stars)    | 13 (700 stars)    |

## STREAMFINDER streams in the 6D halo sample

Members with a Gaia RV that pass the 6D and halo cuts, how many sit in significant clusters, and the largest number sharing one cluster. Most thin streams are too faint for Gaia RVs, so this is a weak test; DR4's deeper RV limit is what makes it possible at all.

| stream              |   in_6d_halo_dr3 |   in_significant_dr3 |   largest_shared_cluster_dr3 |   in_6d_halo_dr4 |   in_significant_dr4 |   largest_shared_cluster_dr4 |
|:--------------------|-----------------:|---------------------:|-----------------------------:|-----------------:|---------------------:|-----------------------------:|
| OmegaCen-Fimbulthul |                8 |                    0 |                            0 |               18 |                    0 |                            0 |
| Phlegethon          |                2 |                    0 |                            0 |               13 |                    7 |                            7 |
| GD-1                |                6 |                    0 |                            0 |                5 |                    0 |                            0 |
| Slidr               |                2 |                    0 |                            0 |                5 |                    0 |                            0 |
| Gaia-7              |                3 |                    3 |                            3 |                4 |                    0 |                            0 |
| New-15              |                4 |                    0 |                            0 |                4 |                    0 |                            0 |
| SF-65               |                3 |                    0 |                            0 |                4 |                    0 |                            0 |
| SF-8                |                1 |                    1 |                            1 |                4 |                    0 |                            0 |
| Ylgr                |                2 |                    0 |                            0 |                3 |                    0 |                            0 |

## Reading the result

- **GSE** dominates: its radial, low-L_z debris is split by HDBSCAN into many small clusters
  stacked in energy, which is a known behaviour of density-based clustering on GSE.
- **Helmi streams** come out as one clean, significant clump at L_z ≈ 1100, L_⊥ ≈ 2100 in
  both releases, with 1.6× the members in DR4 and a higher significance.
- **Sequoia / retrograde high-energy debris** (L_z < −1500): 2 clusters in DR3, 6 in DR4,
  reaching L_z ≈ −2900, where DR3 has no significant group. **Thamnos** appears only in DR4.
- **"other"** clusters are mostly prograde, eccentric and low-L_⊥ (L_z 900–1600). That is where
  thick-disc stars leaking through the Toomre cut sit, so they are not claimed as new structures.
- The significance distribution of clusters in the artificial halos stays below ~3σ, so the
  3σ threshold costs a handful of false clusters per release (the 'expected false' row).

## Caveats

- Distances are 1/ϖ with ϖ/σ > 5, so the sample is local (median ~1–3 kpc beyond the phase 2 cut ϖ < 1 mas) and the distance bias is a few percent.
- The Toomre cut removes halo stars on disc-like orbits and keeps some thick-disc stars.
- Region labels are rough boxes; energies are potential-dependent and not used for labels.
