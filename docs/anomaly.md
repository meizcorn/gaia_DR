# Phase 4: proper-motion anomaly detection

Method A of the roadmap, a lightweight Via Machinae-style search. Code:
`src/gaiastreams/anomaly.py` (scoring) and `src/gaiastreams/candidates.py` (clustering,
recall); run with `scripts/run_anomaly.py <release>` then `scripts/anomaly_summary.py`.

## Method

Each of the 124 level-2 HEALPix pixels of the halo sample is a patch (stars of the
neighbouring pixels within 1° are context, so boxes at the edge are complete).

1. **Background**: a conditional neural-spline flow (`zuko`, 3 transforms, 64×64)
   learns q(μ | ξ, η), the proper-motion distribution as a smooth function of position
   in a tangent frame at the patch centre. It is trained on all stars of the patch; it is
   too smooth to follow ~1° structure, so it models the background.
2. **Score**: for each star, n = neighbours within ±0.5° on the sky and
   ±0.5 mas/yr in PM; expected E = (stars in the sky box) × (flow
   probability of the PM box). z = Poisson significance of n given E.
3. **Candidates**: stars with z > 4 are clustered over the whole sky
   with DBSCAN (0.75° and 0.75 mas/yr per unit,
   ε = 1, min_samples = 5); clusters of
   ≥ 10 stars are kept and called elongated if longer than
   2° and 3× their width.
4. **Recall**: against the phase 3 labels. A candidate matches a known stream if it
   holds ≥ 5 STREAMFINDER members or galstreams footprint stars
   (|ΔPM| < 1.5 mas/yr).

Same settings for both releases. Sources with |μ|/σ_μ < 3 are removed first: galaxies
and quasars cluster on the sky at μ ≈ 0 and were the main false positives (more in DR4,
which measures more faint sources).

![anomaly](img/anomaly.png)

## Headline

|                                                | DR3        | DR4        |
|:-----------------------------------------------|:-----------|:-----------|
| patches                                        | 124        | 124        |
| stars scored                                   | 42,696,992 | 42,719,574 |
| median time per patch [s]                      | 55         | 54         |
| stars with z > 4                               | 138,283    | 189,430    |
| clusters (≥ 10 stars)                          | 124        | 234        |
| elongated                                      | 19         | 62         |
| elongated, matched to a known stream           | 13         | 40         |
| elongated, unmatched                           | 6          | 22         |
| of which Magellanic periphery / Sagittarius    | 3          | 15         |
| streams with ≥ 10 scored members               | 69         | 69         |
| streams detected (a cluster holds ≥ 5 members) | 22         | 31         |
| median member recall at z > 4                  | 0.007      | 0.04       |
| median AUC                                     | 0.655      | 0.704      |

## DR3 vs DR4

Over the 68 STREAMFINDER streams with ≥ 10 scored members, DR4 has higher member recall for 38 (lower for 3) and a higher AUC for 52. Detected only in DR4: Orphan-Chenab, SF-45, Gaia-7, Svol, New-25, Yangtze, Gaia-12, C-22, C-20. Detected only in DR3: none.

- The comparison is conservative for DR4: the reference members were selected in DR3, so stars that only DR4 places in a stream count as false positives.
- AUC < 0.6 in DR4 for 23 streams (Phlegethon, Slidr, M68-Fjorm, Sylgr, SF-65, M92, NGC1261a, NGC6397, NGC1851, New-18, NGC1261b, SF-55, New-24, NGC3201-Gjoll, New-19, New-7, SF-8, C-7, SF-22, SF-17, M2, New-17, New-9). They include the nearby, wide streams (Phlegethon, Slidr, Sylgr, M68-Fjorm, NGC3201-Gjoll; 3–6 kpc), whose proper motion changes quickly along and across the track so a fixed ±0.5° × ±0.5 mas/yr box holds few members, and globular-cluster tails and small streams with few scored members, where the AUC is noisy. Multi-scale boxes are the obvious next step.
- Per-star recall is low in absolute terms because faint members are buried in the background at this box size; detection only needs a coherent core.

## Largest unmatched elongated candidates (DR4)

Input for vetting in phase 7. `note` flags candidates within 6° of the
Magellanic mask, and those within 10° and 1 mas/yr of the Sagittarius
track (Sgr is wider than the 3° footprint cap). The rest are not yet checked against
globular clusters, dwarf galaxies or scanning-law artefacts.

|    n |     ra |    dec |      l |      b |   length |   width |   pmra |   pmdec |   pm_spread |   g_median |   z_median | note                                   |
|-----:|-------:|-------:|-------:|-------:|---------:|--------:|-------:|--------:|------------:|-----------:|-----------:|:---------------------------------------|
| 1153 | 227.07 |  81.61 | 117.26 |  33.95 |    13.58 |    1.15 |   0.17 |   -1.17 |        0.54 |      19.59 |       4.65 |                                        |
|  467 |  26.11 | -80.83 | 300.34 | -36.03 |     3.51 |    0.73 |   1.13 |   -1.21 |        0.39 |      19.32 |       5.63 | Magellanic periphery                   |
|  323 | 227.17 |   2.85 |   2.41 |  49.19 |     6.79 |    1.75 |  -0.98 |   -0.45 |        0.52 |      19.29 |       4.67 | Sagittarius (outside capped footprint) |
|  266 | 338.46 | -16.76 |  43.78 | -56.58 |     5.42 |    1.3  |  -2.37 |   -3.43 |        0.34 |      19.88 |       4.71 | Sagittarius (outside capped footprint) |
|  209 |  86.5  | -54.51 | 262.34 | -31.12 |     2.3  |    0.64 |   1.6  |    0.05 |        0.24 |      19.18 |       5.11 | Magellanic periphery                   |
|  154 | 264.65 |  74.67 | 105.92 |  30.88 |     3.9  |    1.01 |  -0.45 |   -1.35 |        0.25 |      19.68 |       4.42 |                                        |
|   93 | 223.81 |   1.77 | 357.67 |  50.98 |     3.6  |    0.5  |  -0.93 |   -0.34 |        0.25 |      19.48 |       4.63 | Sagittarius (outside capped footprint) |
|   86 | 219.41 |   5.3  | 356.88 |  56.6  |     3.71 |    0.65 |  -0.94 |   -0.41 |        0.23 |      19.29 |       4.5  | Sagittarius (outside capped footprint) |
|   74 | 311.61 | -25.21 |  20.11 | -35.55 |     2.74 |    0.71 |  -2.91 |   -2.55 |        0.22 |      19.66 |       4.38 | Sagittarius (outside capped footprint) |
|   69 | 159.66 |  18.08 | 222.36 |  58.15 |     2.65 |    0.85 |  -1.93 |   -1.46 |        0.22 |      19.61 |       4.44 | Sagittarius (outside capped footprint) |
|   69 | 315.54 | -34.46 |   9.51 | -40.86 |     2.42 |    0.47 |  -2.37 |   -2.2  |        0.24 |      19.15 |       4.39 | Sagittarius (outside capped footprint) |
|   63 | 229.82 | -20.69 | 343.57 |  30.28 |     3.23 |    0.39 |  -1.26 |   -0.33 |        0.52 |      19.33 |       4.62 | Sagittarius (outside capped footprint) |
|   61 | 346.81 |  -9.71 |  63.31 | -59.88 |     2.29 |    0.42 |   0.42 |   -4.67 |        0.28 |      19.66 |       4.59 |                                        |
|   50 | 216.52 | -12.35 | 336.17 |  44.33 |     2.98 |    0.35 |  -1.02 |   -0.48 |        0.25 |      19.21 |       4.47 | Sagittarius (outside capped footprint) |
|   46 | 330.26 | -19.68 |  34.4  | -50.39 |     3.02 |    0.93 |  -2.59 |   -3.32 |        0.26 |      20.04 |       4.34 | Sagittarius (outside capped footprint) |

## Per-stream recall (STREAMFINDER streams with ≥ 10 scored members)

| stream              |   members_scored_dr4 |   recall_z_dr3 |   recall_z_dr4 |   auc_dr3 |   auc_dr4 | detected_dr3   | detected_dr4   |
|:--------------------|---------------------:|---------------:|---------------:|----------:|----------:|:---------------|:---------------|
| OmegaCen-Fimbulthul |                 1614 |          0.034 |          0.05  |     0.693 |     0.703 | True           | True           |
| GD-1                |                 1361 |          0.441 |          0.602 |     0.86  |     0.876 | True           | True           |
| Jhelum-b            |                  974 |          0.043 |          0.113 |     0.835 |     0.864 | True           | True           |
| Ylgr                |                  781 |          0.061 |          0.186 |     0.785 |     0.808 | True           | True           |
| Orphan-Chenab       |                  645 |          0.019 |          0.265 |     0.839 |     0.889 | False          | True           |
| Phlegethon          |                  596 |          0.227 |          0.322 |     0.392 |     0.482 | True           | True           |
| SF-15               |                  517 |          0.058 |          0.147 |     0.878 |     0.889 | True           | True           |
| SF-45               |                  387 |          0.003 |          0.096 |     0.728 |     0.756 | False          | True           |
| Slidr               |                  326 |          0.031 |          0.083 |     0.476 |     0.548 | True           | True           |
| M68-Fjorm           |                  285 |          0     |          0.007 |     0.416 |     0.519 | False          | False          |
| Gaia-7              |                  280 |          0.018 |          0.221 |     0.809 |     0.848 | False          | True           |
| Ophiuchus           |                  271 |          0.421 |          0.542 |     0.849 |     0.826 | True           | True           |
| Sylgr               |                  254 |          0     |          0.012 |     0.505 |     0.571 | False          | False          |
| SF-65               |                  233 |          0     |          0     |     0.546 |     0.563 | False          | False          |
| Svol                |                  219 |          0.005 |          0.046 |     0.655 |     0.704 | False          | True           |
| SF-51               |                  210 |          0.015 |          0.052 |     0.781 |     0.844 | False          | False          |
| Gaia-1              |                  198 |          0.102 |          0.303 |     0.578 |     0.668 | True           | True           |
| C-9                 |                  183 |          0.005 |          0.033 |     0.695 |     0.713 | False          | False          |
| C-24                |                  223 |          0.017 |          0.04  |     0.725 |     0.782 | False          | False          |
| NGC288              |                  173 |          0.058 |          0.15  |     0.541 |     0.668 | True           | True           |
| NGC1261             |                  172 |          0.174 |          0.198 |     0.668 |     0.652 | True           | True           |
| M92                 |                  154 |          0.149 |          0.188 |     0.534 |     0.545 | True           | True           |
| AAU-ATLAS           |                  185 |          0.157 |          0.503 |     0.893 |     0.913 | True           | True           |
| New-15              |                  152 |          0     |          0     |     0.558 |     0.644 | False          | False          |
| Gaia-10             |                  141 |          0.128 |          0.44  |     0.864 |     0.905 | True           | True           |
| Gaia-6              |                  140 |          0.1   |          0.279 |     0.789 |     0.809 | True           | True           |
| NGC1261a            |                  136 |          0.132 |          0.132 |     0.535 |     0.422 | True           | True           |
| Cetus-Palca         |                  138 |          0     |          0.007 |     0.768 |     0.827 | False          | False          |
| Kshir               |                  134 |          0.007 |          0.015 |     0.758 |     0.77  | False          | False          |
| Pal5                |                  128 |          0.289 |          0.555 |     0.878 |     0.927 | True           | True           |
| Leiptr              |                  124 |          0.008 |          0.073 |     0.665 |     0.774 | False          | False          |
| New-25              |                  121 |          0.017 |          0.041 |     0.74  |     0.741 | False          | True           |
| Yangtze             |                  149 |          0.027 |          0.215 |     0.825 |     0.882 | False          | True           |
| NGC6397             |                  111 |          0     |          0     |     0.597 |     0.591 | False          | False          |
| NGC1851             |                  105 |          0.438 |          0.419 |     0.573 |     0.543 | True           | True           |
| TucanaIII           |                  102 |          0.225 |          0.461 |     0.783 |     0.854 | True           | True           |
| New-18              |                  103 |          0     |          0     |     0.54  |     0.512 | False          | False          |
| M5                  |                   91 |          0     |          0.033 |     0.673 |     0.792 | False          | False          |
| NGC1261b            |                   70 |          0.171 |          0.171 |     0.524 |     0.384 | True           | True           |
| SF-55               |                   70 |          0     |          0     |     0.271 |     0.267 | False          | False          |
| Phoenix             |                   58 |          0.121 |          0.345 |     0.871 |     0.909 | True           | True           |
| New-24              |                   56 |          0     |          0     |     0.565 |     0.562 | False          | False          |
| New-22              |                   55 |          0     |          0     |     0.649 |     0.75  | False          | False          |
| M30                 |                   54 |          0     |          0     |     0.837 |     0.823 | False          | False          |
| C-11                |                   52 |          0     |          0     |     0.608 |     0.645 | False          | False          |
| NGC3201-Gjoll       |                   48 |          0     |          0     |     0.285 |     0.406 | False          | False          |
| Gaia-12             |                   44 |          0     |          0.227 |     0.846 |     0.93  | False          | True           |
| NGC5466             |                   43 |          0.047 |          0.023 |     0.644 |     0.667 | False          | False          |
| C-19                |                   40 |          0     |          0     |     0.62  |     0.742 | False          | False          |
| C-22                |                   39 |          0.026 |          0.282 |     0.759 |     0.873 | False          | True           |
| New-19              |                   38 |          0     |          0     |     0.559 |     0.57  | False          | False          |
| New-27              |                   36 |          0     |          0     |     0.782 |     0.848 | False          | False          |
| SGP-S               |                   36 |          0     |          0.028 |     0.689 |     0.85  | False          | False          |
| New-7               |                   37 |          0     |          0     |     0.112 |     0.206 | False          | False          |
| SF-8                |                   27 |          0     |          0     |     0.149 |     0.098 | False          | False          |
| C-7                 |                   31 |          0     |          0     |     0.591 |     0.588 | False          | False          |
| C-23                |                   29 |          0     |          0     |     0.751 |     0.687 | False          | False          |
| C-20                |                   29 |          0.069 |          0.276 |     0.839 |     0.91  | False          | True           |
| NGC7492             |                   26 |          0.231 |          0.385 |     0.875 |     0.92  | True           | True           |
| SF-22               |                   25 |          0.12  |          0     |     0.285 |     0.17  | False          | False          |
| SF-17               |                   17 |          0     |          0     |     0.062 |     0.058 | False          | False          |
| C-25                |                   20 |          0     |          0     |     0.576 |     0.684 | False          | False          |
| New-11              |                   18 |          0     |          0     |     0.554 |     0.654 | False          | False          |
| Gaia-11             |                   14 |          0     |          0     |     0.647 |     0.819 | False          | False          |
| M2                  |                   14 |          0.286 |          0.286 |     0.545 |     0.503 | False          | False          |
| New-17              |                   12 |          0     |          0     |     0.123 |     0.185 | False          | False          |
| Cetus-New           |                   11 |          0     |          0     |     0.714 |     0.725 | False          | False          |
| New-9               |                   10 |          0     |          0     |     0.154 |     0.309 | False          | False          |
