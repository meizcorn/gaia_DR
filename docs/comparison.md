# Phase 6: what DR4 adds over DR3

The phase 4 and phase 5 pipelines run unchanged on both releases. To separate *why* DR4
does better, phase 4 is also run on a control release, **DR4 with DR3 errors**
(`src/gaiastreams/degrade.py`): DR4 sources with Gaussian noise added to parallax and
proper motion so each star's errors equal the median DR3 error at its G magnitude and
sky position (level-2 HEALPix pixel, which carries the scanning-law pattern). On 13,213
STREAMFINDER stars present in both releases the degraded errors are within 2–5% of
their DR3 errors, and the noise is a fixed function of source_id. So

- DR3 → DR4 with DR3 errors: different sources and the new reduction, same precision;
- DR4 with DR3 errors → DR4: precision alone, same stars.

Comparisons below use the same STREAMFINDER member stars in every release (members
with a probable DR4 match in both halo samples), so changes are not from member lists.

![comparison](img/comparison.png)

## Result

**The gain comes from precision, not from new sources.** With DR3-level errors, DR4 detects 21 streams against 20 in DR3; with its own errors, 29. Of the 9 streams DR4 adds, 7 need DR4 precision. Elongated clusters go 19 → 21 → 62. This is the expected outcome, since DR4's proper-motion errors are ~2.9× smaller while its source list in the halo sample is only 4% longer, and it is the result phase 4 alone could not prove.

## Phase 4 (proper-motion anomalies)

|                                        | DR3           | DR4 with DR3 errors   | DR4           |
|:---------------------------------------|:--------------|:----------------------|:--------------|
| patches scored                         | 122           | 122                   | 122           |
| stars with z > 4                       | 138,283       | 158,992               | 189,430       |
| clusters / elongated / elongated known | 124 / 19 / 13 | 129 / 21 / 15         | 234 / 62 / 40 |
| streams detected (own sample)          | 22 / 69       | 23 / 69               | 31 / 69       |
| streams detected (common members)      | 20 / 69       | 21 / 68               | 29 / 68       |
| median member recall, common members   | 0.005         | 0.000                 | 0.033         |
| median AUC, common members             | 0.657         | 0.659                 | 0.710         |

- Streams detected in DR4 but not DR3 (9): C-20, C-22, Gaia-12, Gaia-7, New-25, Orphan-Chenab, SF-45, Svol, Yangtze. Lost: none.
- Already detected with DR3 errors on DR4 sources (2): Gaia-7, Orphan-Chenab.
- Detected only once DR4 precision is added (8): C-20, C-22, Gaia-12, New-25, Phoenix, SF-45, Svol, Yangtze (of these, Phoenix is also found in DR3 but lost in the control: a borderline case).
- Median change in member recall: +0.000 from sources/reduction, +0.024 from precision.

## Proper-motion widths

Intrinsic PM dispersion around a cubic track, fitted by maximum likelihood with each star's own error, on the same 135 (median) stars per stream for 56 streams with ≥ 30 common members. Intrinsic widths should not depend on the release, and they do not: the median DR4/DR3 ratio is 1.04. Most STREAMFINDER widths here (median 0.34 mas/yr) are larger than DR3 errors, because they include distance spread along the stream, track misfit and contaminants, so DR3 already resolves them; for those the interval narrows by only 1.19× (median), as it is limited by the number of members.

The gain is in the 17 streams whose width is below the typical DR3 per-star error. There the 95% interval on the width is 1.7× narrower in DR4:

| stream      |   σ_int DR3 |   σ_int DR4 |   median error DR3 |   median error DR4 |
|:------------|------------:|------------:|-------------------:|-------------------:|
| AAU-ATLAS   |       0.042 |       0.027 |              0.244 |              0.063 |
| Phoenix     |       0.023 |       0.032 |              0.177 |              0.067 |
| Pal5        |       0.055 |       0.036 |              0.138 |              0.038 |
| TucanaIII   |       0.054 |       0.045 |              0.186 |              0.058 |
| C-22        |       0.118 |       0.047 |              0.254 |              0.09  |
| Cetus-Palca |       0.043 |       0.051 |              0.068 |              0.024 |
| NGC1851     |       0.154 |       0.091 |              0.198 |              0.072 |
| NGC5466     |       0.068 |       0.093 |              0.183 |              0.061 |
| C-19        |       0.033 |       0.097 |              0.235 |              0.091 |
| SGP-S       |       0.278 |       0.104 |              0.211 |              0.074 |
| NGC288      |       0.121 |       0.133 |              0.192 |              0.055 |
| Gaia-10     |       0.073 |       0.14  |              0.266 |              0.091 |
| M30         |       0.157 |       0.151 |              0.167 |              0.065 |
| Gaia-12     |       0.054 |       0.165 |              0.255 |              0.077 |
| Leiptr      |       0.284 |       0.171 |              0.217 |              0.083 |
| M5          |       0.177 |       0.183 |              0.303 |              0.112 |
| New-22      |       0.29  |       0.267 |              0.268 |              0.101 |

## Phase 5 (integrals of motion)

Phase 5 has no degraded control (it would need degraded radial velocities too); its comparison is in [iom.md](iom.md): 2.1× more 6D halo stars and 1.6× tighter integrals in DR4. Stability of significant clusters on the 72,412 stars that are in both 6D halo samples:

| region        |   in DR3 clusters | of which in DR4 clusters   |   in DR4 clusters | of which in DR3 clusters   |
|:--------------|------------------:|:---------------------------|------------------:|:---------------------------|
| GSE           |              3450 | 12%                        |              3989 | 10%                        |
| Helmi streams |               139 | 68%                        |               120 | 79%                        |
| Sequoia       |                86 | 50%                        |               209 | 21%                        |
| Thamnos       |                 0 | –                          |                21 | 0%                         |
| other         |               193 | 17%                        |               260 | 12%                        |

The Helmi streams are stable across releases. GSE clusters are not: HDBSCAN splits GSE into small pieces whose boundaries move with the data, so the stable unit is the region, not the individual cluster.

## Per stream (phase 4, common members)

| stream              |   members |   recall DR3 |   recall DR4(DR3 err) |   recall DR4 | det. DR3   | det. DR4(DR3 err)   | det. DR4   |
|:--------------------|----------:|-------------:|----------------------:|-------------:|:-----------|:--------------------|:-----------|
| OmegaCen-Fimbulthul |      1574 |        0.034 |                 0.024 |        0.05  | True       | True                | True       |
| GD-1                |      1356 |        0.441 |                 0.445 |        0.602 | True       | True                | True       |
| Jhelum-b            |       973 |        0.043 |                 0.041 |        0.113 | True       | True                | True       |
| Ylgr                |       771 |        0.061 |                 0.045 |        0.187 | True       | True                | True       |
| Orphan-Chenab       |       631 |        0.019 |                 0.04  |        0.258 | False      | True                | True       |
| Phlegethon          |       580 |        0.228 |                 0.253 |        0.328 | True       | True                | True       |
| SF-15               |       517 |        0.058 |                 0.035 |        0.147 | True       | True                | True       |
| SF-45               |       386 |        0.003 |                 0.005 |        0.096 | False      | False               | True       |
| Slidr               |       321 |        0.031 |                 0.038 |        0.081 | True       | True                | True       |
| M68-Fjorm           |       285 |        0     |                 0     |        0.007 | False      | False               | False      |
| Gaia-7              |       271 |        0.015 |                 0.07  |        0.221 | False      | True                | True       |
| Ophiuchus           |       271 |        0.421 |                 0.413 |        0.542 | True       | True                | True       |
| Sylgr               |       240 |        0     |                 0     |        0.012 | False      | False               | False      |
| SF-65               |       232 |        0     |                 0     |        0     | False      | False               | False      |
| C-24                |       221 |        0.018 |                 0.011 |        0.041 | False      | False               | False      |
| Svol                |       219 |        0.005 |                 0.005 |        0.046 | False      | False               | True       |
| SF-51               |       209 |        0.015 |                 0     |        0.053 | False      | False               | False      |
| Gaia-1              |       196 |        0.102 |                 0.128 |        0.301 | True       | True                | True       |
| AAU-ATLAS           |       185 |        0.157 |                 0.149 |        0.503 | True       | True                | True       |
| C-9                 |       182 |        0.005 |                 0.005 |        0.033 | False      | False               | False      |
| NGC288              |       173 |        0.058 |                 0.069 |        0.15  | True       | True                | True       |
| NGC1261             |       172 |        0.174 |                 0.157 |        0.198 | True       | True                | True       |
| M92                 |       154 |        0.149 |                 0.13  |        0.188 | True       | True                | True       |
| New-15              |       150 |        0     |                 0     |        0     | False      | False               | False      |
| Yangtze             |       147 |        0.027 |                 0.008 |        0.218 | False      | False               | True       |
| Gaia-10             |       141 |        0.128 |                 0.05  |        0.44  | True       | True                | True       |
| Gaia-6              |       140 |        0.1   |                 0.15  |        0.279 | True       | True                | True       |
| Cetus-Palca         |       136 |        0     |                 0     |        0.007 | False      | False               | False      |
| Kshir               |       134 |        0.007 |                 0.007 |        0.015 | False      | False               | False      |
| Pal5                |       128 |        0.289 |                 0.242 |        0.555 | True       | True                | True       |
| Leiptr              |       122 |        0.008 |                 0.025 |        0.074 | False      | False               | False      |
| New-25              |       121 |        0.017 |                 0.017 |        0.041 | False      | False               | True       |
| NGC6397             |       109 |        0     |                 0     |        0     | False      | False               | False      |
| NGC1851             |       105 |        0.438 |                 0.413 |        0.419 | True       | True                | True       |
| TucanaIII           |       102 |        0.225 |                 0.212 |        0.461 | True       | True                | True       |
| New-18              |       102 |        0     |                 0     |        0     | False      | False               | False      |
| M5                  |        91 |        0     |                 0     |        0.033 | False      | False               | False      |
| NGC1261a            |        88 |        0     |                 0     |        0     | False      | False               | False      |
| SF-55               |        68 |        0     |                 0     |        0     | False      | False               | False      |
| Phoenix             |        58 |        0.121 |                 0.086 |        0.345 | True       | False               | True       |
| New-24              |        56 |        0     |                 0     |        0     | False      | False               | False      |
| New-22              |        55 |        0     |                 0     |        0     | False      | False               | False      |
| M30                 |        54 |        0     |                 0     |        0     | False      | False               | False      |
| C-11                |        49 |        0     |                 0     |        0     | False      | False               | False      |
| NGC3201-Gjoll       |        46 |        0     |                 0     |        0     | False      | False               | False      |
| Gaia-12             |        44 |        0     |                 0     |        0.227 | False      | False               | True       |
| NGC5466             |        43 |        0.047 |                 0     |        0.023 | False      | False               | False      |
| C-19                |        40 |        0     |                 0     |        0     | False      | False               | False      |
| C-22                |        39 |        0.026 |                 0     |        0.282 | False      | False               | True       |
| New-19              |        38 |        0     |                 0     |        0     | False      | False               | False      |
| New-7               |        36 |        0     |                 0     |        0     | False      | False               | False      |
| New-27              |        36 |        0     |                 0     |        0     | False      | False               | False      |
| SGP-S               |        36 |        0     |                 0     |        0.028 | False      | False               | False      |
| C-7                 |        31 |        0     |                 0     |        0     | False      | False               | False      |
| C-23                |        29 |        0     |                 0     |        0     | False      | False               | False      |
| C-20                |        29 |        0.069 |                 0.036 |        0.276 | False      | False               | True       |
| NGC7492             |        26 |        0.231 |                 0.231 |        0.385 | True       | True                | True       |
| SF-22               |        25 |        0.12  |                 0     |        0     | False      | False               | False      |
| SF-8                |        25 |        0     |                 0     |        0     | False      | False               | False      |
| C-25                |        20 |        0     |                 0     |        0     | False      | False               | False      |
| New-11              |        18 |        0     |                 0     |        0     | False      | False               | False      |
| SF-17               |        17 |        0     |                 0     |        0     | False      | False               | False      |
| NGC1261b            |        15 |        0     |                 0     |        0     | False      | False               | False      |
| Gaia-11             |        14 |        0     |                 0     |        0     | False      | False               | False      |
| M2                  |        14 |        0.286 |                 0.286 |        0.286 | False      | False               | False      |
| New-17              |        12 |        0     |                 0     |        0     | False      | False               | False      |
| Cetus-New           |        11 |        0     |                 0     |        0     | False      | False               | False      |
| New-9               |        10 |        0     |                 0     |        0     | False      | False               | False      |
| New-14              |       nan |        0     |               nan     |      nan     | False      | False               | False      |
