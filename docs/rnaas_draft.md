# What Gaia DR4 adds to stellar-stream searches: a controlled DR3 vs DR4 comparison

*Draft research note in the format of the Research Notes of the AAS (≤ 1000 words, one figure).
Not submitted. Author and affiliation to be filled in.*

**Author:** [name], [affiliation]

## Abstract

We run one stellar-stream search pipeline, unchanged, on the Gaia DR3 and DR4 high-latitude
halo samples, and on a control release in which DR4 astrometry is degraded to DR3 precision.
A conditional normalizing-flow background plus local proper-motion overdensity search recovers
29 of 69 known STREAMFINDER streams in DR4, against 20 in DR3 and 21 in the degraded control.
The gain therefore comes from astrometric precision rather than from new sources. Intrinsic
proper-motion widths measured on the same stars agree between releases, while the width
intervals of thin streams tighten by 1.7×. A six-dimensional integrals-of-motion clustering of
the radial-velocity sample finds 217 significant clusters in DR4 against 93 in DR3.

## Data and method

The halo sample has |b| > 30°, G < 20.5, ϖ < 1 mas and RUWE < 1.4: 66.6 M stars in DR3 and
69.1 M in DR4, whose proper-motion errors are 2.9× smaller. Labels are 24,540 STREAMFINDER
members (Ibata et al. 2024) mapped to DR4 through `dr3_neighbourhood`, and 141 galstreams
tracks (Mateu 2023).

*Method A* models, in each of 124 HEALPix patches, the proper-motion density of the field
conditioned on sky position with a neural-spline flow. Each star is scored by the Poisson
significance of the stars in a 0.5° × 0.5 mas/yr box around it, relative to the flow's
expectation. Stars with z > 4 are grouped with DBSCAN in sky and proper motion.

*Method B* computes E, L_z and L_⊥ in the McMillan (2017) potential for halo stars with radial
velocities (ϖ/σ > 5). It clusters them with HDBSCAN and scores each cluster against artificial
halos in which radial velocities are shuffled among stars at similar sky position and distance.

The *control release* adds Gaussian noise to DR4 parallaxes and proper motions so that each
star's errors equal the median DR3 error at its G magnitude and sky pixel. On 13,213 stars
present in both releases, the degraded errors are within 2–5% of DR3.

## Results

1. **Detections.** Known streams detected (a cluster holds ≥ 5 members), using the same member
   stars in every release: DR3 20, degraded DR4 21, DR4 29. Elongated clusters: 19, 21, 62.
   Seven of the nine streams DR4 adds need DR4 precision; the other two (Gaia-7 and a segment
   of Orphan-Chenab) come from DR4's sources.
2. **Proper-motion widths.** Intrinsic dispersions fitted with per-star errors agree between
   releases (median ratio 1.04), as physical widths should. For the 17 streams narrower than
   the typical DR3 per-star error, the 95% interval on the width is 1.7× narrower in DR4.
3. **Integrals of motion.** DR4 has 2.1× more 6D halo stars and 1.6× tighter integrals. The
   Helmi streams form one stable cluster in both releases (68–79% of shared stars stay
   clustered). Retrograde high-energy debris (Sequoia region) splits into 6 significant
   clusters in DR4 against 2 in DR3.
4. **Candidates.** The 22 unmatched elongated DR4 clusters were vetted with the same tests as
   40 clusters matching known streams. The tests are CMD consistency with M92/M13 loci, parallax
   versus CMD distance, implied rotation, RR Lyrae, XP metallicity and DR3 persistence.
   Fifteen are Sagittarius or Magellanic debris. Five fail the CMD or parallax test. A 13.6°
   structure near the north celestial pole rotates with the disc (v_φ ≈ 200 km/s at 6.8 kpc)
   and is not a halo stream. One candidate survives every test: 61 stars, 2.3° long, at
   (α, δ) = (346.8°, −9.7°) and ≈ 12.6 kpc, with PM (0.42, −4.67) mas/yr. It is not in
   galstreams or STREAMFINDER and needs spectroscopic follow-up.

## Conclusion

For proper-motion-based stream searches at G < 20.5, DR4's main contribution is precision: with
DR3-level errors, DR4's sources give DR3's results. This suggests that searches of DR4 benefit
most where DR3 errors were comparable to stream widths: faint, distant and kinematically cold
streams.

Code and full results: https://github.com/meizcorn/gaia_DR (docs/comparison.md,
docs/vetting.md). Interactive viewer: https://meizcorn.github.io/gaia_DR/viewer.html. Figure: docs/img/comparison.png.

## References

- Gaia Collaboration (2026), Gaia Data Release 4.
- Ibata, R., et al. 2024, ApJ, 967, 89.
- Mateu, C. 2023, MNRAS, 520, 5225.
- McMillan, P. J. 2017, MNRAS, 465, 76.
