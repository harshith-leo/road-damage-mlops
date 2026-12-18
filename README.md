# AI-powered road damage detection

An MLOps portfolio project for detecting longitudinal cracks, transverse cracks, alligator cracks and potholes from road photographs.

## Dataset and evaluation

RDD2022 India is the primary target domain. The labeled source images are partitioned into local training, validation and test sets by connected groups of visually similar images and geometrically verified matches. The official competition test images lack labels, so our eventual metrics are not comparable to the CRDDC leaderboard. Japan and Czech can augment training while retaining the same India validation and test sets.

The India data originates from Delhi, Gurugram and Haryana. Mumbai is outside the observed data domain. Vehicle-mounted camera images also differ from pedestrian smartphone photos. The initial filename-block split leaked visually similar road frames. The revised content-grouped split keeps detected similarities together; route identifiers are unavailable, so residual geographic overlap remains possible. See the [leakage audit](reports/leakage_check.md). D10 has insufficient India data for model comparisons.

Dataset citation: Arya et al. (2024), *RDD2022: A multi-national image dataset for automatic road damage detection*, Geoscience Data Journal, 11(4), 846–862. [Paper](https://doi.org/10.1002/gdj3.260) and [dataset](https://doi.org/10.6084/m9.figshare.21431547.v1).

The authors' repository identifies the images as CC BY-SA 4.0. The Figshare record's license could not be independently verified during this audit. Dataset images and annotation previews remain local.

See [Phase 1 notes](docs/phases/phase-1.md) for implementation and learning notes.
