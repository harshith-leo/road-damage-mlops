# Residual low-hash test pairs (pre-training review)

Eight of the 1,156 fixed India test images (0.7%) have a nearest training pHash distance of six bits. A low pHash indicates similar global patterns. Exact image matching, secondary dHash, thumbnail color similarity and local geometry were already used in the Phase 1 leakage audit.

| Test image | Closest training image | pHash | dHash | RGB MAE (0–255) | Visual assessment |
|---|---|---:|---:|---:|---|
| India_000743 | India_007407 | 6 | 14 | 22.0 | Similar road layout, different traffic and foreground |
| India_007876 | India_003426 | 6 | 20 | 24.9 | Similar lighting, different vehicle positions and roadside details |
| India_008632 | India_001074 | 6 | 27 | 34.3 | Different road barriers, structures and viewpoints |
| India_004815 | India_005605 | 6 | 22 | 27.3 | Different road type and structures |
| India_008192 | India_000428 | 6 | 16 | 24.8 | Similar road corridor, changed roadside signs and foreground |
| India_009791 | India_008604 | 6 | 19 | 35.3 | Different illumination and road appearance |
| India_006223 | India_002498 | 6 | 23 | 29.9 | Different road setting and buildings |
| India_003856 | India_007052 | 6 | 18 | 40.1 | Different road scene |

All eight pairs were inspected locally; each has one closest pHash match. None shows convincing near-identical frames or the same identifiable damage instance. The dHash and color differences corroborate that these are low-hash candidates, rather than confirmed duplicates. Similar corridors could still overlap geographically.

**Decision: retain all eight images** on the previously frozen holdout. Removing visually similar but unconfirmed candidates could bias the test distribution. No model predictions or test labels were used in this determination. The images will be evaluated exactly once with the selected final checkpoint. Source measurements: [residual_test_pairs.json](residual_test_pairs.json).
