# Phase 1 — Dataset preparation

## Plan

Audit extracted RDD2022 images and Pascal VOC XML annotations before training. Keep the class order D00, D10, D20, D40 and record excluded classes. Decode every image, validate its dimensions and boxes, and hash image bytes to identify exact duplicates.

Use seeded numeric filename blocks for India (roughly 70/15/15). Random image splitting risks nearby frames appearing in both training and evaluation. True route identifiers are preferable but the inspected filenames show only country and numeric index. Grouping is a proxy and cannot establish geographic independence. Japan and Czech are training-only additions for the later experiment.

Write normalized YOLO labels and image manifests, with empty labels for images without target objects. Generate aggregate EDA and local visual verification samples. DVC will version the prepared data and use a local remote. Avoid uploading dataset imagery or weights to Git.

Pitfalls include non-target classes, malformed or out-of-bounds boxes, duplicate images, ambiguous VOC coordinate conventions, and Windows filesystem overhead. Never silently turn missing annotations into negatives.

## Concepts and interview preparation

- **Bounding boxes.** Pascal VOC gives corners in pixels. YOLO uses a zero-based class ID and normalized center, width and height. For a 100 × 200 image with corners (10, 20) and (30, 60), the normalized coordinates are (0.2, 0.2, 0.2, 0.2). Normalizing makes label coordinates independent of image resolution. We interpret source coordinates as continuous pixel edges, consistent with numeric box corners in the dataset article, and reject invalid boxes.
- **Negative images.** An empty label file means there are zero target boxes. It teaches a detector that normal road textures should yield no detections. A missing XML could instead be a lost annotation and is excluded.
- **Leakage.** If camera frames 101 and 102 show the same pothole, training on one and testing on the other may exaggerate performance. Grouping numerical ranges reduces that risk. Unknown route boundaries still limit the strength of the evaluation.
- **DVC.** A pointer records a content hash and path in Git. The cache stores the actual content by hash. A remote is a separate store for cache objects, and dvc push/pull transfers them. For example, changing a YOLO label changes its hash and the enclosing directory hash. The previous snapshot can be restored with its Git revision and DVC data. A dvc.yaml stage can describe commands, inputs and outputs, and dvc repro reruns stages whose dependencies changed. This phase uses an explicit preparation command and dvc add for a snapshot.

### Interview questions

1. Why group files before splitting? Nearby frames may share visual content. Grouping makes evaluation more realistic, although filename order is only a proxy for collection sequences.
2. Why use normalized YOLO labels? Each box can be represented consistently as a fraction of its image dimensions. Resizing an image preserves the relative coordinates.
3. Why preserve images with no target boxes? They help the detector learn background and reduce false positives.
4. Why keep India-only evaluation? The intended domain is India, so holding its test set fixed lets us compare training-country choices.
5. How does DVC complement Git? Git versions code and content pointers, while DVC versions large datasets in a cache and remote.
6. What cannot this split prove? It cannot guarantee route or city independence or generalization to Mumbai phone images.
