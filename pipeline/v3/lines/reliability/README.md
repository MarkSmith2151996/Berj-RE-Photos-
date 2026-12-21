# Evidence Reliability Tool (ERT)

`pipeline.v3.lines.reliability` is a standalone, report-only package. It measures
whether the raw camera can resolve each supplied one-foot paint piece before
reading the existing `PaintMap` answer. It does not change or connect to the
magnet, renderer, camera, masks, defaults, or any accepted artifact; no other
module imports this package.

For every piece, ERT records the homography-projected 4-inch width, local blur
sigma interpolated from stored edge measurements, blur attenuation, lot/hidden/
vehicle/frame cover, expected mark colour, `PaintMap.at` flags, and one of the
frozen evidence states. Blue paint is limited because PaintMap is luminance-only.
Detector output is never part of the visibility class.

The command accepts files and frame boxes as runtime inputs. It contains no
photo coordinates, mark IDs, property names, or answer-key data. The optional
blind-label join is a separate post-label report step that reads the completed
label file and mapping key; ERT's raw sidecar itself remains label-free.

Run tests with:

```bash
.venv/bin/python -m pytest pipeline/v3/lines/reliability/test_reliability.py
```
