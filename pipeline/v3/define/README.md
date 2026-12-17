# Scene box outline experiment

This is a standalone, CPU-only experiment. It does not call the scene judge or change an image or pipeline stage.

```python
from pipeline.v3.define import outline

result = outline(box_xyxy, daylight_bgr, removed_body_mask, method='grabcut')
```

Use half-open native pixel bounds `(left, top, right, bottom)`, a BGR `uint8` daylight image, and a co-registered 2-D removal-body raster (any nonzero value is excluded). The result contains a Boolean mask local to the clipped `result.box`, a confidence between 0 and 1, and separate counts for candidate pixels excluded by the body raster and its three-pixel Euclidean margin. Confidence reflects edge support and the fraction of the proposal left after exclusion. It is not an estimate of object correctness or completeness.

`grabcut` starts from box membership and the surrounding background. `lab-grow` estimates the background colour from the outer ring and grows connected regions from contrast seeds in the box. Both can return empty; neither infers occluded shape or verifies that the body raster includes every vehicle pixel. The default is an experimental choice, not a real-photo benchmark winner.

Run `.venv/bin/python -m unittest pipeline.v3.define.test_define`. The archive comparison is in the shared `RE-095/` report directory.
