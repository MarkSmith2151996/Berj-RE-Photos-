# Standalone pole tracer

`poles.fit(photo, seed, prior, bodies)` works on one co-registered native BGR crop. Supply the standing-line pixels for **one** object as `seed` (combine fragments that belong to the same shaft), its local share of the existing protection mask as `prior`, and the removed-object body mask. It returns a Boolean crop mask, constant shaft width, edge-support confidence and reasons to review the trace. It fits paired sides in visible rows, bridges interior gaps, and only extends beyond the seed where the prior supports the axis. The shaft can overlap a car mask when the pole is in front of that car. Endpoints, tapered shafts and wider hardware still need visual review.

Use `point_part` to edge-snap and rasterize proposed crop-local polygons. `accept_part` can check a point polygon or segmentation proposal against the shaft, exclusion masks and an area limit. These are geometric checks, not object recognition. Existing stage callers do not use this module.

Tests: `.venv/bin/python -m unittest discover -s pipeline/v3/define -t .`.
