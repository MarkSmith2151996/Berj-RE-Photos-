"""RE-060 grader: scores traces of the county aerial against ChatGPT's v22 Fraser trace.

This package is the only code that reads the v22 export. The tracer must never import it; between
rounds it may receive ``score.scores_only(...)`` (plain numbers, no geometry).

- ``register``: v22 screenshot -> aerial homography (SIFT, ratio test, RANSAC similarity, homography),
  held-out and independent-detection residual checks.
- ``v22``: v22 categories in aerial pixels; v22's own render.py replay, warped for pictures.
- ``bluepaint``: faint blue paint and occluders (cars, shadows) on the aerial, for the handicap scores.
- ``score``: trace categories (type first), line/zone/group matching (many-to-one, splits/merges),
  errors, IoU, stripe angle/spacing, paint shares (best phase for every trace, as drawn apart).
- ``pictures``: registration check, triptych, per-handicap-group strips, score table.
"""
