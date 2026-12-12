# Drone-only sector replay

Run from the project checkout with the project interpreter and a logged-in Codex CLI. Use a private scratch folder with a `blind/` subfolder. The source and lot mask must use the camera map's native photo frame.

```sh
.venv/bin/python -m pipeline.v3.lines.droneagent plan SCRATCH --photo PHOTO --lot LOT --camera LOOP_JSON
.venv/bin/python -m pipeline.v3.lines.droneagent stage SCRATCH --photo PHOTO --camera LOOP_JSON --sector SECTOR
.venv/bin/python -m pipeline.v3.lines.droneagent trace SCRATCH --sector SECTOR
```

Pick sector IDs from `grid.jpg`. `stage` walks the camera map from each sector directly into the original resolution and writes a separate view-only workspace per session. Use `--original` with `stage` if the rectified source is a registered derivative and the original exposure should supply the oblique panel. The session uses the replay method and lessons and returns explicit strokes and optional zone clips and grids. Numeric image transforms are isolated in `scale.json`; no comparison evidence is passed to Codex.

After sessions finish, create `SHARED/vectors` and `PRIVATE` and run the compare command once per sector, in a separate process for each sector, then run the final aggregate. `CONFIG` is a placement inputs JSON supplying the photo, calibrated camera and masks for the autotrace paint check. `PLACED` contains ground-coordinate aerial strokes. Pass the co-registered raw photo to `--original` for the final perspective plate.

```sh
.venv/bin/python -m pipeline.v3.lines.droneagent.compare SCRATCH CONFIG PLACED SHARED PRIVATE SECTOR
.venv/bin/python -m pipeline.v3.lines.droneagent.compare SCRATCH CONFIG PLACED SHARED PRIVATE SECTORS... --finish --original ORIGINAL
```

The metric replay retains `lines`, `zones`, `grids` and their visibility and color. Grid coefficients use `pitch_ft` and `phase_ft` in that same ground frame. Independent records in overlapping sectors are intentionally not fused. Comparisons count clipped physical strokes, not clip polygons. Matched offsets are median nearest-centerline separations over the gated overlapping samples, not endpoint errors; the per-match ledger records both. The strip map provides supporting evidence and is not an answer key. It may reject faded paint, especially at a wire or in a shadow.
