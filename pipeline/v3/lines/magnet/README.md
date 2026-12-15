# Line magnet

```bash
python -m pipeline.v3.lines.magnet --photo PHOTO --camera CAMERA --drone DRONE --aerial PLACED --out VECTORS
```

The camera is a ground-feet-to-native-photo homography (`loop.json` or a numeric `.npy` matrix). The drone input can be a metric `lines`/`zones`/`grids` trace; the aerial input is a metric `marks` document. A mark can use `ground_ft`, `points`, or metric `pts`. Normalized `kind` and stable `group`/`zone`/`row` identifiers control matching and keep the pose independent of reporting sectors. `--explicit-drone-only` restricts the trace to its explicit paths for legacy frame replay. `--frame X0 Y0 X1 Y1` uses native photo coordinates; like the prototype, it selects strokes by vertices with context instead of clipping them before fitting.

`--coarse-aerial FILE` takes whole fallback groups outside the detailed trace's coverage buffer. The fallback's own `ground_to_photo` matrix is honored if present. `--retraces FILE` adds accepted, drone-owned retraces from a final mark ledger. Optional `--map`, `--lot`, `--objects`, `--wires`, and `--hard` inputs must use the same native frame as the photo. `--settings JSON` overrides named defaults in `align.Settings`.

The magnet fits one shift, rotation and axial stretch per group from typed drone neighbors and pavement-gated photo strips. The translation of a row is capped at 1.5 ft. A zone may use up to 4 ft but a move beyond 1.5 ft needs positive drone agreement. Snapped zones with sufficient drone agreement are drawn whole; a stripe can be clipped only when its own edges close a polygon. The drone's redundant overlaps are accounted for in the ledger, and longer uncovered segments can still be retained.

`result.json` includes source IDs and coordinates in both frames; `ledger.json` accounts for drawn, matched, trimmed, filtered and out-of-scope strokes. `magnet_log.json` includes candidate and applied poses, cap hits, acceptance reasons, and held-out nearest same-kind distances. It reports the prototype's independent distance censor as well as a common-sample check. Holdouts are by drone stroke ID, not by entire physical row or location.

Use `--prior FILE --lot MASK --sectors POLYGONS.json` for independent strip-detector comparisons against another drawing. `audit_photo_max_pixels` bounds the detector's analysis canvas; `metrics.json` records the actual analysis and native dimensions. The fit, vector projections, sharpness criterion and review JPGs still use native pixels. `--pictures PRIVATE_DIR` saves diagnostic JPGs. `--cards PRIVATE_WORK` stages equal-ink cards for `python -m pipeline.v3.lines.grade grade --work PRIVATE_WORK --model LOGIN_MODEL`; the ballot result does not change any vectors. Use private scratch for these image outputs.

```bash
python -m unittest pipeline.v3.lines.magnet.test_magnet -v
```
