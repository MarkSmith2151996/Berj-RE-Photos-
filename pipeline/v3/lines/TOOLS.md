# Property photo lines

```bash
run-capped 6G .venv/bin/python -B -m pipeline.v3.lines all \
  --image /private/new-photo/daylight.png --slab /private/new-photo/cleared.png \
  --outline /private/new-photo/lot.png --keep /private/new-photo/keep.png \
  --original /private/new-photo/original.jpg --out /private/new-photo/lines \
  --reference /private/new-photo/reference.json --vision-limit 60
```

The five required inputs refer to one photo. Four image/mask layers must share the same native frame. The original supplies metadata and may be a different size. `--paint` and `--occlusion` optionally point to same-frame prior paint and vehicle masks. `--vision-limit 0` disables both judges. Omit `--reference` for a photo-only run. Keep client-photo outputs private.

| CLI stage | Callable | Output |
|---|---|---|
| `wipe` | `wipe.paint_wipe(photo)` | Clean master, replay alpha, and donor/residual ledger |
| `registration` | `__main__.register_camera(photo)` | Camera and registration JSON and optional ephemeral imagery |
| `layout` | `layout.build_layout(photo)` | Registration, native and ground vectors, per-row measurements, palettes and source overlays |
| `overhead` | `overhead.run(photo, workers, vision_limit)` | Reference source receipt, metric pattern, held-out audit, V1-first layout, renders and optional pattern ballots |
| `render` | `render.render_lines(photo)` | Both q93 JPEGs, lossless frames, separable paint alpha, and containment checks |
| `judge` | `__main__.judge_lines(photo, workers, limit)` | Codex ChatGPT-login, line-specific blind votes and planted controls |
| `all` | `__main__.run_lines(photo, workers=…, vision_limit=…)` | Wipe, native layout, optional overhead merge (includes render), and lines judge in separate processes |

An optional `--recipe` private JSON can supply measured observations (`visible_markings`: type, color, photo_px, optional fill; `rows`: color, visible indices, lines_px; `paint_flag_boxes`: XYXY inspector regions). This lets geometric or symbolic traces that the conservative streak detector misses enter from independent per-photo evidence. No recipe is required to execute. Automatic detection is not a completeness or classification guarantee; a review pass is still required for ADA symbols, hatch boundaries, arrows, and stop bars. Hidden strokes are limited to bracketed missing indices over supplied occlusions. Areas without an observed row or marking receive no paint by default.

`reference_scale` can specify independently measured `feet` and `photo_px` for two ground points. Without physical height or that distance the camera falls back to row geometry, with **relative** coordinates and approximate paint widths: a single uncalibrated image cannot recover absolute feet. Height derived from relative altitude is approximate. Legacy Esri fetch is opt-in (`satellite: true` in the native recipe); it now removes tiles and never writes the imagery overlay. Sampled colors and geometry are per photo. Image-space detection and raster settings use native-width scaling; 4× subpixel sampling is resolution independent.

## Reference capture and measurement

- Install the optional Playwright Python binding in the project environment (`.venv/bin/python -m pip install playwright`). No browser download is required. Allocate a dedicated PC Chrome with Custodian `create_browser_sessions`, export its returned endpoint as `LINES_CHROME_CDP`, run, then release the managed session. The reference tool opens and closes only its own tab. The managed endpoint is not written to receipts.
- Reference configuration: `{"footprint_ft":[300,300],"zoom":21,"county_directory":"https://gis.macombgov.org/arcgis1/rest/services/FLEX2"}`. `center: [LAT,LON]` overrides original metadata; `address` resolves an unambiguous Maps place and requires the managed browser. With neither, the original's GPS is the default; that is the **camera** location and may require an explicit property center to cover the lot. Use a local county service directory for other counties. `prefer: "google"` or `"county"` overrides the default smallest pixel size when the sharper/clearer paint differs from the nominal sampling. Inspect the result before using a source; cache pixel size is not native imagery resolution.
- The Google adapter verifies the scale bar at each shot, checks Labels and Globe view are off and stitches on a Web Mercator grid. The ArcGIS adapter discovers dated `Aerial_YYYY` / `Aerial_YYYY_Tiled` MapServers and checks decoded tiles. Reference pixels stay in memory; pattern-judge cards are temporary and their Codex sessions use `--ephemeral`.
- Optional `review.frame` binds manual vectors to `source`, `zoom`, `center`, `origin` (east/north ft at the top-left pixel), and `size` (width,height). `review.trace.rows` supplies ordered per-row `id`, `lines_px`, `color`, optional `confidence` and explicit `stall_count`; `trace.elements` contains `type`, `color`, `photo_px` (reference pixels in this object), optional `confidence` and `fill`. `review.roi` is an optional reference-frame polygon. `pattern.json` stores metric vectors and measurements; automated paint streaks alone do not certify hatches, symbols, stop bars or complete inventories.
- `review.ties` takes `stall`, `holdout`, `photo_px` and `satellite_px` (one per endpoint). Fit and held-out stalls are disjoint. `review.matching_seed` is an optional native-photo-to-reference homography for identifying anchors, never a direct-placement authorization. `review.row_anchors` maps row IDs to slot-index maps of V1-native element IDs or exact 2×2 V1 endpoint vectors. `review.preserve_fragments` explicitly retains V1-confirmed standalone marks. If the fit fails the held-out gate, missing boundaries are predicted at the reference's indices only when two or more V1 anchors define the row. Unlocated/clipped slots are logged. `--vision-limit` is a per-judge cap; use 60 for a bounded review. The paired judge's approximate sector pairing is not a metric registration check.
