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

### Whole-template toolchain

`run_lines` (`all --reference ...`) now uses `templates` instead of the legacy line-by-line `overhead` stage. It tries the configured county directory first and then the managed Google Chrome endpoint if county capture fails. The optional `--clean` is a compatible wipe composite to reuse. `--vision-limit 0` disables landmark ballots and both judges.

- `templates.geometry`: `stall_row` uses `start_ft`, `heading_deg`, `stall_count`, `step_ft`, signed `stall_angle_deg` and `length_ft`; add `opposite` and `divider_ft` for both halves. `striped_zone` uses `outline_ft`, `stripe_angle_deg`, `stripe_spacing_ft` and optional `stripe_phase_ft`. `ada_stall` uses `outline_ft`, typed `aisle` and `symbol_ft` paths. `direction_arrow` uses `start_ft`, `heading_deg`, `length_ft`, `shape` and optional `mirror`. `single_line` uses `endpoints_ft` and a role such as divider or stop bar.
- `landmarks.match` compares labeled photo candidates against temporary overhead crops using ephemeral Codex ChatGPT-login. The output is a region ID, `NONE`, or `UNCERTAIN`, never coordinates. `landmarks.register` fits metric correspondences with a camera prior and enforces disjoint train/hold-out feature groups.
- `template_fit.fit_instance` adjusts one bounded transform per whole marking, not separate lines. Anchor `feature` identifies an independent observation, `path` names a path such as `boundary:3`, and `photo_px` supplies native points. Optional `vertices` assigns points to specific path vertices; without it the points constrain the visible centerline. `holdout: true` observations are scored but not fitted. The local gate requires at least two independent features and no scored feature with median above 2 px; sparse templates instead need two nearby held-out groups and a locally measured median of at most 1 ft. The overall registration target is 0.5 ft.
- A private `template_job` object in the reference JSON can supply center-bound `rows_ft` (IDs, color, count and ordered paired segment vectors) and typed `extras` (`id`, `type`, `color`, `confidence`, `settings`, `observed_overhead` where independently confirmed). It also accepts `anchors` keyed by template ID, `landmarks` records with `group`, `feet`, `photo_px`, `holdout` and optional `template_id`, and camera/locator matrices `camera_ground_to_photo` and `search_ground_to_photo`. Without a job, overhead rows are detector proposals and unmatched markings stay held. Independently verify the row extent/count and non-row geometry; re-observed interior paint does not certify a whole survey.
- The template stage reports all its represented markings in `templates.json`, ballot IDs in `landmark-matches.json`, and fitted and held-out errors in `registration.json`. `templates_on_v1.jpg` uses red for withheld geometry and circles for observations. Rendered paint is clipped to `outline & ~keep`. PSD packaging uses the resulting fill and paint layers and is separate from the reusable runner.

### Capture and legacy `overhead` stage

- Install the optional Playwright Python binding in the project environment (`.venv/bin/python -m pip install playwright`). No browser download is required. Allocate a dedicated PC Chrome with Custodian `create_browser_sessions`, export its returned endpoint as `LINES_CHROME_CDP`, run, then release the managed session. The reference tool opens and closes only its own tab. The managed endpoint is not written to receipts.
- Reference configuration: `{"footprint_ft":[300,300],"zoom":21,"county_directory":"https://gis.macombgov.org/arcgis1/rest/services/FLEX2"}`. `center: [LAT,LON]` overrides original metadata; `address` resolves an unambiguous Maps place and requires the managed browser. With neither, the original's GPS is the default; that is the **camera** location and may require an explicit property center to cover the lot. Use a local county service directory for other counties. `prefer: "google"` or `"county"` overrides the default smallest pixel size when the sharper/clearer paint differs from the nominal sampling. Inspect the result before using a source; cache pixel size is not native imagery resolution.
- The Google adapter verifies the scale bar at each shot, checks Labels and Globe view are off and stitches on a Web Mercator grid. The ArcGIS adapter discovers dated `Aerial_YYYY` / `Aerial_YYYY_Tiled` MapServers and checks decoded tiles. Reference pixels stay in memory; pattern-judge cards are temporary and their Codex sessions use `--ephemeral`.
- Optional `review.frame` binds manual vectors to `source`, `zoom`, `center`, `origin` (east/north ft at the top-left pixel), and `size` (width,height). `review.trace.rows` supplies ordered per-row `id`, `lines_px`, `color`, optional `confidence` and explicit `stall_count`; `trace.elements` contains `type`, `color`, `photo_px` (reference pixels in this object), optional `confidence` and `fill`. `review.roi` is an optional reference-frame polygon. `pattern.json` stores metric vectors and measurements; automated paint streaks alone do not certify hatches, symbols, stop bars or complete inventories.
- `review.ties` takes `stall`, `holdout`, `photo_px` and `satellite_px` (one per endpoint). Fit and held-out stalls are disjoint. `review.matching_seed` is an optional native-photo-to-reference homography for identifying anchors, never a direct-placement authorization. `review.row_anchors` maps row IDs to slot-index maps of V1-native element IDs or exact 2×2 V1 endpoint vectors. `review.preserve_fragments` explicitly retains V1-confirmed standalone marks. If the fit fails the held-out gate, missing boundaries are predicted at the reference's indices only when two or more V1 anchors define the row. Unlocated/clipped slots are logged. `--vision-limit` is a per-judge cap; use 60 for a bounded review. The paired judge's approximate sector pairing is not a metric registration check.
# Photo-first parking layout (RE-040)

`run_lines` selects this path when the private photo recipe contains `camera_lock` and `--reference` is provided. The explicit stage is `photo-first`; `all` also runs the sector judge. On a new site:

```bash
run-capped 6G .venv/bin/python -B -m pipeline.v3.lines all \
  --image /private/site/daylight.png --original /private/site/original.jpg \
  --slab /private/site/cleared.png --clean /private/site/wiped.png \
  --outline /private/site/lot.png --keep /private/site/keep.png \
  --occlusion /private/site/occlusions.png --recipe /private/site/photo-recipe.json \
  --reference /private/site/reference-recipe.json --out /private/site/lines \
  --vision-limit 58 --workers 6
```

- **Camera lock:** `camera_lock` takes `sensor_width_mm`, independent physical `stall_step_ft`, and optional `rows` (`indices`, `lines_px`, `color`). Without these photo line families, the runner proposes them from visible paint. The principal point is fixed at center and focal is fixed by EXIF and calibrated sensor width. XMP supplies an initial orientation and an altitude plausibility check, never geographic row heading. Absolute feet require the physical stall-step prior.
- **Bird’s-eye:** `camera.birdseye` warps inside the outline at 0.2 ft/px. Cars and kept fixtures are unknown in the ridge fit. Use registered, native-size masks. `--clean` consumes the existing wipe; omit it to run the normal wipe stage.
- **Layout graph:** County directory first, managed Google fallback as below. Provide `identity_landmarks` with non-periodic `id`, `overhead_ft`, `photo_px`, and optional `holdout`; at least three non-collinear training landmarks are needed. `trace_rows` are optional overhead survey corridors (`id`, ordered `lines_ft`, `stall_count`, `color`, optional `ends` and `paired_with`). Typed `zones` use the existing template settings and optional `row`/`slot`. Automatic overhead candidates are incomplete, especially for symbols and obscured ends.
- **Lattice fitter:** `lattice.fit` fits repeated photo ridges in a bounded corridor with a site step prior. `lattice.choose_offsets` scores seven integer starts jointly using local end structure, paint, outline/fixture losses, and neighbor phase. `rows.json` records fitted counts, inliers, native leave-one-out residuals, clipped counts and rejected phase checks. A red proposal does not validate identity.
- **Chaining:** `lattice.chain` transfers only an adjacent row offset for a supported chain, checks count/extent, and snaps to local edge evidence. An unsnapped link cannot propagate. Independent extrapolated review hypotheses are labeled separately and never propagate. Check both confidence views before using either finish.
- **Reference retention:** County capture is in memory. Pattern judge cards are temporary; only structured votes and capture metadata are written to the output.

## Placement-only review (RE-041)

```bash
python -m pipeline.v3.lines placement-v2 --image photo.jpg --lot lot.png --cars body.png --keep keep.png --color-map colors.png --pattern pattern.json --camera camera.json --out /private/site/placement
```

- Use one native photo coordinate system. Binary masks (`>127`) are native resolution; the registered color map may be lower-resolution. Color labels are RGB yellow for building/unknown and cyan/blue/green for concrete/street/grass exclusion.
- Supply ordered overhead boundary segments in metric feet (`rows[].lines_ft` and `stall_count`). `--graph layout_graph.json` optionally supplies verified row vectors, double-row links and typed hatch/divider geometry in place of the raw pattern inventory. A complete survey is not inferred from missing vectors.
- The camera JSON requires `photo_to_feet`; `focal_px`, `principal_px`, `pitch_deg`, `roll_deg`, `height_m` and `xmp` enable physical camera starts. `--dusk` accepts an already-aligned native exposure for the pixel-max comparator. `--tree-line` is an optional image-center row for the horizon check.
- Outputs are `placement.json`, `row_ledger.json`, `zone_ledger.json`, `experiments.json`, and review JPEGs. Green rows have at least three own paint ridges; blue is carried evidence; light blue marks unextrapolated ends when the held-out-end test supports the guard. Red geometry is withheld from line drawing. The original camera file is not altered.
