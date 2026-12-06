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

## Connected parking placement and paint (RE-043)

```bash
python -m pipeline.v3.lines placement-v2 --image photo.jpg --lot lot.png --cars body.png --keep keep.png --color-map colors.png --pattern pattern.json --camera camera.json --slab cleared.png --wipe-layer wipe_rgba.png --vision-limit 150 --out /private/site/placement
```

- Use a common native photo frame. Masks are binary (nonzero = on). The color map may be lower resolution at the same aspect and framing: RE-035 class indices 0–6 or palette colors. Yellow building pixels clip the output; the lot mask clips every stroke, including antialiasing.
- Derived `pattern.json` supplies ordered metric `rows[].lines_ft`, `id`, `start_ft`, `end_ft`, and `elements` (including optional `divider`/`hatch_outline` geometries in `feet`). Set `rows[].pair` for double rows; `_n`/`_s` IDs with a shared stem also pair. An optional `--graph` supplies reviewed zone-to-row associations and outlines; otherwise nearest finite stall row is used.
- `camera.json` requires `photo_to_feet`, `focal_px`, `principal_px`, `pitch_deg`, `roll_deg`, and `height_m`. `--extra-paint aligned.jpg` uses a second exposure only as paint evidence. `--views views.json` optionally provides a mapping of crop names to native `[left,top,right,bottom]` rectangles.
- **Placement (`chat.py`, `fable.py`):** Full-circle and ±8% scale seed Fable's four relief rounds. The highest own-paint line count wins; `camera_candidates.json` also records whole-lot scores. `--alternate-start` adds a second six-vector joint camera seed. `--fit-workers` parallelizes the exact pair fits on Linux. `--placement-only` stops before the connected template.
- **Template and checker (`connected.py`):** Make a shared spine per double row, fit each half's regular stall origins and rail, attach and rank surveyed hatch outlines, clip hatch stripes to their outline and trim conflicts. `rules.json` distinguishes raw, proposed and repaired violations. Green denotes directly supported geometry; blue is carried or clipped; red is withheld. These are confidence labels, not certification. Review unresolved sub-foot paint residuals before using a render.
- **Reviewer (`reviewer.py`):** With `--slab` and positive `--vision-limit`, use Codex ChatGPT login with no API key or image generation. Twelve planted controls precede the native paired checks. Only a class caught in both controls is eligible to suggest an edit; deterministic evidence and a fresh audit must support it. Run up to three rounds, stopping when no correction qualifies. `reviewer.json` includes failed calls and applied/rejected suggestions.
- **Painter (`painter.py`):** Use `--slab` and optional registered four-channel `--wipe-layer`. Preserve keep pixels, draw physically scaled strokes from the shared model and produce fresh/worn JPEGs, a far-row contrast comparison and residual candidates. Requires Shapely 2.1+ in addition to the existing NumPy, SciPy and OpenCV environment. `--resume-placement` accepts the same run's `before/observations.json` with registered inputs for replay.

### Input preparation

Add `--make-inputs`; supply existing reviewed inputs to keep them, or omit supported inputs to build them in `out/inputs/`:

| Input | Producer |
|---|---|
| Camera | `pipeline/v3/lines/camera.py::lock`; omit `--camera` and pass `--original`, `--sensor-width-mm`, and `--stall-step-ft`. It tries native `layout.discover`/`row_tracks`, or accepts `--camera-rows indexed.json` with ordered `indices` and `lines_px` for each row. |
| Lot | `pipeline/v3/outline/lot_outline_lines.py` (RE-035 offline line candidate) when `--lot` is omitted; RE-036's reviewed outline can be passed directly. |
| Color map | RE-035 outline semantic-map stage; this command consumes the saved map. |
| Car/body mask | `pipeline/v3/lane1/models.py` local tiled COCO segmentation; omit `--cars` and pass `--detector-weights /local/yolo11m-seg.pt` (already installed). |
| Keep mask | Existing lane mask/fixture review; supply the native registered union. |
| Overhead pattern | RE-038 `pipeline/v3/lines/pattern.py::analyze` via the upstream overhead reader, which needs an overhead source. Supply only its derived metric JSON here. |

**Still not general:** This command does not generate a semantic color map or run the RE-036 vision judge, decide permanent-object keep masks, or acquire/read overhead imagery. Reviewed vectors, reliable zone associations, EXIF intrinsics/physical stall step, and correct camera row indices are property inputs. Camera lock needs at least two independently indexed paint rows with at least three strokes each; automatic discovery can miss them or mistake gaps. Use reviewed rows or a saved camera lock when that happens. Inspect the generated lot candidate before relying on its boundary. No Fraser paths are embedded in the command.
