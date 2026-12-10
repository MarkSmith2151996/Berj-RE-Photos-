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

**Automatic overhead (RE-044):** Use `placement-v2 --overhead reference.json` instead of `--pattern`. The recipe uses the center/footprint and county URL described above. An optional `photo_to_overhead_ft` is a registered 3×3 mapping from photo pixels to east/north feet relative to the capture center; otherwise the camera and GPS supply the lot-mask prior. Optional capture-bound `review.trace` still works. `--resume` reuses completed vectors and saved placement in the same output directory. `--overhead-vision-limit` enables ephemeral naming (default 0; combined vision cap 80). `pattern.json` includes line evidence, uncertain ends, controls, and withheld proposals. Rendering preserves per-slot templates and uses clipped `paint_px` runs. Fraser coverage and mid-row controls did not meet the hands-off gate.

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

### Coordinate-card tracing (RE-047, experimental)

```bash
LINES_CHROME_CDP="$MANAGED_CDP" PYTHONPATH=. run-capped 6G .venv/bin/python -m pipeline.v3.lines trace \
  --photo /private/site/v1.jpg --lot /private/site/lot.png --cars /private/site/cars.png \
  --keep /private/site/keep.png --color-map /private/site/colors.png --camera /private/site/camera.json \
  --slab /private/site/slab.png --center LAT LON --county-directory https://example.org/arcgis/rest/services \
  --out /private/site/trace --vision-limit 160
```

The managed browser must be allocated and released by the caller. The route captures bounded subreferences, makes temporary coordinate cards, traces and reviews with ephemeral Codex vision, and saves only vectors, numeric evidence, and blank-background art. Associated hatch areas use a shared grid. Inventory, controls and geometry checks must clear the explicit placement gate; otherwise the command returns without painting. A passing run launches the existing placement engine in a detached, logged child using `--sampled-colors`, which uses eligible V1 source samples or withholds a color with no matching evidence. `--resume` uses the saved vision reservation count and matching capture frame; placement reuses a saved observation checkpoint when present. This route is still under Fraser validation; consult the RE-047 report before relying on it.

### GPT source-anchored trace (RE-050, incomplete)

`python -m pipeline.v3.lines gpt-trace --overhead /tmp/site/metadata.json --out /private/site/gpt-trace --session-budget 4` starts a detached trace job and writes `progress.json` and `job.log`. The metadata supplies a `to_feet` matrix and refers to ephemeral `overhead.png` and matching native-frame `lot-mask.png` next to it (or explicit `image` and `lot_mask` paths). The output must be outside the repository. Up to four separate sessions perform trace, review, fix and changed-feature review; their source workspace is temporary. The command never paints.

Alternatively use `--capture LAT,LON,LOT.PNG --camera camera.json` with a broker-provided `LINES_CHROME_CDP`. The caller releases that browser after capture. `--resume` with the same output, source, transform and tile inventory reuses validated stages; its budget is cumulative, including interrupted and failed calls. With `--capture`, a resume requires a byte-identical recapture; use `--overhead` for a stable resumable capture.

This path is still under validation. The geometry contract is provisional, and Appendix H source checks and tile coverage are reported without substituting for unmeasured G01–G22 checks. A completed sequence writes a hold ledger. Placement's projected-polygon painter is separate from the trace; there is no automatic promotion of candidate vectors to its input.

### External aerial layout → registered photo → paint (RE-051)

```bash
python -m pipeline.v3.lines import-gpt-export /tmp/expanded-export --out job/import
python -m pipeline.v3.lines register-aerial --aerial /tmp/expanded-export/source.png \
  --landmarks job/import/landmarks.json --matches matches.json --photo original.jpg \
  --lot lot.png --cars cars.png --keep keep.png --daylight v1.jpg --out job/registration
python -m pipeline.v3.lines paint-layout --layout job/import/layout.json \
  --registration job/registration/registration.json --base clear.png --original original.jpg \
  --lot lot.png --keep keep.png --cars cars.png --daylight v1.jpg \
  --wipe-layer wipe.png --look fresh --out job/paint
```

- **Import:** reads the exact export's `geometry.json` and `landmarks.json` without executing the historical renderer. It preserves row ordering, feature inference metadata and IDs, rebuilds the v2.2 shared hatches once, and records excluded areas, outlines, symbols and superseded strokes. `source_vectors.png` contains no aerial pixels. Keep the source and its preview rasters in temporary storage only.
- **Register:** `--matches` accepts `{"matches":[{"id":"export_landmark_id","photo_xy":[100,200],"confidence":"high","reason":"same curb tip"}]}`. Use native coordinates picked from both views; four non-collinear ground pairs are the bare minimum and eight or more are preferable. An optional `holdout: true` sets an independent check; otherwise two ground pairs are reserved if possible. Roofs are reported but never fitted. `--layout` overrides the layout next to the landmarks file. `--ransac-px` and `--ridge-radius` are native-photo tolerances. Inspect the private alignment JPEG, held-out errors, and row-level ridge distances; a low distance on selected visible ridges does not validate each line or inferred row. The optional radial term applies after the homography; the reported inverse matrix only undoes the homography.
- **Paint:** all inputs share one native photo frame; lot and keep must be binary reviewed masks. `--wipe-layer`, `--daylight`, `--cars` and `--drop` are optional. `--drop` takes a JSON object mapping reviewed IDs to reasons. Color evidence is sampled from visible registered paint; an absent class sample gets a documented fallback. Run again with `--look worn`. Each run emits native PNG/JPG, a 2048 px JPEG, paint RGBA and coverage mask, a lossless three-layer PSD, and feature/row ledgers. Exact edit containment applies to PNG and the layer stack; JPEG compression may change decoded pixels outside the mask.
- **Fraser:** the archive's RGB hash and both replay rasters matched exactly. The cleared plate, lot and keep masks, and extracted prior wipe layer were native-frame compatible. See private `RE-051/` for the alignment, reviewed omissions, and the run's measured limits. A flat mapping cannot repair a wrong feature or inconsistent linework in the aerial trace.

For an audited marketing draft, add `--physical` at import and `--audited` at paint. `--stripe-inches` and `--stall-pitch-ft` set the nominal width calibration when the export has no metric scale. The import preserves explicit evidence tiers and skips unsupported geometry; finite historical traces without a higher tier remain provisional. The optional `--row-observations` JSON maps row IDs to matched ground points (`id`, `aerial_xy`, `photo_xy`, `pitch_px`, `elevation_plane`, and held-out `role` of `start` or `end`). The CLI only accepts a common bounded offset that improves both held-out ends. `--drone-observations` uses `photo_size`, `photo_sha256`, and `observations` with `id`, `class`, `color`, `evidence_tier`, `path`, `width_px`, `basis`, and optional `row_id` or `replaces`; it is for finite observed paint, not individual warps of a connected row. Audited paint screens the full lot and repairs source-supported candidates. Supply a reviewed native `--condition-mask` for preserved cracks and fixtures; the residue screen is not a clean certificate. Set `--opacity` and `--wear` independently in [0,1]. Audit outputs start `review_pending` and are internal drafts until independently reviewed.

## Self-checking overlay loop (RE-054)

```bash
run-capped 6G .venv/bin/python -m pipeline.v3.lines loop \
  --photo /private/site/original.jpg --out /private/site/loop
```

One command per photo: it captures the property from overhead, traces it, places the rows, judges every region and fixes until the judge passes it or five rounds are used. It writes overlays only and never paints. `--out` must be outside the repository.

| Option | Use |
|---|---|
| `--daylight` | Same-frame working image to detect paint on, draw on and judge (default: the photo itself). |
| `--lot`, `--cars` | Reviewed lot and vehicle/fixture masks. Omitted: `loop/inputs.py` builds unreviewed candidates (grey-pavement colour guess; local YOLO weights in `.deps/`). The colour guess also takes streets, walls and sky for pavement, so after the trace it is replaced by the lot outline the trace session draws on the photo (`inputs/lot.png`; the guess is kept as `inputs/lot_colour_only.png`). Still unreviewed: supply `--lot` when a reviewed mask exists. |
| `--trace` | Reuse a saved `trace.json` instead of capturing and tracing again. With `--vision-limit 0` as well, no overhead is captured at all: placing and drawing need only the trace. |
| `--overhead` | Temp folder holding `overhead.png` + `overhead.json` to reuse. Never inside the repo; delete it after the run. |
| `--rounds` (5), `--vision-limit` (200), `--workers` (4) | Judge-fix rounds, judge call cap (0 = place and render only), parallel judge calls. |
| `--min-line-share` (0.5) | Numeric gate: share of measurable drawn lines that sit on detected paint. |
| `--center LAT LON` | Camera position for a photo with no GPS in its metadata. |
| `--regions` | Comma-separated region names (`R10,R11`) to judge and fix; the others are placed and drawn but not judged. |
| `--county-directory` | ArcGIS service directory with dated `Aerial_YYYY` layers (default Macomb). Set `LINES_CHROME_CDP` to a Custodian-managed Chrome (`create_browser_sessions`, Windows, headed; release it after the capture) for the Google backup, which is what any property outside the county's coverage needs. |

Stages (`pipeline/v3/lines/loop/`):

- **`site.py`**: camera prior from the photo's own EXIF/XMP (35 mm-equivalent focal, gimbal pitch/roll/yaw, relative altitude, GPS). Paint evidence is a top-hat per colour channel cut at a robust z-score of that photo's own pavement; the stroke scale follows the image width, and a channel's spread is never taken below one grey level (on dark, clean asphalt a colour channel can be zero almost everywhere). A recorded pitch of 0 is a level camera, not a missing value.
- **`aerial.py`**: county aerial first, managed-Chrome Google satellite as backup, as a square around the camera GPS sized by the far lot edge and limited to the distance at which a stall is still about a dozen pixels tall in the photo. The county answer is checked first (a 60 ft probe): a service asked about a place outside its coverage still answers, with a coarse and mostly empty tile, and that is refused (coarser than 0.6 ft per pixel, or more than 20% empty). The recorded compass heading is not trusted. Pixels live only in a temp folder.
- **`trace.py`**: one Codex (ChatGPT-login) session with Python and image viewing reads the overhead through coordinate cards and writes typed rows (kind, divider, every stall line), typed zones (band, end triangle, small V, access aisle, curb zone, island, crosswalk, stop bar, arrow, ADA symbol, unrecognised) at least eight ground points it can see in both the overhead and the photo, and the outline of the lot's pavement on the photo (`lot_photo`). The session's sandbox can write only inside the run's temp folder (the system temp folders are read-only to it), so the crops it makes are deleted with the run. Only vectors are kept (`trace.json`).
- **`rules.py`**: fits each row as a regular lattice (pitch, one stall slope per half so 90° and herringbone rows are the same rule, depth per half, first/last line per half). The spacing comes from the larger family of lines on one side of the divider, so a single row whose end lines overshoot the divider is still one row. A row whose traced lines sit more than 0.5 ft (rms) off an even lattice (access aisles, wide accessible stalls, a restriped end) keeps its traced spacing: the lines stay in traced order and each carries its offset from the lattice (`du`); two lines closer than 0.4 of a stall are not a row, and nothing is drawn. Wedges are rebuilt, not copied: every traced corner is tied to a row node (a stall-line end or divider crossing) or to the divider/rail, so the divider end, stall-line end and wedge corner are one shared point that moves with the row. An access aisle is a slot between two stall-line directions of its row, as deep as the row; an edge within a foot of a stall line is that stall line. The slot is used when it covers the traced outline (IoU 0.7 or more); a tapered or odd blue zone keeps its traced corners tied to the row instead. A raised island (a curb or planting) is a landmark, not paint: it is listed under `undrawn` and never drawn. A curb zone (a striped zone along a curb) is straight edges and arcs: a sharp turn or a corner on the row is a corner, a run between corners that barely turns is one straight edge, a run that keeps turning one way is a circular arc through both corners, and a run that wiggles is left as traced. Stripes are one angle and one spacing clipped to the outline. A row-end wedge that cannot be tied to its row, and anything typed `unrecognised`, is listed in `loop.json` under `undrawn` and left blank.
- **`place.py`**: seeds a ground similarity from the tracer's match points for both orientations (mirrored and not), refines pitch, roll, focal and the similarity on visible paint, and keeps the orientation with more of the layout on paint. The metadata camera is only a prior: the plane-to-photo map is then re-solved freely from the matched ground points (points off the pavement plane are set aside) and from drawn lines paired with painted lines in rows that already sit on their paint. Each step is kept only if more of the whole layout lands on paint. Each row then moves as one rigid group (rotation, scale within 10% of the photo-wide fit, shift) with starts at 0, ±½ and ±1 stall and at the row's own anchors; a refine that pushes one of the row's anchors more than 8 px further from its photo position is rejected.
- **`judge.py`**: per region (a row plus its wedges and nearby marks) a blind GPT judge sees the untouched photo crop, the overlay crop and the overhead warped into the photo view, answers four checks and pass/fail, and names each failure in photo pixels. Cards with overhead pixels stay in the temp folder; `regions/` keeps photo and overlay panels only.
- **`run.py`**: planted wrong regions (half-stall shift, missing wedge edge, swapped wedge type) are mixed into every round; a round where one is passed does not count. A pass also needs the numeric checks (line share on paint, no loose wedge corners, no zone overlaps). When the judge passes a region in which fewer than three lines are visible enough to measure, the region is recorded as `unmeasured` and is not counted as a pass. When the judge passes a region, the three errors are planted on that same region and judged blind too; the pass stands only if all of them fail (`same_region_controls` in `loop.json`), otherwise the region is `unconfirmed` and goes round again. A run that is stopped from outside (SIGTERM) still deletes its overhead. The fixer only makes structural moves: shift or rotate a whole row, trim or extend a row end, slide a wedge along its row, change a wedge's type. Before the first round the photo sets what the overhead is too coarse for: each row's stall slope (by at most about 7 degrees, because the overhead sees the stall angle directly; a best slope at that limit is reported as `slope_at_limit` and means the ground-to-photo map is off around that row) and the depth of each half it has (the row stays one lattice); each wedge corner, which moves to the painted corner near it when the edges that meet there (wedge edges, the stall line, the divider) are clearly on paint at the new spot and were not before (a shared corner is a row node, so the stall-line end and divider end move with it; no clear paint, no move; redone after every fixer move); and each wedge's stripe angle, spacing and phase (kept only when at least 35% of the stripes land on paint). A region the fixer cannot improve is not judged again.

Outputs in `--out`: `overlay.jpg` (full resolution, clipped to the lot mask; every region, failed ones included, for review), `overlay_passed.jpg` (only the regions that passed; everything else is left blank, because a blank patch beats a wrong line), `overlay_2048.jpg`, `layout_vectors.png` (blank background, no overhead pixels), `regions/<region>-round<n>.jpg`, `trace.json`, `loop.json` (verdicts, rounds, planted controls, placement report, undrawn list), `loop.log`.

Tests (synthetic lots, no client data): `python -m pytest pipeline/v3/lines/loop/` from the repository root (17 tests).

Since RE-057 the loop also writes its drawn lines as `lines.png` (transparent layer in the photo frame) and `marks.json` (every line, zone, arrow and symbol in photo pixels with type, colour, evidence and a visible flag), and every piece of a zone is striped, not only the largest. `--replay old/loop.json` re-applies an earlier run's recorded fixer moves and redraws that run exactly (with the old one-piece stripe rule), without the judge.

Regression against a reference geometry export of the same property (for Fraser, ChatGPT's `parking_v22` export; a test expectation, never an input):

```bash
.venv/bin/python -m pipeline.v3.lines.loop.regress --reference /private/export.zip --trace /private/site/loop/trace.json --out /private/site/regress.json
```

It places the reference on the trace by itself (scale from stall spacing, rotation from stall direction, translation by voting, both mirror states; divider ends and striped areas settle which stall the lines belong to, because evenly spaced lines match just as well one stall along) and reports how many reference stall lines have a traced line within 3 ft, how many dividers and divider ends agree, how many reference areas overlap a traced zone and agree on its type, and how many traced lines the reference does not have. Vectors only.

**Tested on two photos (2026-12-08): Fraser (dev) and Baldwin Commons, Detroit (held-out, run with only `--photo` and `--out`).** On the final code 1 of 15 Fraser regions passes (R10, which passed in 6 of 8 runs) and 2 of 5 held-out regions pass (R4 in 3 of 3 runs, R5 in 2 of 3). Treat `overlay.jpg` as a draft; only `overlay_passed.jpg` is limited to regions that passed.

**Not general yet:** the default county directory is Macomb's; elsewhere the Chrome backup or `--county-directory` is needed. The lot outline from the trace session is unreviewed and has only been seen working on the held-out photo; the colour-only guess it replaces put lines on roofs in a Fraser run. Camera metadata is read from DJI XMP tags (gimbal pitch/roll, relative altitude) plus EXIF GPS and 35 mm focal length. Without GPS the run stops unless `--center` is given. Missing pitch, height or focal length fall back to generic values (logged as `missing`), and the plane map from the tracer's matched points has to carry the fit; that path is untested. The plane map is kept only if more lines land on paint, which on sparse or faded paint can reject a map that fits the matched points well (held-out photo: 1.6 px fit rejected). Seeding without tracer matches (paint correlation) is a weak fallback. The fixer cannot reshape a single wedge edge or a single line end, and corner snapping moves corners but cannot repair a wrongly shaped wedge. Access aisles and curb zones get their shape from a rule but are not fitted to the photo. Painted T caps at stall-line ends are not traced or drawn. Fixtures standing on the lot (a donation box, a sign post) are not in the automatic vehicle mask, so lines are drawn across them. Where a row reports `slope_at_limit` (three Fraser rows, two held-out rows) the ground-to-photo map is off around it. A judge pass is judged once and is not repeatable at the margin.

## Lines onto the clean slab, checked sector by sector (RE-057)

```bash
PYTHONPATH=. run-capped 6G .venv/bin/python -m pipeline.v3.lines finish \
  --photo /private/site/original.jpg --daylight /private/site/daylight.png \
  --slab /private/site/slab.png --lot /private/site/lot.png --keep /private/site/keep.png \
  --cars /private/site/objects.png --trace /private/site/loop/trace.json --out /private/site/finish
```

One command per photo, from the placed overhead trace to real paint on the clean slab. It measures every line and zone on the photo, has an independent reviewer check the result sector by sector and fixes what it reports, then paints a fresh and a slightly worn version. `--out` must be outside the repository. A stopped run picks up at the stage it was in (`--fresh` starts over).

| Option | Use |
|---|---|
| `--slab` | The clean slab: same frame as the photo, vehicles and old paint removed. Required. |
| `--daylight` | Same-frame image to measure paint on (default: the photo). |
| `--lot`, `--keep`, `--cars` | Lot mask; mask of what stays on top of any line (corrals, poles, sign bases, buildings, wires); mask of what hides the ground (vehicles, people). `--lot` and `--cars` are built automatically when omitted, as in `loop`. |
| `--trace` | Reuse a saved overhead trace (`trace.json` from `loop`). Omitted: the overhead is captured and traced as `loop` does. |
| `--before` | `marks.json` of an earlier line layer for the before pictures (`loop` writes one; `loop --replay old/loop.json` redraws an old run exactly). Default: this run's placement before measuring. |
| `--calls` (110) | Reviewer call budget for this photo, line review and paint review together. `0` runs everything without the reviewer (numeric checks and their own fixes only). |
| `--reopen` | On a finished run: review the named sectors again (`A4,B2`, or `failed`) with the calls a larger `--calls` leaves. The other sectors keep their result; the paint review is not asked again. |
| `--rounds` (8), `--workers` (4), `--effort` (medium) | Review rounds per sector at most, parallel reviewer calls, reviewer reasoning effort. |
| `--pads` | Optional mask of concrete pads: paint over them is lifted a little more than the slab's own brightness already does. |
| `--overhead`, `--no-aerial-cards`, `--center`, `--county-directory` | As in `loop`. The overhead is only shown to the reviewer; it is deleted with the temp folder. |

Stages (`pipeline/v3/lines/finish/`):

- **`marks.py`**: every drawn thing as one record in photo pixels: a line with its own two ends, a zone with its outline and one or more striped pieces, an arrow or symbol. Each carries type (`stall`, `angled_stall`, `parallel_tick`, `divider`, zone types), colour, evidence (`photo`, `neighbours`, `aerial`, `photo_only`) and whether the photo sees it. `loop` writes the same layer (`lines.png`, `marks.json`) since this task.
- **`visibility.py`**: per-pixel map, clear / partly blocked / blocked: vehicles and people with a margin, their shadows, solid kept objects, the lot edge. Anything thinner than a stripe gap (overhead wires) only marks its own pixels as partly blocked.
- **`evidence.py`**: `measure()` looks for one painted line beside an expected segment: brightness, yellowness and blueness are added up along the line's length (a filter that responds to "lighter than both sides", so kerbs and shadow edges do not count), over sideways offsets and small tilts. A line counts only if it also stands out from the ground right beside it. Ends are read where the paint starts and stops; an end that runs into unseen ground is reported hidden, one still painted at the edge of the search is followed further.
- **`finder.py`**: rows. The row pattern is only a search guide. Each line gets its own position, angle, ends and colour from the photo; a hidden line takes its place from the row's measured offset and its length from the overhead, or from its neighbours' visible length when the row is short or faded; a line in clear view with no paint is dropped.
- **`scene.py`**: the photo's working set (masks, visibility, evidence, marks) and the rules that hold for every mark: nothing leaves the lot (a building or island standing inside the lot counts as outside), a line stops at a solid kept object, line ends go out to the tip of their own paint, a zone, arrow or symbol takes the white or yellow its own paint shows, and a hidden line takes its row's measured colour.
- **`zones.py`**: wedges and striped zones follow their row's measured line ends, slide each edge onto its own painted edge, grow over paint of their colour that runs on past the traced outline (clean outline, capped, never over another mark's paint), and get stripe angle, spacing and position read from the photo in the zone's ground frame. A zone that the divider splits, or whose outline crosses itself, is striped piece by piece. Arrows and symbols move onto their own filled paint.
- **`fixes.py`**: the fine fixes (move one line end, run a line out to its paint, nudge or add or remove one line, move one zone corner or edge, refit or restripe one zone, nudge a row) and the fixer that turns one reviewer finding into one of them. In clear view a change is kept only when the photo's paint agrees with it. A missing line the reviewer points at is looked for along the row first and then at every other angle, so the bar across a stall end (a T or L end, type `cap`) and the edge of an outlined area (type `edge`) are added at their own angle and length. T and L ends are not looked for without a reviewer pointing at them.
- **`review.py`**: sectors (tiles over the lot; a crowded tile is split in four), reviewer cards (photo, photo with lines, slab with lines, overhead warped to the view when captured), the reviewer prompt, the numeric checks (lines on paint, ends at paint ends, nothing outside the lot or under kept objects, no stall line through a zone, every wedge joined to its row) and no added line repeating a line already there, with the fixes they can make alone, planted mistakes in every round, and the pass rule: numeric checks pass and two of three reviewer calls on the same drawing say right. A sector that does not pass keeps its best version (numeric checks first, then the reviewer's findings weighted: a missing or extra mark counts more than a wrong shape, and that more than a length a little off), its last card and the reviewer's reasons.
- **`paint.py`**: each mark at its own ground width and colour through the existing painter (`aerial_paint.sample_colors`, `paint_layer`, `composite`), fresh and worn; nothing outside the lot or on a kept object. One realism call per sector; width, tone, edge softness and paint on objects are corrected once from what it flags.

Outputs in `--out`: `before/` (the layer before measuring, on the slab and on the photo), `visibility.png` (0 blocked, 127 partly, 254 clear) with a preview, `measured/` and `final/` (`*_lines.png` transparent layer, `*_marks.json`, on slab, on photo), `sectors/<id>_{before,measured,r<n>,after,painted}.jpg`, `review.json`, `condition.md` (where the slab's pavement does not match the photo, as the reviewer noted it), `painted_fresh.png`, `painted_worn.png`, `paint.json`, `summary.json`, `progress.json`, `finish.log`.

Tests (synthetic, no client data): `python -m pytest pipeline/v3/lines/finish/` from the repository root (13 tests).

## Natural paint from points on the real paint (RE-058)

`python -m pipeline.v3.lines.natural <command>` puts the overlay's markings on a clean slab so that they look painted on and match the lot. Rows come from the RE-054 overlay and move only as a whole. Wedges, curb zones and handicap groups are rebuilt from GPT points snapped to the real paint. Line ends, arrows and stripe spacing are measured on the photo. An independent reviewer kit checks the result. Every rule is general; nothing in the code names a Fraser zone or row.

```bash
N="env PYTHONPATH=. run-capped 8G .venv/bin/python -m pipeline.v3.lines.natural"
# 1. top-down drone view of the lot (photo on the ground plane) and its paint detector
$N topdown --photo original.jpg --camera loop.json --lot lot.png --map map.png --out td
# 2. standing objects (poles, bases, sign posts, corrals) as a layer; paint stops 3 in short of bases
$N objects --slab slab.png --original original.jpg --lot lot.png --camera loop.json --map map.png --out objects
# 3. hidden bases and seams on the slab: copy a visible base, check the pole is on its row's divider -> slab_v2.png
$N slabfix --slab slab.png --objects objects/objects.json --map map.png --camera loop.json --marks marks_re054.json \
  --cleared cleared_layer.png --lot lot.png --objects-alpha objects/objects_alpha.png --out slabfix
# 4. wedges, curb zones, handicap groups from points (GPT via the ChatGPT login; answers cached)
$N zones --td td --trace trace.json --marks marks_re054.json --out zones --stage all --map map.png
#    reviewer-guided re-pick of named groups on the photo, then refit
$N zones ... --stage repick --repick "Z22,Z23;Z26,Z27,Z28" --repick-ada "Z26" --verdicts round1/verdicts.json
$N zones ... --stage fit --map map.png
# 5. line lengths measured to the visible paint end (blocked lines from agreeing neighbours)
$N lengths --td td --marks zones/marks.json --out marks_len.json --report lengths.json
# 6. measured handicap groups, then arrows and ticks onto their own paint
$N ada --measured --marks marks_len.json --photo original.jpg --camera loop.json --map map.png --groups-from zones/ada_jobs.json --lot lot.png --out ada
$N arrows --marks ada/marks.json --photo original.jpg --camera loop.json --map map.png --lot lot.png --out marks.json --report arrows.json
# 7. render: slab -> paint -> standing objects -> wires
$N render --marks marks.json --slab slabfix/slab_v2.png --camera loop.json --lot lot.png --objects slabfix/objects_alpha_v2.png --wires map.png --paint-pavement td/det_photo.png --map map.png --out final --name final
# 8. review kit: planted mistakes, three crops per region, scoring, diagnostic overlay, before/after crops
$N review plant --marks marks.json --camera loop.json --lot lot.png --seed 23 --n 6 --out round
$N review crops --result final/final.png --original original.jpg --td td --camera loop.json --lot lot.png --out round/crops --planted round/planted.png --plants round/plants.json
$N review score --round round --verdicts round/verdicts.json      # caught: a finding of the right type within 80 px of the planted line
$N review diag --result final/final.png --marks marks.json --camera loop.json --open open_items.json --out diagnostic.jpg
$N review keycrops --spots spots.json --original original.jpg --before before.png --result final/final.png --out keycrops
```

Modules (`pipeline/v3/lines/natural/`):

- **`ground.py`**: `Ground` (ground feet to photo pixels and back, pixels per foot) and `Frame` (a top-down grid oriented like the photo, never mirrored).
- **`topdown.py`**: the photo warped onto the ground (`td.png`, boosted copy, lot, blocked = map classes vehicle, shadow, temporary, fixture, wire), with a ridge paint detector per tile (`det.png`, `det_photo.png`).
- **`sheet.py`, `paint.py`, `render.py`**: marks drawn on a 0.05 ft/px ground sheet (4 in lines, fixed yellow and blue palette), worn by the slab's own texture and warped into the photo with mip blending. The stack is slab, paint, standing objects, wires. `paint_pavement` lets visible drone paint that runs past the lot outline count as pavement; fixtures and wires are refused. Writes the render, a 2048 px preview and one PNG per layer.
- **`standing.py`** (`objects`): standing-object alpha from the slab map, with a gap kept clear around bases.
- **`slabfix.py`**: hidden or cut lamp bases replaced by a copy of a visible base once the pole is confirmed on its row's divider; seam check; grain back on smooth invented tiles (`retexture`, `retexture_around`).
- **`zones.py`**: GPT point picks on top-down or photo crops, snapped to paint. A refit that turns an edge by more than 8° is refused, and the picked outline is kept when snapping would fold the shape. Three or more picked stripes set the stripe grid on their own (1.8 to 7 ft). Aisles with no measurable stripes take the lot's measured aisle hatch, marked as neighbour fill. Dividers stop at zone edges.
- **`lengths.py`**: each stall line walked on the top-down view to its visible paint end. A line is shortened only when the drone view and the photo detector both see bare pavement after it, and extended up to 4 ft where paint runs on. A blocked line takes its neighbours' length when they agree. A line is dropped only when neither view sees paint in clear view.
- **`ada.py`**: measured handicap groups (blue slots, symbols, head-of-row extensions).
- **`arrows.py`**: arrow and tick fills moved onto their own paint (a good spot close by wins); fills that land on a roof or facade are dropped and listed.
- **`review.py`**: regions, three crops each (boosted original with coordinate ticks, top-down view, result), six kinds of planted mistake kept out of their original's batch, type-aware scoring, the diagnostic overlay (solid = drawn from visible paint, dashed = aerial or neighbour fill, dotted = layout, red ring = open reviewer item) and before/after crops.

Tests (synthetic, no client data): `python -m pytest pipeline/v3/lines/natural/test_natural.py`.

## v22 method aerial tracer and its separate grader (RE-060)

ChatGPT's Fraser v22 tracing method as one command that runs cold on any photo. It captures the
overhead with `loop/aerial.capture` (county first, managed-Chrome Google backup; pixels stay in a
temp folder), then runs Codex agent sessions (ChatGPT login, Python + image viewing) in the v22
order. First a whole-lot inventory. Then coordinate-ticked 2-4x cards of every row, both row ends,
building sides, zones and handicap groups, listed in `plan.json` and checked for coverage. Faint
paint is read from colour-boosted views. The model reads endpoints and vertices; code draws,
measures stripe grids and runs the handicap subroutine. After that come up to five
inspect -> render -> compare -> correct rounds, and the round with the fewest check findings
(then the best paint score) is kept.

```bash
PYTHONPATH=. python -m pipeline.v3.lines.v22method --photo /private/site/photo.jpg --out /private/site/v22m \
  [--lot lot.png] [--cars cars.png] [--overhead /tmp/over] [--work /tmp/work] [--rounds 5] \
  [--feedback-cmd "CMD {trace}"]          # optional scorer; only the numbers in its JSON reach the next round
  [--review-pictures /private/review/dir] # pictures over the overhead (aerial pixels) go only here
  [--handicap-google]                     # also rate Google satellite for the hatch (needs LINES_CHROME_CDP)
# then place it on the drone photo (overlay only):
PYTHONPATH=. python -m pipeline.v3.lines loop --photo photo.jpg --trace /private/site/v22m/trace.json \
  --vision-limit 0 --out /private/site/v22m-loop [--daylight ...] [--lot ...]
# grader (the only code that reads a reference trace such as v22):
PYTHONPATH=. python -m pipeline.v3.lines.v22method.grade --help
```

Outputs in `--out`: `trace.json` (the `lines loop --trace` schema), `trace_v22method.json` (the same
plus `groups`: each handicap group's parts (aisle and triangle parts carry `zone_id`, the id of the
zone exported for them, so a reader scores them once, through the group), its one shared grid `{angle_deg, pitch_px, phase_px}`,
clipped stripes and the structure hypotheses it compared), `rounds.json`, `evaluation_best.json`,
`inventory.json`, `handicap_inputs.json`, and `topdown/` vector pictures (full lot and one crop per
handicap group, on a dark ground: no aerial pixels in `--out`). The same pictures over the overhead
go only to `--review-pictures` when given. `--out`, `--overhead`, `--work` and `--review-pictures`
must be outside the repository.

Modules (`pipeline/v3/lines/v22method/`):

- **`views.py`**: the method's colour boosts: blue excess `B-(R+G)/2`, saturation x2.6 then contrast
  x1.35, and a local B-R Gaussian residual (sigma in ground feet). Also thin-mark paint masks for
  scoring. Every size is in feet and converted with the overhead's own ft/px.
- **`geom.py`**: row frames (stall lines vertical, built from the row's own stall lines), the periodic
  complex stripe-grid fit (mean-removed weights, coarse-to-fine angle/pitch, optional excluded
  direction), phase-locked support of a fixed grid, and stripe clipping.
- **`handicap.py`**: the handicap subroutine, ported in RE-060 amendment 2 from the v2.2 spec
  (s13-17, s29, Appendix A) and its accessible-geometry scripts, as general code. It builds the row
  frame, then finds the blue band from robust per-station profiles (median per station, sample
  counts kept). It measures each half of the band, either side of the row spine, separately, with
  half-level rise/fall edges. Cell edges come from thin-mark profiles. It compares the model's read
  with one-label swaps, the read without its triangle (only when an aisle remains), a data-only
  partition and a 'data by half' partition (when the two halves' bands differ by more than 1 ft),
  all scored on one common domain. A structure with no striped part is never chosen (s29.2). Another
  structure replaces the read only when four things hold. It wins by a margin over the whole group
  and on both sets of held-out strips. Its grid passed the hatch checks. It does not unstripe
  sizeable area the read's grid finds striped. And it does not stripe sizeable area its own grid
  leaves unsupported. Otherwise the read stands and a flag says why. It fits ONE grid per group over exposed paint (hatchfit), never within 20 deg of
  the stall-line direction, leaving out a stroke margin along every part edge. Stripes are clipped
  across the full painted width (s17.7.3) to the striped parts minus the stall, and recorded with
  index k and exposed/hidden parts (`stripe_records`). A group may carry the model's read of ONE
  stripe (`"stripe": {"on": [[x,y],[x,y]], "next": [x,y]}`, read off `topdown` drone cards); the fit
  then searches +-10 deg around it. The read gives the grid when no measured repeat passes the
  checks; `grid.source` says which. Every evidence source x channel ('br' = signed B-R residual
  with station medians removed and bright neutral pixels dropped; 'thin' = thin-mark weight) is
  rated by the same checks. The strongest is kept (passing first, then held-out stripe/gap
  contrast) and recorded in `evidence` (chosen source, channel, the whole table). Writes a
  row-frame diagnostic picture.
- **`hatchfit.py`**: the spec's Appendix A periodic fit. It is a least-squares fit
  `z ~ a cos u + b sin u + c_part`: one phase shared by all parts, each part with its own mean level.
  It searches an R2 surface over angle x pitch, refines the distinct optima, and keeps the
  fundamental when a doubled pitch keeps real energy (narrow stripes have harmonics). Held-out
  patches are alternate strips two pitches wide along the row: cross-predicted R2, phase agreement,
  and stripe/gap contrast at the centres the other set predicts. It also checks half/double aliases
  and Appendix A support (stripe centres against mid-gaps), and measures the background repeat
  (strength = R2 / best R2 45-135 deg away). `rating()` = the method's checks: at least 2 repeats,
  centres and held-out centres on paint, held-out phase within 0.25 pitch, held-out R2 > 0,
  strength >= 1.5.
- **`sources.py`**: hatch evidence on the overhead grid. The overhead itself; the drone photo through
  `photoview` (used when the photo is at least as fine as the overhead there); and, with
  `--handicap-google`, Google satellite around each group. The parent process captures Google after
  each agent session (the session sandbox has no network) through the managed Chrome at
  `LINES_CHROME_CDP`, into the temp session folder. Captures are georeferenced, then shifted onto the
  overhead by normalised cross-correlation of thin marks (applied only when the peak is clear of the
  next one). The parent then reruns the handicap step for every group.
- **`checks.py`**: the six built-in checks that stand in for Berj's corrections (no supported
  striped zone erased; one grid per group, and no other striped zone on a group's paint; stalls
  unstriped and not overlapped by striped parts; stripes across the aisle; wedge corners on paint;
  nothing crossing a stall opening, roof or building) and the paint self-score. Stall openings come
  from consecutive full-length stall lines that span the same depth (short stubs do not bound a
  stall).
- **`photoview.py`**: the drone photo on the overhead grid. It fits a ground-plane homography from
  the session's own photo matches (RANSAC, 8 or more) and resamples a photo patch onto overhead
  pixels for the `topdown` cards. Standing objects lean away from the drone; ground paint lines up
  to a foot or two.
- **`tools.py`**: the session's tool belt (`crop`, `overlay`, `rowframe`, `photo`, `topdown`, `plan`,
  `fitgrid`, `handicap`, `check`, `snapshot`), run inside the session folder through a shim.
- **`session.py`**: prompts (`METHOD.txt`), session folder set-up, rounds, keep-best, numbers-only
  feedback filter. **`export.py`**: groups become `access_aisle` / `end_triangle` zones that carry the
  group's one grid. **`capture.py`**, **`__main__.py`**.
- **`grade/`**: the separate grader. It is the only code that reads v22; the tracer never imports it.
  It registers v22's screenshot to the overhead (SIFT + RANSAC similarity, then a homography on the
  inliers), replays v22's own `render.py` overlay, and scores stall lines, yellow wedges, handicap
  groups (striped parts only) and sign zones per trace. Scores include matched/missing/extra,
  endpoint/boundary error in feet, IoU, per-group stripe angle/spacing difference, marks on paint
  and paint explained. `score.scores_only()` gives the numbers-only feedback a tracer may see between
  rounds. `--pictures DIR` writes aerial-backed review pictures (private review repo only);
  `--vectors-only` draws the same pictures on grey with no aerial pixels.

Tests (synthetic): `python -m pytest pipeline/v3/lines/v22method/test_v22method.py pipeline/v3/lines/v22method/grade/test_grade.py`.
