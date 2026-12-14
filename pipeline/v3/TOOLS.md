# v3 tools

Each stage folder carries its own `TOOLS.md` (`outline/`, `judge/`, `cleanslate/`, `inspect/CATALOG.md`, `lines/`). This page covers the one command that runs the front half on any photo.

## Front half: daylight → outline → masks → clear → spotfix → condition → self-inspection

```bash
PYTHONPATH=. run-capped 6G .venv/bin/python -m pipeline.v3.front \
  --photo /private/photo.jpg --out /private/run
```

- `--out` must be outside the repository (the repo is public). Every output is a lossless PNG in the photo's own pixel frame, one subfolder per stage: `00-photo`, `01-daylight`, `02-outline`, `03-masks`, `04-clear`, `05-condition`, `06-inspect`, plus `review/`.
- The runner is thin: it calls the existing stage tools in order and adds no method. `state.json` records each stage; a rerun skips finished stages. `--stages a,b` runs a subset. `--redo a` repeats a stage and every stage after it, because their inputs changed; `--keep b` leaves a later stage as it is (for example `--redo daylight --keep outline` when only the tone of the base changed). A later stage that is not in `--stages` is marked `stale`. `progress.log` is the progress file for a detached run. The runner exits 1 when a stage is blocked or fails.
- GPT runs through the Codex CLI on the ChatGPT login. `--generation-limit` (24) and `--vision-limit` (60) cap the sessions counted from the receipts in `--out`; `--budget` prints the count. Every receipt seen is also kept in `calls.jsonl`, so a relaunched session counts again; a session that failed before the model ran still counts as one.
- Image-tool sessions (`codex_images.call`: the daylight generation and the colour map) start in a private empty git folder made for the run, never in the repository and never under `--out`: the session may write where it starts, and Codex reads project settings from the folders above it.
- The outline stage needs OpenCV's `cv2.ml` (RTrees). The repo venv has OpenCV 5 without it, so the runner launches that stage with `FRONT_ML_PYTHON`, or the gitignored `.deps/cv4` venv: `python3 -m venv .deps/cv4 && .deps/cv4/bin/pip install "opencv-python-headless==4.13.*" numpy scipy Pillow`.
- Vehicle and person outlines come from the on-disk YOLO segmenter (`RE-028/yolo11x-seg.pt`, else `.deps/yolo11m-seg.pt`). No SAM weights are needed.

| Stage | Existing tools it calls | Output |
|---|---|---|
| `photo` | Pillow | `00-photo/source.png`, `photo.json` (size, SHA-256, metadata) |
| `daylight` | `codex_images.call` with `RECIPE_GENERAL` (or `RECIPE_GENERAL_LIGHTS`), `process_outputs.register`, `finish_v2.finish` (no colour push, `sky_structure=True`), `finish_v2.quality` | `01-daylight/daylight.png`, `daylight.json` |
| `detect` | `inspect.run.detect` (tiled YOLO segmentation) | `03-masks/detections.json`, `bodies_all.png` |
| `outline` | `python -m pipeline.v3.outline` (colour map, line tool, tracer, chooser, sector judge) | `02-outline/lot.png`, `sector-judge/lot.png` |
| `masks` | `scene` pass A/B, detector matching, `lane1/round2.shadow_mask`, `ground_features.proposals` | `03-masks/scene_plan.json`, `scene_surface.png`, `scene_protect.png`, `items.json`, `objects.json`, `features.json`, `masks.json`, `overlay.png`, and lot/body/shadow/envelope/paint masks |
| `clear` | `concrete.prepare / generate / align / merge_tiles / Stack / inward` with `PROMPT_GENERAL` | `04-clear/cleared.png`, `plate.png`, `plate_first_pass.png`, `keep.png`, `went_along.png`, `clear.json` (`second_looks`), `alignment.json` (`fixtures`) |
| `spotfix` | `slab.spotfix`: grouped bodies and shadows, local registration and fixture paste-back | `04-spotfix/spotfixed.png`, `spotfix.json`, `progress.json`, candidate PNGs and receipts |
| `condition` | `concrete.conditions / condition_layers`, `ground_features.component / presence / paste` | `05-condition/master.png`, layers, `features.json` |
| `inspect` | `inspect.v3.inspect`, `inspect.vision.review`, `inspect.run.detect` | `06-inspect/v3/flags.json`, `inspect.json` |

Pixel presets tuned on a 5280-wide photo are carried to the photo's width (`width / 5280`). `--legacy-thresholds` runs them unchanged, as a diagnostic for size problems.

Independent review of one stage (GPT through the Codex login, full-size before/after pairs, defects with pixel boxes). `--pairs` sets how many pairs are shown (six per session, ranked by where the stage can be wrong; `review.json` records shown against total), `--only X0,Y0,X1,Y1` reviews just that box after a fix. The verdict is `incomplete` when a session did not answer:

```bash
PYTHONPATH=. .venv/bin/python -m pipeline.v3.front --photo /private/photo.jpg --out /private/run --review clear --round 1
```

Options (`--option name=value`): `daylight_recipe` (`general`; `lights` adds lights-off and keep-the-season wording for a dusk photo with lit windows or autumn trees), `legacy_sky=1` (sky blend without the branch-and-wire rule), `legacy_border=1`, `detect_dedup` (`mask`; `box` is the detector tool's own default), `detect_tile` (1536), `detect_zoom`, `temporary_objects=0` (skip the vision search for donation bins, drop boxes and cones), `clear_zoom` (generated pixels per photo pixel a tile should reach, default 1.0), `clear_max_tiles` (6), `clear_attempts` (2), `clear_second_looks` (3; 0 turns them off), `clear_replan=1` (lay the tiles out again), `outline_presets` (`wide`; `fine,wide` for both tracers), `outline_trace_cap`, `outline_meaning_cap`, `outline_checker_cap`, `outline_judge_cap`, `skip_sector_judge=1`, `inspect_vision_cap`, `skip_vision=1`. `clear_fixtures_moved` (`0.1`; the share of kept fixtures a tile may move before the next attempt is tried).

A stage stops with a reason instead of passing a doubtful result on. Each stop names the option that accepts it after a look at the output:

| Stop | Option to continue |
|---|---|
| The daylight generation came back in a different shape from the photo (cropped or stretched) | `daylight_accept_aspect=1` |
| The outline tool exited non-zero after the chooser wrote a lot mask (the sector judge failed) | `outline_accept_partial=1` |
| A clear tile had too few fixed landmarks to align, or more than 0.5% of the edit area has no accepted tile (those pixels stay as the daylight base, listed in `04-clear/gaps.png`) | `clear_allow_gaps=1` |

After a fix that changes the masks, `--redo masks` reuses every tile whose masked input is unchanged and generates only the tiles that changed (in a new `T<n>.v<k>` folder). The condition stage refuses a cleared plate made for a different edit mask.

Rules the runner applies with no hand step (each measured on the photo itself, none tied to a property):

| Stage | Rule |
|---|---|
| daylight | Thin dark things the original shows against the sky (bare branches, wires, spire tips) are kept out of the replaced sky and given back their depth and a muted scene colour (`finish_v2.finish(sky_structure=True)`). |
| detect | Two detections are one object when their outlines overlap, not their boxes: parked cars seen at an angle overlap as boxes. An outline cut in pieces by a post keeps every piece (`parts`). |
| masks | The scene plan authorizes named removals; detected people and geometrically supported on-property vehicles also qualify unless an explicit hold applies. Match people/vehicles to detector outlines; list unmatched plan removals as held. Other objects use GrabCut/outline holes. Road traces require public road pixels confirmed by the class map. `--option judge=0` replays the Dec 8 vehicle rule and fixed temporary-object list (`temporary_objects=0` disables that legacy search). |
| masks | A person's, bin's or cone's shadow is also read from darkness: ground plainly darker than its own surface that touches the object's lowest quarter, no further than the object's own size (the shadow tool is tuned on vehicles). Off the property a shadow may fall on any ground that is not a building. A person's shadow is also read as a thin dark streak: ground darker than every broad surface it touches (a black-hat at the person's own width), connected to them, up to twice their height away; that finds a long shadow lying along the line where asphalt meets sidewalk. `shadow_owner.png` records which removed thing each shadow pixel belongs to. |
| masks | A vehicle-shaped piece of the outline with no pavement around it is dropped from the lot. In legacy mode, pavement and location decide vehicle removal. In scene mode, unmatched detector bodies and localized keep/flag boxes guard the clear. |
| masks | Ground fixtures are searched with the photo shown at the detector's reference width, and a find shorter than a quarter of a parked vehicle's short side is dropped as litter. |
| masks | "Thin" paint is measured from the marks in the photo: a line is as wide as its distance from the camera makes it, so the limit is twice the typical line's half width at that height in the picture, and a wheel stop, a bollard base or a pad is too thick to be paint. The colour cut is doubled (a camera smears a bright line's colour onto the asphalt beside it). The lot's own edge strip, straight marks standing upright that run into the lot's edge (posts), and whatever stands in a hole of the outline are not paint. |
| masks | A straight line the outline cut through is followed past the lot's edge, in its own corridor, while the pixels stay nearer the line's colour than the pavement's and as thin as the line; a run still going after three quarters of a vehicle's short side is a surface, not a line end. The piece past the edge is edited with the rest of the line; what the model is shown does not change. |
| masks | The shadow tool runs on each vehicle's window shown at its reference width, so a contact shadow a few pixels deep is not thrown out as a line. `footprint.png` closes the holes and notches the outline tool cuts around things standing on the pavement (up to three quarters of a vehicle's short side, only where the colour map names no other surface). `lighter.png` marks what is plainly lighter than its own pavement (faded paint, litter, glare). |
| clear | Scene mode edits only approved removal masks, road-trace regions, their margins and supported accompanying shadows; it does not clear the entire lot or strip parking paint. The generation sees the tile's approved targets. Legacy mode keeps the lot-wide edit recipe. Changed instructions or masked inputs invalidate a tile. |
| clear | The model sees a band one vehicle high around the edit region. A tile is accepted when its landmark error is within the generator's own wobble at that tile's zoom. A removed object whose own fine structure the plate still shows gets one closer tile, pasted over that object only (`second_look`). A removed person whose shadow the plate still shows (at least a quarter of it still dark by the streak measure) gets a closer tile too, shown the photo where they and their shadow are; it is used when less of the shadow is left and the person has not come back. |
| clear | A tile that registers well is still rejected when more than a tenth of the kept coloured fixtures inside it (wheel stops, painted curbs, signs; pieces from the smallest the keep rule uses up to a vehicle's size) moved or vanished: a piece is in place when the generation shows a similar colour on at least half of it. The next attempt is tried; when every attempt does it, the one that moved least is used (`alignment.json` → `fixtures`, option `clear_fixtures_moved`). |
| clear | What the model took away together with a removed person, right beside them and off the lot (a cane, a bag, the far end of their shadow), joins the removal after the first pass (`went_along.png`): the photo differs there from the plate by more than 2.5 times the spread of that difference on ground nothing was asked to change, the photo is the one with something there, and the piece touches the person's envelope. A piece up to a quarter of the person is something they carry; a larger one, up to the person's own size, is accepted only as shadow (darker, and different in lightness at least twice as much as in colour). Only people. |
| clear | Coloured things both the photo and the plate show (wheel stops, painted curbs) come from the photo whole, edges included; paint the model removed has no colour left in the plate and stays removed, a piece lying mostly inside the paint mask never comes back, and no pixel of the paint mask comes back as part of a kept fixture it touches (grass, a wheel stop). |
| clear | Things that stand out from the pavement in both the photo and the plate, compared coarsely (a sign the outline cut through, a post, a curb end), come from the photo whole. They are seeded clear of every removed object, grow no further than the object's body and shadow, exclude paint, and are no larger than a parked vehicle. |
| condition | No crack or stain is sampled within a quarter of a vehicle's short side of a removed object (its contact shadow), on anything lighter than its pavement (`lighter.png`: condition is darker), or where a mark lies mostly within a line's width of paint (the line's own dirt edge). A cover or a drain is permanent: it comes back from the photo whole, with an apron of its own length faded out over the outer quarter, whether the model drew something there or not. A missing pad comes back with an apron half its own length. |

Replay without spending generations: `--daylight-raw`, `--colormap` and `--plate` take an existing daylight generation, colour map and registered cleared plate.

If the default sky reference has been archived outside the checkout, pass `--option sky_reference=/private/reference.jpg`. To inspect a post-cleanup image against the original front-half evidence, run `--stages inspect --redo inspect --option inspect_image=/private/final.png --option inspect_edit=/private/edit-union.png` in a private replay. The optional edit mask should include the front-half mask and the accepted additional edits.

## Whole-frame cleanup and trash

```bash
python -m pipeline.v3.front.zone2 prepare --run "$front" --original "$raw" --box 0 0 "$width" "$height" --out "$z2"
python -m pipeline.v3.front.zone2 judge --out "$z2"
python -m pipeline.v3.front.zone2 footprints --out "$z2" --targets "$footprints"
python -m pipeline.v3.front.zone2 local --out "$z2" --targets "$targets"
python -m pipeline.v3.front.zone2 render --out "$z2" --targets "$targets" --decisions "$decisions"
PYTHONPATH=. run-capped 6G .deps/trash/bin/python -m pipeline.v3.front.trash \
  --image "$z2/master.png" --zones "$z2/zones.png" --targets "$trash_targets" --protect "$paint_and_joints" --out "$trash_out"
```

`prepare` uses the settled lot, detector cache and class map; review the paged `surface-cards/` alongside detector rows and the add-only results before authoring target geometry. Try a same-surface copy first, then `zone2 spot` if copying fails. `footprints` can move only a traced standing object's own pixels to editable ground after a concrete-contact check. Render accepts only selected patches contained in the editable zone and reports exact lossless differences.

Use a gitignored venv with `opencv-contrib-python-headless scipy Pillow` for trash. Its JSON target array takes `id`, `kind`, a tight native half-open `box`, and route `copy`, `rubber` or `hold`. All boxes are excluded as copy donors, even held targets. `copy` ranks twelve shift-map variants by clean side/below Lab distance. For `rubber`, create an aligned donor using `zone2 spot --source "$z2/master.png" --road-donor`; include `donors` entries with `image` and `audit` paths. Also supply a photo-frame mask of observed lane paint and joints. Rubber compositing removes only locally darker donor-supported pixels, after accounting for donor tone. Named options can be overridden with `--settings SETTINGS.json`; defaults and attempt-level evidence are written to `trash.json`. At most two distinct candidates are reviewed at both 100% and 200%; rejection retains input bytes. Apply the same settings across properties.

## Scene judge

```bash
.venv/bin/python -m pipeline.v3.scene --photo "$raw" --out "$private/A"
.venv/bin/python -m pipeline.v3.scene --photo "$raw" --daylight "$base" --previous "$private/A/judge.json" --out "$private/B"
.venv/bin/python -m pipeline.v3.scene --photo "$raw" --daylight "$base" --finished "$master" --previous "$private/B/judge.json" --out "$private/C"
```

One login-backed xhigh Codex session per pass. It sees the full photo, native ticked sectors and, after A, the previous adjudication and matching comparison image. B carries every earlier finding forward or explains how the light fixed it. C audits residual distractions and artifacts. Output is `judge.json` and a numbered JPG overlay. The private catalog (`--catalog` overrides the shared default) has per-photo `judgments.jsonl`, crop JPGs and `index.json` tallying decisions by kind. Repeat the exact request to recover its receipt and catalog without a new session; use a fresh `--out` for changed inputs.

Front runs A/B automatically at masks time. Use `--scene-plan /private/B/judge.json` to skip those calls for the exact same input and registered daylight bytes. The reader promotes confirmed on-property vehicles from older keep/flag ledgers to removal; unclear-boundary vehicles remain flags. Hard removals and parked vehicles reserve whole-object groups during clear. `--spot-evidence` accepts photo-bound visible fixture/shadow polygons, exact-preserve polygons and approved IDs to promote. `--spot-review` optionally rejects group attempts by ID; rerun spotfix and condition to apply those rejections. Rerun `masks` and later stages when changing the plan or toggling `judge=0`. Listing use requires disclosure of removals and review of the result.

Not in this runner: paint wipe, line tracing and line painting (`lines/`), and the supervised Fraser repair recipes (`inspect/refine.py`, `cleanslate/concrete_review.py`, `tools/operations.py`), which only accept Fraser inputs.
