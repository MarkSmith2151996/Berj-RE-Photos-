# Clean slab tool (`pipeline/v3/slab`)

One command turns a photo, its daylight version and a lot outline into an empty lot ("slab"): vehicles, people,
shadows of removed things, standing water and all paint gone; real cracks, joints, patches, stains and ground
fixtures put back from the daylight photo; kept fixtures (poles, signs, curbs, wires) untouched. Every stage writes
its own layer, and the layered PSD recomposes exactly to `slab.png`.

```bash
PYTHONPATH=. python -m pipeline.v3.slab \
  --original <as-shot photo> --daylight <registered daylight version> --lot <lot outline mask> \
  --plan <scene Pass B judge.json> --out <folder outside the repo>
```

All three inputs share one pixel frame. Client photos and every output stay outside this repository.

### Scene-plan cleaning

The plan must match both image hashes and the native dimensions. A fresh plan can be made in one session:

```bash
python -m pipeline.v3.scene --photo "$original" --daylight "$daylight" --standalone-b --out "$plan_dir"
```

The slab clears old parking paint across the lot and restores photographed condition. A judge-approved removal box is
the limit for any off-lot edit; old automatic overhang is disabled in plan mode. The cleaner locks identified visible
fixtures, keeps uncertain boundary vehicles whole, and separates overlapping removal masks into nearest-first spots with
at most two objects. A spot composites only after the per-object and landmark checks pass. Any visible frontage
outside the occlusion is taken from the source, and unresolved masks roll back to daylight. A registered previous clean
frame can be supplied as `--road-donor` for road findings only, subject to the same removal check. The generated tiles
and spots share `--max-generations`; `--spot-generations` limits the initial repair, leaving room for a follow-up.

`later_plan.json` holds improvement and prior artifact findings for later stages. `scene_spots.json` lists each spot,
its attempts, and what was left whole. For a Pass C follow-up, run the scene judge with `--finished` against an immutable
copy of `slab.png`, then rerun the same slab command with `--redo sweep --pass-c <judge.json> --reviewed-slab <copy>`.
The sweep only considers boxed findings in pixels actually changed by this run; holds, fixtures, and recognized condition
stay exact. `--pass-c-spot-generations` can instead reserve some calls to complete unfinished original spots that Pass C
still sees, under their original authorization and two-attempt ceiling. `pass_c_fixes.json` and `pass_c_spots.json`
list accepted and rejected follow-ups. The independent slab reviewer remains available
under `--review-calls`; the scene plan replaces hand `--finding` and `--focus` boxes.

For regression scoring, run `python -m pipeline.v3.slab.score --help`. Both images are compared with one frozen class
map and condition inventory; the independently supplied paint, object, fixture and feature references also get separate scores.

### Whole-object spot repair for listing cleanup

The scene-aware `front` clear stage reserves whole groups and writes `04-spotfix/plan.json` and native masks. Run `front --stages spotfix,condition` (with the same `--spot-evidence` if supplied), or replay the spot tool separately:

```bash
python -m pipeline.v3.slab spotfix --photo "$daylight" --plan "$spots/plan.json" \
  --current "$cleared" --out "$spots" --max-generations 10
```

The photo and plan must match by SHA-256; `--current` must preserve every reserved pixel. The tool groups intersecting body and shadow envelopes with a 21 px native margin, registers audited 4:3 crops at ≤4 px p90, pastes source-visible fixtures from optional traced mattes, and retries a failed group once. `--review veto.json` maps `G01/attempt1`-style keys to rejection reasons after crop review. An unaccepted group is restored whole. The numerical check is not a visual sign-off; inspect curb/joint/paint continuity, body remnants, and fixture shadows on the crops.

RE-089: on the `judge=0` route `leftovers` takes the front's protected-things map (`04-clear/protected.png`) with `protect_fixtures` on (the default): protected pixels are not pavement, never a leftover, and are each group's `fixture.png`; `execute(..., reference=, came_back=, replay=)` pastes fixtures from their own source, never greys them for a retry, rejects an attempt that shows a removed object more than the cleared lot, and can replay an earlier run's generations. With `stage_gate` on, `gate_stage` keeps a group's repair only if its objects' own mask pixels show at least a tenth less than in the cleared lot, protected pixels left out (`04-spotfix/gate.json`). See `front/protect.py` and the front section of `pipeline/v3/TOOLS.md`.

## Stages

Each stage runs in its own `run-capped <--memory>` subprocess and is recorded in `OUT/progress.json`. Running the
command again skips finished stages; `--redo STAGE` runs that stage and the ones after it; `--stage STAGE` runs one
stage in the current process.

| Stage | Module | What it does | Writes |
|---|---|---|---|
| `detect` | `detect.py` | YOLO vehicle and person instances on both photos | `work/detect/instances.png/json` |
| `map` | `mapping.py` | Provisional class map and evidence masks from the two photos | `map_stage1.png`, `work/map/*` |
| `tiles` | `clear.py` | Concrete-only GPT tile clears of the daylight photo (Codex built-in image tool) | `work/tiles/tileNN/`, `spotNN/` |
| `plate` | `clear.py`, `mapping.py`, `condition.py` | Align, tone-match and merge tiles; settle the map against what the plate kept; plate and kept-fixture layers | `map.png`, `map_legend.*`, `map_report.json`, `cleared.png` |
| `condition` | `condition.py` | Cracks, joints, patches, stains and whole ground fixtures back from the daylight photo, never over paint or removed objects | `condition_rgba.png`, `condition_report.json` |
| `sweep` | `sweep.py` | Screen the lot for leftover paint, ghosts and unsupported marks; repair from same-depth clean pavement; repeat while the count falls | `sweep_rgba.png`, `sweep_report.json`, `slab.png` |
| `compose` | `compose.py` | Layered PSD, recompose proof, final condition counts | `slab.psd`, `psd_verify.json`, `slab.jpg`, `layers.json`, `layers/` |
| `check` | `review.py` | Independent region-by-region review with planted defects; fixes go back into the stages | `review/verdicts.json`, `review/rNN_*/roundK/` |

Layer order (bottom to top): Daylight base, Cleared plate, Cleared overhang, Kept fixtures, Ground fixtures, Cracks,
Joints, Patches, Stains, Restored by review (only when a review asked for it), Sweep repairs. Blending is the integer rule `(dst*(255-a) + src*a + 127) // 255`, the same in
the tool and in the PSD proof.

## The map

Class codes in `map.png` (a palette PNG; `map_legend.json/png` lists codes, colours and pixel counts):
0 outside, 1 pavement, 2 vehicle, 3 shadow, 4 temporary, 5 paint, 6 crack/joint, 7 patch, 8 stain,
9 ground fixture, 10 fixture, 11 wire.

Rules, all in lengths relative to the image width (`Units.pm`, per-mille of the width) and contrast relative to local
pavement grain (`Pavement.z`, `.chroma`):

* thin dark line: crack or joint; thin bright or coloured line of steady width: paint;
* a dark body joined to a removed object, reaching away from the sun: its shadow (sun direction comes from the
  vehicles' own shadows);
* long straight thin lines that cross the lot and carry on outside it: wires (dark or light);
* tall narrow dark runs that are dark in both photos: poles; a pole is followed along its axis across a vehicle;
* a line hugging the outline: curb edge, a fixture.

What shape cannot tell is settled after the clear by what the plate kept (`mapping.refine_with_plate`): a loose
object or coloured body the plate kept is a fixture, one it removed was temporary or paint; a plain bright body the
plate kept is a pad (ground fixture) or curb; a dark blob the plate removed is water or a spill; a mark hugging a
removed object that the plate kept at well under its strength is dropped. Vehicles, shadows, thin paint lines, wires,
cracks and joints keep their first class whatever the plate did, so paint the plate left behind can never turn into a
fixture.

Three more rules guard the confusions seen in practice:

* a hatched marking can read as a bundle of wires. A large patch of "wires" packed side by side that the plate
  replaced with much plainer pavement than the photo shows is a marking; sparse wires, small tangles and wires the
  plate kept stay wires;
* a kept fixture that stands in front of a removed object (a lamp pole across a parked truck) is mapped there only
  in fragments edged with the object's colour, so inside a removed zone the "Kept fixtures" layer leaves the plate's
  own drawing of the fixture alone instead of pasting those fragments;
* paint that carries on across the outline is cleared with its in-lot part, but never anything darker than the
  pavement: an object standing just outside the outline is left whole.

Optional reference masks (`--objects`, `--keep`, `--ref-paint`, `--ref-features`) are used for scoring only
(`map_report.json` → `reference_agreement`); the map never reads them.

## The check

`review.py` cuts the lot into 1024x768 native crops (`--focus NAME:X0,Y0,X1,Y1` adds places that must always be
looked at). For each region the reviewer (GPT vision through the Codex login, read-only, a different model from the
image tool that drew the plate) sees the original, the daylight photo, the slab and the lot mask, and lists defects
with pixel boxes: `paint_left`, `vehicle_ghost`, `shadow_left`, `smear_or_seam`, `blur`, `missing_condition`,
`damaged_fixture`, `invented_crack`.

Every review carries one planted control in the slab crop shown: a piece of the old marking pasted back, a ground
fixture covered, or an oval blurred. A review that does not point at its control does not count; the region is shown
again with another control. Nothing is painted on the final image. A finding becomes an entry in
`work/adjustments.json` and the stages from there on run again:

| Finding | Stage adjusted |
|---|---|
| `paint_left`, `vehicle_ghost`, `shadow_left` | map: marks in the box count as temporary; sweep forced there |
| `invented_crack` | sweep forced there |
| `missing_condition` | map keeps condition in the box whatever the plate did; condition stage restores daylight detail in the box on the plate's tone (layer "Restored by review"); sweep kept out |
| `damaged_fixture` | sweep kept out if the sweep erased or changed the place; a spot tile with the fixture named in the prompt if a body (not a thin wire) the photo shows is missing |
| `smear_or_seam`, `blur`, any box much larger than a mark, a removal cut off by the edge of the reviewed crop | recorded only |

Guards on those fixes, each added after a review-driven fix made something worse on Fraser:

* a spot tile is used only if it does not bring back what the base plate removed (`clear.spot_check`: refused when
  it shows again at least 35% of the paint and spills the base plate took out; the verdict is in
  `work/alignment.json` → `spots`). The sweep stays out of an accepted spot tile's box except on paint;
* a `paint_left` box also turns a light or tinted "wire" the plate did not keep into paint; a `missing_condition` box
  can bring back a dark, untinted loose object the plate wiped (a drain cover), never anything light or tinted;
* a removal finding that touches the edge of its crop is not acted on (half a lamp head reads as a bumper);
* an operator `damaged_fixture` finding withdraws reviewer removals inside its box and keeps the sweep out.
* an operator `paint_left` finding turns every "wire" pixel in its box into paint, whatever its tone (hatch lines in
  shade beside a dark object are not light against the pavement around them).
* an operator `paint_left` finding also withdraws reviewer keep and restore boxes inside its box, and thin sticks
  standing out of a pad there are line ends (paint);
* an operator `missing_condition` finding keeps a ground fixture inside its box even if the map took it for a spill
  and the clear wiped it;
* a review restore never brings back detail that is clearly lighter or more coloured than the frame.
* an operator `fixture_in_front` finding (operator only) keeps an upright fixture in its box whatever the plate
  did, cuts nothing out of it as a marking, uses its photo pixels even in front of a removed object and keeps
  the sweep out; it asks for no spot tile;
* inside an operator `missing_condition` box a light pad takes in everything joined to it that is clearly lighter
  than the pavement around the box (a pad of two tones), except line ends the operator called paint; a tab on
  a pad's edge that touches a line of the photo is a line end;
* a ground fixture mostly inside an operator removal box is dropped, unless the operator also kept one there;
* the operator's removal box beats a reviewer's keep box for a condition mark mostly inside it;
* the fixture layer drops kept specks smaller than half an area unit (the rim of something the map removed).

A finished check (`review/verdicts.json` exists) is not repeated when a later run passes through the stage; delete
that file to review again. `--finding KIND:X0,Y0,X1,Y1[:NOTE]` puts an operator's own finding through the same fixes:
given with the first run it joins round 1; given after the check it runs one more fix step that costs no review call
and is marked in the fix log as not independently reviewed. Budgets:
`--max-generations` (default 12, counts every attempt in the output folder), `--review-calls` (default 40),
`--review-rounds` (default 3 per region). When a budget is used up the stage finishes with what exists and says so
in `review/verdicts.json`.

## Other options

`--scale` multiplies every width-relative length (a much closer or farther photo); `--tile-scale` and `--max-tiles`
set the tile layout (computed from the lot's shape and the image size); `--sweep-passes` (default 3);
`--vehicle-weights`; `--workers`, `--threads`, `--memory`.

## Copied and changed (other tasks' files are imported, never edited)

| Here | From | Why |
|---|---|---|
| `clear.PROMPT`, `SPOT_PROMPT` | `cleanslate.concrete` L2 prompt | worded for any lot; spot version names a fixture to keep |
| `clear.align`, `refine`, `tone_match`, `merge` | `cleanslate.concrete.align`, `merge_tiles` | width-relative tolerances; residual warp; spot tiles outrank base tiles; a tile showing a leftover gives way to a clean one |
| `mapping.conditions` | `cleanslate.concrete.conditions` | width- and grain-relative thresholds; elongated blobs are not cracks unless thin |
| `condition.layers` | `cleanslate.concrete.condition_layers` | exclusion comes from the class map; only a crack core may cross a marking; items that lose most of their pixels are dropped and counted |
| `sweep.repair` | `lines.wipe.wipe` | targets are given; width-relative chunks and offsets; no donor means left alone and reported; donors cross-faded between chunks |
| `review.codex` | `cleanslate.whole_lot.codex` | vision only, longer timeout, medium reasoning, returns the call record |
| `mapping.wires`, `tall_structure`, `track_poles`, `paint_evidence` | written here (no counterpart elsewhere) | the two-photo evidence rules of the map |

Called as they are: `cleanslate.concrete.generate` (audited image call), `cleanslate.ground_features.proposals`,
`lines.wipe.scan` (paint screen).

## Tests

`python -m pytest pipeline/v3/slab/test_slab.py` from the repository root (synthetic scenes, no client data).
