# Damage finder (RE-091): report only

Compares a photo's original with its final over the whole frame and lists what was **lost**,
**invented**, **smeared**, **haloed** or **left behind**. It changes no pixels, uses none of the
pipeline's masks and never reads an answer key. Every setting is the same on every photo and is
measured in *units* (the long side / 2048), so nothing depends on a photo, a place, a
coordinate or a count.

```
# one photo (stages are optional; give them in pipeline order)
PYTHONPATH=. .venv/bin/python -m pipeline.v3.finder --original O.jpg --final F.png --out OUT \
    [--stages FRONT_RUN_DIR] [--stage NAME=PATH ...] [--cache DIR] [--sheet] [--review]

# many photos from a manifest (a JSON list of {name, set, original, final, stages}), at most 3 at once
RUN_CAPPED_CPUS=16-39 PYTHONPATH=. .venv/bin/python -m pipeline.v3.finder.batch \
    --manifest M.json --out DIR [--set practice|heldout] --cache DIR --wrap "run-capped 6G" [--review]

# calibration on planted faults (practice photos only), then the summary sheet
PYTHONPATH=. .venv/bin/python -m pipeline.v3.finder.plant --manifest M.json --base DIR --out DIR --cache DIR
PYTHONPATH=. .venv/bin/python -m pipeline.v3.finder.summary --runs DIR [DIR ...] --out top20.jpg

# scoring against a hand answer key (score.py is the only code that reads a key; the finder never does)
PYTHONPATH=. .venv/bin/python -m pipeline.v3.finder.score sheets --key KEY.md --runs DIR [DIR ...] --out SCORE_DIR
#   ... judge each medium/high finding by looking at SCORE_DIR/sheets/<photo>/ and write SCORE_DIR/judgments/<photo>.json
PYTHONPATH=. .venv/bin/python -m pipeline.v3.finder.score total --runs DIR [DIR ...] --out SCORE_DIR --calibration calibration.json

# tests (drawn scene, no photo)
PYTHONPATH=. .venv/bin/python -m unittest pipeline.v3.finder.test_finder -v
```

Write `--out` folders outside the repository: the crops are client pictures.

## Output

`OUT/findings.json` holds the registration, the detections, the wanted changes (removed
objects, wiped paint) and the findings, ranked. Each finding has its class, kind, box, the
check that measured it and its measured values, a severity, `first_stage` (the first stage image
in which the place already looks like the final), and `review` (the vision session's verdict,
when `--review` ran). `OUT/contact-sheet.jpg` shows the ranked findings: original | final | marked,
as a native crop and as a 4x zoom. `OUT/evidence/` has the same crops per finding.

## How each check works

* **Alignment** (`align.py`): phase correlation on a 4x4 grid of tiles; when the final is
  already in the original's frame it is used as is, otherwise `process_outputs.register`.
* **Lighting** (`scene.py`): everything is compared in log luminance, where relighting is an
  offset, and band-passed (micro 0.4-0.8 units, fine 0.8-2 units, medium 2-5 units), so a
  daylight final keeps the same detail as a dusk original. The sky (per-column skyline), the
  original's lights and lit glass, isolated lamps (lights with no other bright marks around
  them, so lit letters are not lamps), ground paint (thin yellow, blue or white marks brighter
  than the ground, not in shade), open pavement and an 8-unit frame margin are found from the
  images.
* **Wanted changes** (`wanted.py`): the tiled YOLO detector (`inspect.run.detect`) runs on the
  original and on the final. Each original object is *kept*, *removed* or *partial* by the
  correlation of the medium band inside its outline. Removed objects and their cast shadows
  make the removal zone, where an empty result is expected.
* **Thin structures and edges** (`structure.py`): straight segments (LSD) of one image are
  sampled along their length; a side step that the other image does not show within a small
  search distance is an unsupported run. Runs longer than `edge_gap` units are gaps. Lost (from
  the original): poles, posts, rails and building edges cut or erased; invented (from the
  final): new edges and square patch seams. For thin lines (poles, posts) and for every edge of
  the final, the other image's support must run the same way along a stretch of the line (a
  few units), so random texture beside a cut pole or under a seam cannot vouch for it;
  relighting may flip a ground edge, so for the final's edges either direction counts. Ground
  paint the final no longer shows does not vouch either. Ground paint, sky (except upright thin
  lines), lit glass, the frame margin and the removal zone are left out; on open ground only
  long, sharp material edges count, and the original's shadow edges (same colour on both
  sides, only darker) are not losses.
* **Compact objects** (`structure.py`): difference-of-Gaussian blobs (lamp heads, signs,
  vents, boxes, drains) present in one image and missing in the other. Isolated lamps of the
  original get their own test: present when the final's lamp place still differs from its ring
  or holds texture. A final's blob sitting on darkened glass is the glass, not a new object.
  When a lost object's place holds at least `drawn_energy` of its texture but in a pattern that
  no longer follows it (`drawn_corr`), something was drawn over it (invented, "drawn over a
  lost object": fake brick over a box).
* **Detail** (`detail.py`): per tile, the band energy of the final over the original,
  normalised by the regional median (so relighting cancels). Much lower on structured tiles is
  *smeared*; much higher is *invented texture*; detail in both that no longer lines up is
  *content replaced*. A smear that adds grain keeps its energy, so a second test compares the
  pattern: the micro+fine correlation of original and final per tile. A structured tile whose
  correlation is below `redraw_corr` and whose shortfall is `redraw_factor` times its region's
  is *detail redrawn* (smeared roof units, playgrounds, distant cars). Open pavement, the
  skyline and removal zones are left out of that test; near lit glass the limit is the stricter
  `redraw_corr_lit`, and tiles whose medium-scale layout is kept (or simply flipped by the
  relighting) are passed. On lit glass a plain energy loss counts only when the pattern also
  changed (darker glass sinks toward black). Removal fills are judged against the ground next
  to them: busy (drawn-in brick, curbs, islands), green (grass), flat, and ghost shadow.
* **Text** (`text.py`): Tesseract word boxes (only because it is already installed; photos
  smaller than 4096 pixels on the long side are read enlarged to it); only real words count (at
  least three letters or digits, not read off the sky, on a plainer panel than the word itself).
  Each original glyph is compared with the final's ink at the same place. One glyph much worse
  than the rest of its word is a changed letter; the whole word worse is smeared text. OCR
  agreement is never used to pass anything. Sign letters Tesseract does not read are not
  compared (on aerial photos that is most of them).
* **Halos** (`halo.py`): around lamps, lit signs and words, ring profiles of the final; a glow
  is brightness that falls off gradually ring by ring (no single step carries most of the drop,
  so a panel edge is not a glow), in at least 7 of 8 directions, measured against the same
  surroundings in the original (rings whose texture is far above the window's are left out).
  "Glow added" needs at least half of `halo_glow` more glow than the original had; "still
  glowing" needs the original to have glowed there too; a lamp core still white with a glow
  is "lamp still lit".
* **Left behind** (`leftover.py`): people kept (detector confidence at least `person_conf`),
  vehicles kept next to removed ones (at least `vehicle_conf`), fragments of partly removed
  objects whose inside still holds `ghost_energy` of its texture and the same tone (`ghost_tone`)
  against its surroundings, and new objects in the final.
* **Stage attribution** (`run.py`): for each finding, every stage image is compared with the
  final and with the original at that place (band-pass correlation plus tone against a ring);
  the first stage that looks like the final there is where the fault appears.
* **Independent review** (`review.py`): a cold GPT vision session through the pipeline's
  ChatGPT login (`judge/codex.Codex`, at most two sessions per photo) sees the top findings'
  crops unmarked, then marked, with the fixed question. Its verdict is stored next to each
  finding and never removes one.

Frozen thresholds are in `settings.py` (`DEFAULTS`, with the calibration record in
`CALIBRATION`). They were set from planted faults on practice photos (`plant.py`: an erased lamp
head, a cut pole, a removed post, brick over a box, a changed letter, a smeared patch, an added
glow, a car left behind and a square seam, each placed from the photo's own inventories, plus
harmless edits: relighting, a car removed cleanly, darker windows) and frozen before any held-out
photo ran. On the freeze run the finder caught 17 of 20 planted faults on three practice photos
and flagged 5 of 29 harmless edits at medium or high severity (7 at any severity).

Scored on 17 photos (RE-091; 6 practice, 11 held out, settings frozen): the medium and high
findings covered 24 of the 46 answer-key items present in the finals, and of 610 medium/high
findings judged by their crops, 197 were real faults (93 on key items, 104 the key does not
list) and 413 were false alarms. Most false alarms are wiped parking paint reported as
`lost / structure end`, clean removals, and relighting; the kinds most often right are
`smeared / detail redrawn`, `left_behind / vehicle among removed ones`, `lost / compact
object` and `invented / edge`. Full results: the shared `RE-091/report.md`.

Known blind spots: lit glass and lit walls get stricter limits (darker glass is wanted), so a
fault drawn on lit glass may be reported as smeared rather than invented, or missed; sign letters
Tesseract does not read are not compared; a lamp head against the sky is not tested as a lamp
(the sky mask cuts it off), only its pole and arm edges are; a seam whose edges run along ribbed
siding is supported by the ribs and can be missed; the detector sometimes calls a building or a
roof unit a vehicle, which then shows up as a "vehicle among removed ones". A vehicle the final leaves
exactly as it was (a road car, a far lot) is only listed at low severity ("vehicle kept"),
because nothing changed there. Coloured glow bleeding onto a dark sign face, or lifting only
one side, does not raise luminance all around the sign and is not reported; banners, traffic
lights and lamps that the original's light mask does not pick up are not halo candidates.
The edge test leaves ground paint to the paint check, but its paint mask misses many faded,
shaded or dusk-tinted stall lines, so wiped stall-line ends are often reported as
`lost / structure end` (the commonest false alarm).
