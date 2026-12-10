# autotrace: self-grading wedge / striped-zone tracer (RE-059, RE-061)

No GPT and no hand-picked points: paint is found in the photo, lines and stripes are fitted, and every trace grades
itself by numbers (share of paint explained, share of drawn line on paint). The code holds no photo- or zone-specific
numbers; boxes, file paths and measured values come in on the command line or from the inputs.

## One box

```bash
python -m pipeline.v3.lines.autotrace --box GX0 GY0 GX1 GY1 --photo original.jpg --camera loop.json \
    --map map.png --wires wires_layer.png --objects standing_objects_layer.png \
    [--dividers marks.json] --out DIR --name NAME [--fixes tips,hidden_ends]
python -m pipeline.v3.lines.autotrace.score --trace DIR/trace.json --key answer_key/Z2.json
```

`--fixes` (RE-061) picks the tracer fixes. Default `tips,hidden_ends`:

- `tips`: two outline lines meeting at a part corner at a photo angle under 45 degrees are measured again with each
  other as separators. Where their strips merge, a sample counts for the line whose direction its strip matches.
- `hidden_ends`: an end whose last stretch (to its first painted sample, at least 0.5 ft) lies partly under a
  standing object, a wire or a vehicle layer is flagged hidden.
- `soft_wires` (off): along predicted lines, paint next to a wire counts when its strip test passes on the side away
  from the wire. Wires are the wire layer plus thin dark lines found in the photo. On Fraser Z2 it let a wire fringe
  count as a painted edge, so it is off by default.
- `junctions` (off): part corners where three or more lines pass within one strip width of a common point are
  replaced by one least-squares meeting point. On Z2 it moved the split point about 10 in, so it is off by default.

The RE-061 report has the Z2 scores for each fix.

## Whole lot (RE-061)

```bash
python -m pipeline.v3.lines.autotrace.lot --photo original.jpg --camera loop.json --map map.png \
    --wires wires_layer.png --objects standing_objects_layer.png --lot lot.png --trace aerial/trace.json \
    --marks RE-058/marks.json --slab RE-058/slab_v2.png --objects-alpha RE-058/layers/objects_alpha_v2.png \
    --paint-pavement td/det_photo.png --spots "Z2;Z19;Z22,Z23" --out OUT [--workers 14] [--keep-f 0.83]
```

Run it under `run-capped` with a CPU range, for example
`RUN_CAPPED_CPUS=32-51 run-capped 36G env PYTHONPATH=. .venv/bin/python -m pipeline.v3.lines.autotrace.lot ...`.
Each sector is a child process, `--workers` at a time.

`OUT/progress.json` records every stage and sector, so the same command resumes where it stopped. A box job already
done for the same box is reused. `--redo STAGE` runs that stage and every later stage again. `--job-timeout` (default
1800 s) stops a stuck box job and records it as timed out; `--retry-timeouts` runs such jobs again. The aerial trace is only an input: for a new trace, run the same command with a different
`--trace` and `--out`.

### Stages

| Stage | What it does |
|---|---|
| plan | Places the trace's row dividers and stall lines on the ground as known lines. Known lines can be zone outline sides but never stripes. Lays square sectors over the lot. Sectors step one double row (measured: the spread of stall-line ends across a divider). Each side is that step plus the largest traced zone's length, so every zone fits whole inside some sector. |
| scan | Runs the tracer in every sector: up to `--families` stripe families per colour, each zone's stripe paint set aside before the next. |
| join | Takes sector pieces with self F of at least `--candidate-f` that lie at least `--min-lot` on the lot, clipped to the picture. Merges pieces that overlap or touch and share the stripe grid. Compares the result with the trace's zones: found by both, scan only, or aerial only (with the reason: out of frame, under a vehicle, or not seen in clear view). |
| refit | Traces again around each joined shape, in boxes of 1, 2 and 3 margins (`--refit-margins`; one margin is a stripe spacing plus 1 ft) around the shape and the aerial zones it matched. A shape over two or more aerial zones is traced in one box per zone instead, because one box over all of them is too large for the tracer. The aerial outline only sizes the box. The tracer's result moves with the box, so its own grade picks: the shape's scan pieces stay candidates too, and the best self F goes first. A shape can hold several zones, because neighbours in a row share a grid: every candidate that does not overlap one already taken is added. A zone is kept when its self F is at least `--keep-f` and it still has at least `--min-stripes` stripes drawn (the tracer's own stripe-family rule); otherwise it is flagged. The aerial cross-check is repeated against the final traces. |
| paint | Writes a marks file in the RE-058 format and renders it with `python -m pipeline.v3.lines.natural render`. RE-058's stall lines, dividers and arrows are kept unchanged. Its zone, wedge and handicap marks are replaced by the kept autotrace marks; flagged zones and hidden spans are left out. |
| pictures | Writes `pictures/lot_trace*.jpg`, `pictures/painted*.jpg` and `pictures/spots/*_x4.jpg`. |

`OUT/zones.json` holds every zone (decision, self F, its tries, trace source, marks), `OUT/summary.md` the whole-lot
table, and `OUT/marks.json` the marks that were rendered.

Compare two traces of one zone against an answer key:

```bash
python -m pipeline.v3.lines.autotrace.lot_pictures compare --before A/trace.json --after B/trace.json \
    --key Z2.json --photo original.jpg --camera loop.json --out z2_before_after.jpg
```

Tests: `PYTHONPATH=. .venv/bin/python -m pytest -q pipeline/v3/lines/autotrace/test_autotrace.py`.
